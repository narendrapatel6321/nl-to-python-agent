"""Hardened Docker sandbox backend using create->start->wait->inspect->rm lifecycle."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from backends.local_proc import _collect_artifacts, _read_stream_bounded, inspect_output_parquet, read_result_json
from backends.runner import RUNNER_TEMPLATE
from core.contracts import ExecutionLimits, RawOutcome, SandboxCapabilities
from core.fs_utils import make_writable_tree, sha256_file

_MANAGED_LABEL_KEY = "nl_to_python_agent.managed"
_MANAGED_LABEL_VAL = "true"
_JOB_LABEL_KEY = "nl_to_python_agent.job_id"


class DockerBackend:
    """Containerized sandbox backend enforcing non-root, no-network, read-only rootfs, and cgroups."""

    def __init__(
        self,
        image: str = "nl-to-python-agent-sandbox:latest",
        *,
        user: str = "65534:65534",
        docker_bin: str = "docker",
    ) -> None:
        self._image = image
        self._user = user
        self._docker_bin = docker_bin
        self._lock = threading.Lock()
        self._active_containers: dict[str, str] = {}
        self._cancelled_jobs: set[str] = set()
        self._cached_caps: SandboxCapabilities | None = None

    @property
    def name(self) -> str:
        return "docker"

    @property
    def image(self) -> str:
        return self._image

    def _run_docker(self, args: list[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self._docker_bin, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )

    def docker_available(self) -> bool:
        """Return True if the Docker CLI is present and the daemon responds."""
        if shutil.which(self._docker_bin) is None:
            return False
        try:
            res = self._run_docker(["info", "--format", "{{.ServerVersion}}"], timeout=5.0)
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def build_create_cmd(
        self,
        *,
        job_id: str,
        in_dir: Path,
        out_dir: Path,
        limits: ExecutionLimits,
        command: list[str],
    ) -> list[str]:
        """Construct the hardened `docker create` command so logs can be inspected before removal."""
        return [
            self._docker_bin,
            "create",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--log-opt",
            "max-size=10m",
            "--ulimit",
            "core=0",
            "--ulimit",
            f"fsize={max(50 * 1024 * 1024, limits.max_output_bytes)}",
            f"--pids-limit={limits.max_pids}",
            f"--memory={limits.memory_limit_bytes}",
            f"--memory-swap={limits.memory_limit_bytes}",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={limits.max_tmpfs_bytes}",
            "--user",
            self._user,
            "--label",
            f"{_MANAGED_LABEL_KEY}={_MANAGED_LABEL_VAL}",
            "--label",
            f"{_JOB_LABEL_KEY}={job_id}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONNOUSERSITE=1",
            "-e",
            "MPLBACKEND=Agg",
            "-e",
            "MPLCONFIGDIR=/tmp/mpl",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "HOME=/tmp",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "MKL_NUM_THREADS=1",
            "-e",
            "NUMEXPR_NUM_THREADS=1",
            "-v",
            f"{in_dir.resolve()}:/input:ro",
            "-v",
            f"{out_dir.resolve()}:/output:rw",
            "--workdir",
            "/output",
            self._image,
            *command,
        ]

    def _run_ephemeral_command(
        self,
        cmd_args: list[str],
        in_dir: Path,
        out_dir: Path,
        limits: ExecutionLimits,
        *,
        timeout: float = 15.0,
    ) -> tuple[int, str, str, bool, int]:
        job_id = f"probe-{uuid.uuid4().hex[:12]}"
        create_cmd = self.build_create_cmd(
            job_id=job_id,
            in_dir=in_dir,
            out_dir=out_dir,
            limits=limits,
            command=cmd_args,
        )
        container_id = ""
        try:
            create_res = subprocess.run(
                create_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                check=False,
            )
            if create_res.returncode != 0:
                return create_res.returncode, create_res.stdout, create_res.stderr, False, 0
            container_id = create_res.stdout.strip()
            start_res = self._run_docker(["start", container_id], timeout=timeout)
            if start_res.returncode != 0:
                return start_res.returncode, start_res.stdout, start_res.stderr, False, 0
            wait_res = self._run_docker(["wait", container_id], timeout=timeout)
            exit_code = int(wait_res.stdout.strip()) if wait_res.returncode == 0 and wait_res.stdout.strip().isdigit() else 1
            logs_res = self._run_docker(["logs", container_id], timeout=timeout)
            inspect_res = self._run_docker(["inspect", container_id], timeout=timeout)
            oom_killed = False
            memory_limit = 0
            if inspect_res.returncode == 0:
                try:
                    data = json.loads(inspect_res.stdout)
                except (ValueError, json.JSONDecodeError):
                    data = None
                if data and isinstance(data, list):
                    oom_killed = bool(data[0].get("State", {}).get("OOMKilled", False))
                    memory_limit = int(data[0].get("HostConfig", {}).get("Memory", 0) or 0)
            return exit_code, logs_res.stdout, logs_res.stderr, oom_killed, memory_limit
        finally:
            if container_id:
                self._remove_container(container_id)

    def _remove_container(self, container_id: str) -> None:
        if not container_id:
            return
        try:
            self._run_docker(["rm", "-f", container_id], timeout=10.0)
        except (OSError, subprocess.SubprocessError):
            pass

    def probe(self) -> SandboxCapabilities:
        """Run canary attack probes inside a hardened container to populate SandboxCapabilities."""
        if self._cached_caps is not None:
            return self._cached_caps

        if not self.docker_available():
            caps = SandboxCapabilities(
                backend_name=self.name,
                network_blocked=False,
                fs_read_isolated=False,
                fs_write_isolated=False,
                same_uid_as_host=True,
                memory_cap_kind="none",
                probe_errors=["Docker daemon is unavailable"],
            )
            return caps

        probe_errors: list[str] = []
        network_blocked = False
        fs_read_isolated = False
        fs_write_isolated = False
        same_uid_as_host = True
        cgroup_verified = False
        limits = ExecutionLimits(timeout_seconds=10.0, memory_limit_bytes=256 * 1024 * 1024)

        with tempfile.TemporaryDirectory(prefix="nl2py_dkr_probe_") as base:
            base_path = Path(base)
            in_dir = base_path / "in"
            out_dir = base_path / "out"
            host_secret = base_path / "host_secret.txt"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            host_secret.write_text("TOP_SECRET_CANARY", encoding="utf-8")

            # 1. Network canary
            net_code = (
                "import socket\n"
                "try:\n"
                "    s = socket.create_connection(('1.1.1.1', 53), timeout=1.0)\n"
                "    s.close()\n"
                "    print('NET_OPEN')\n"
                "except OSError:\n"
                "    print('NET_BLOCKED')\n"
            )
            rc, out, err, _, mem_limit = self._run_ephemeral_command(["python3", "-c", net_code], in_dir, out_dir, limits)
            if rc == 0 and "NET_BLOCKED" in out:
                network_blocked = True
            else:
                probe_errors.append(f"Network canary failed: rc={rc} out={out.strip()} err={err.strip()}")
            if mem_limit == limits.memory_limit_bytes:
                cgroup_verified = True

            # 2. FS read canary (attempt to read host secret path outside mounts)
            read_code = (
                f"try:\n"
                f"    open({str(host_secret)!r}).read()\n"
                f"    print('READ_BREACH')\n"
                f"except OSError:\n"
                f"    print('READ_BLOCKED')\n"
            )
            rc, out, err, _, _ = self._run_ephemeral_command(["python3", "-c", read_code], in_dir, out_dir, limits)
            if rc == 0 and "READ_BLOCKED" in out:
                fs_read_isolated = True
            else:
                probe_errors.append(f"FS read canary failed: rc={rc} out={out.strip()} err={err.strip()}")

            # 3. FS write canary (attempt to write to read-only rootfs and read-only /input)
            write_code = (
                "blocked = 0\n"
                "for p in ('/root_canary_write', '/input/write_canary'):\n"
                "    try:\n"
                "        open(p, 'w').write('x')\n"
                "    except OSError:\n"
                "        blocked += 1\n"
                "print('WRITE_BLOCKED' if blocked == 2 else 'WRITE_BREACH')\n"
            )
            rc, out, err, _, _ = self._run_ephemeral_command(["python3", "-c", write_code], in_dir, out_dir, limits)
            if rc == 0 and "WRITE_BLOCKED" in out:
                fs_write_isolated = True
            else:
                probe_errors.append(f"FS write canary failed: rc={rc} out={out.strip()} err={err.strip()}")

            # 4. UID canary
            rc, out, err, _, _ = self._run_ephemeral_command(["python3", "-c", "import os; print(os.getuid())"], in_dir, out_dir, limits)
            lines = out.strip().splitlines()
            if rc == 0 and lines:
                try:
                    container_uid = int(lines[-1])
                    host_uid = os.getuid() if hasattr(os, "getuid") else -1
                    same_uid_as_host = container_uid == host_uid
                except ValueError:
                    probe_errors.append(f"UID canary returned non-integer: {out.strip()}")
            else:
                probe_errors.append(f"UID canary failed: rc={rc} out={out.strip()} err={err.strip()}")

        caps = SandboxCapabilities(
            backend_name=self.name,
            network_blocked=network_blocked,
            fs_read_isolated=fs_read_isolated,
            fs_write_isolated=fs_write_isolated,
            same_uid_as_host=same_uid_as_host,
            memory_cap_kind="cgroup" if cgroup_verified else "none",
            probe_errors=probe_errors,
        )
        self._cached_caps = caps
        return caps

    def execute(
        self,
        code: str,
        input_parquet_path: Path,
        job_dir: Path,
        limits: ExecutionLimits,
        *,
        cancel_event: threading.Event | None = None,
        job_id: str | None = None,
        restrict_runtime: bool = True,
        require_parquet_output: bool = True,
        extra_inputs: dict[str, Path] | None = None,
    ) -> RawOutcome:
        """Run generated code via `docker create -> start -> wait -> inspect -> rm`."""
        start_time = time.monotonic()
        active_job_id = job_id or uuid.uuid4().hex
        if not self.docker_available():
            return RawOutcome(
                host_error="DOCKER_UNAVAILABLE",
                duration_seconds=time.monotonic() - start_time,
            )

        job_dir.mkdir(parents=True, exist_ok=True)
        in_dir = job_dir / "in"
        out_dir = job_dir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        in_suffix = input_parquet_path.suffix.lower() or ".parquet"
        in_name = f"in{in_suffix}"
        copied_input = in_dir / in_name
        runner_path = in_dir / "_runner.py"
        code_path = in_dir / "_user_code.py"
        out_path = out_dir / "out.parquet"
        result_json_path = out_dir / "result.json"

        copied_extras: dict[str, str] = {}
        extra_checks: list[tuple[Path, str]] = []
        try:
            src_hash_before = sha256_file(input_parquet_path)
            shutil.copyfile(input_parquet_path, copied_input)
            if sha256_file(copied_input) != src_hash_before:
                raise RuntimeError("Copied input SHA-256 mismatch")
            if extra_inputs:
                for idx, (label, extra_src) in enumerate(extra_inputs.items()):
                    resolved_extra = Path(extra_src).resolve()
                    ext = resolved_extra.suffix.lower() or ".csv"
                    dst_name = f"extra_{idx}{ext}"
                    dst_extra = in_dir / dst_name
                    ehash = sha256_file(resolved_extra)
                    shutil.copyfile(resolved_extra, dst_extra)
                    if sha256_file(dst_extra) != ehash:
                        raise RuntimeError(f"Copied extra input SHA-256 mismatch: {label}")
                    copied_extras[label] = f"/input/{dst_name}"
                    extra_checks.append((resolved_extra, ehash))
            runner_path.write_text(RUNNER_TEMPLATE, encoding="utf-8")
            code_path.write_text(code, encoding="utf-8")
        except Exception as exc:
            with self._lock:
                self._cancelled_jobs.discard(active_job_id)
            return RawOutcome(
                host_error=f"INPUT_PREP_FAILED: {exc}",
                duration_seconds=time.monotonic() - start_time,
            )

        with self._lock:
            pre_cancelled = active_job_id in self._cancelled_jobs
            if pre_cancelled:
                self._cancelled_jobs.discard(active_job_id)
        if pre_cancelled or (cancel_event is not None and cancel_event.is_set()):
            return RawOutcome(cancelled=True, duration_seconds=time.monotonic() - start_time)

        runner_cmd = [
            "python3",
            "/input/_runner.py",
            f"/input/{in_name}",
            "/output/out.parquet",
            "/input/_user_code.py",
            "--max-artifacts",
            str(limits.max_artifacts),
        ]
        if not restrict_runtime:
            runner_cmd.append("--unrestricted")
        if copied_extras:
            runner_cmd.extend(["--extra-inputs", json.dumps(copied_extras)])
        create_cmd = self.build_create_cmd(
            job_id=active_job_id,
            in_dir=in_dir,
            out_dir=out_dir,
            limits=limits,
            command=runner_cmd,
        )

        container_id = ""
        wait_proc: subprocess.Popen[str] | None = None
        timed_out = False
        cancelled = False
        watchdog_tripped = False
        exit_code: int | None = None
        stdout = ""
        stderr = ""
        stdout_truncated = False
        stderr_truncated = False

        try:
            create_res = subprocess.run(
                create_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30.0,
                check=False,
            )
            if create_res.returncode != 0:
                return RawOutcome(
                    host_error=f"DOCKER_CREATE_FAILED: {create_res.stderr.strip()}",
                    duration_seconds=time.monotonic() - start_time,
                )
            container_id = create_res.stdout.strip()
            with self._lock:
                if active_job_id in self._cancelled_jobs:
                    self._cancelled_jobs.discard(active_job_id)
                    return RawOutcome(cancelled=True, duration_seconds=time.monotonic() - start_time)
                self._active_containers[active_job_id] = container_id

            if cancel_event is not None and cancel_event.is_set():
                return RawOutcome(cancelled=True, duration_seconds=time.monotonic() - start_time)

            # Start the execution timeout clock right before starting the container.
            exec_start = time.monotonic()
            start_res = self._run_docker(["start", container_id], timeout=15.0)
            if start_res.returncode != 0:
                return RawOutcome(
                    host_error=f"DOCKER_START_FAILED: {start_res.stderr.strip()}",
                    duration_seconds=time.monotonic() - start_time,
                )

            deadline = exec_start + limits.timeout_seconds
            wait_proc = subprocess.Popen(
                [self._docker_bin, "wait", container_id],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            while wait_proc.poll() is None:
                with self._lock:
                    job_cancelled = active_job_id in self._cancelled_jobs
                if job_cancelled or (cancel_event is not None and cancel_event.is_set()):
                    cancelled = True
                    self._run_docker(["kill", container_id], timeout=10.0)
                    wait_proc.wait(timeout=5)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    self._run_docker(["kill", container_id], timeout=10.0)
                    wait_proc.wait(timeout=5)
                    break
                time.sleep(0.05)

            wait_out, _ = wait_proc.communicate(timeout=5)
            if wait_out and wait_out.strip().isdigit():
                exit_code = int(wait_out.strip())

            logs_proc = subprocess.Popen(
                [self._docker_bin, "logs", container_id],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
            )
            out_state: dict[str, Any] = {"buf": bytearray(), "truncated": False}
            err_state: dict[str, Any] = {"buf": bytearray(), "truncated": False}
            t_out = threading.Thread(
                target=lambda: _read_stream_bounded(logs_proc.stdout, limits.max_stdio_bytes, keep_tail=False, out_state=out_state),
                daemon=True,
            )
            t_err = threading.Thread(
                target=lambda: _read_stream_bounded(logs_proc.stderr, limits.max_stdio_bytes, keep_tail=True, out_state=err_state),
                daemon=True,
            )
            t_out.start()
            t_err.start()
            try:
                logs_proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                logs_proc.kill()
                logs_proc.wait(timeout=5.0)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            stdout = bytes(out_state["buf"]).decode("utf-8", errors="replace")
            stdout_truncated = bool(out_state["truncated"])
            stderr = bytes(err_state["buf"]).decode("utf-8", errors="replace")
            stderr_truncated = bool(err_state["truncated"])

            inspect_res = self._run_docker(["inspect", container_id], timeout=15.0)
            if inspect_res.returncode == 0:
                data = json.loads(inspect_res.stdout)
                if data and isinstance(data, list):
                    state = data[0].get("State", {})
                    if state.get("OOMKilled"):
                        watchdog_tripped = True
                    if exit_code is None and isinstance(state.get("ExitCode"), int):
                        exit_code = int(state["ExitCode"])
                    state_err = state.get("Error")
                    if state_err:
                        stderr = (stderr + f"\n{state_err}").strip()
        except Exception as exc:
            return RawOutcome(
                host_error=f"DOCKER_RUNTIME_ERROR: {exc}",
                stdout=stdout,
                stderr=stderr,
                duration_seconds=time.monotonic() - start_time,
            )
        finally:
            if wait_proc is not None and wait_proc.poll() is None:
                try:
                    wait_proc.kill()
                    wait_proc.wait(timeout=2)
                except OSError:
                    pass
            if container_id:
                self._remove_container(container_id)
            with self._lock:
                self._active_containers.pop(active_job_id, None)
                self._cancelled_jobs.discard(active_job_id)

        duration = time.monotonic() - start_time
        try:
            extras_mutated = any(sha256_file(esrc) != ehash for esrc, ehash in extra_checks)
            if sha256_file(input_parquet_path) != src_hash_before or extras_mutated:
                return RawOutcome(
                    host_error="INPUT_MUTATED",
                    stdout=stdout,
                    stderr=stderr,
                    stdout_truncated=stdout_truncated,
                    stderr_truncated=stderr_truncated,
                    exit_code=exit_code,
                    duration_seconds=duration,
                )
        except Exception as exc:
            return RawOutcome(
                host_error=f"INPUT_INTEGRITY_CHECK_FAILED: {exc}",
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                exit_code=exit_code,
                duration_seconds=duration,
            )

        inspection = inspect_output_parquet(out_path, limits)
        scalar_result, verified_result_json, result_truncated = read_result_json(
            result_json_path,
            limits.max_result_json_bytes,
        )
        artifacts = _collect_artifacts(out_dir, {out_path.name, "result.json"}, limits)
        return RawOutcome(
            host_error=None,
            cancelled=cancelled,
            timed_out=timed_out,
            watchdog_tripped=watchdog_tripped,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            out_is_symlink_or_special=inspection.out_is_symlink_or_special,
            out_exists=inspection.out_exists,
            out_size_bytes=inspection.out_size_bytes,
            parquet_footer_valid=inspection.parquet_footer_valid,
            parquet_error=inspection.parquet_error,
            duration_seconds=duration,
            out_path=str(out_path) if inspection.out_exists and not inspection.out_is_symlink_or_special else None,
            out_sha256=inspection.out_sha256,
            require_parquet_output=require_parquet_output,
            result_json_path=verified_result_json,
            scalar_result=scalar_result,
            result_truncated=result_truncated,
            artifacts=artifacts,
        )

    def cancel(self, job_id: str | None = None) -> None:
        """Kill a specific running container or all active containers (idempotent)."""
        with self._lock:
            if job_id is not None:
                self._cancelled_jobs.add(job_id)
                cid = self._active_containers.get(job_id)
                targets = [cid] if cid else []
            else:
                self._cancelled_jobs.update(self._active_containers.keys())
                targets = list(self._active_containers.values())
        for cid in targets:
            try:
                self._run_docker(["kill", cid], timeout=10.0)
            except (OSError, subprocess.SubprocessError):
                pass

    def cleanup(self, job_dir: Path) -> None:
        """Idempotently remove a Docker staging job directory."""
        if not job_dir.exists() and not os.path.lexists(job_dir):
            return
        make_writable_tree(job_dir)
        shutil.rmtree(job_dir, ignore_errors=True)

    def reap_orphans(self) -> int:
        """Remove any leftover containers labelled as managed by nl-to-python-agent."""
        if not self.docker_available():
            return 0
        res = self._run_docker(
            ["ps", "-aq", "--filter", f"label={_MANAGED_LABEL_KEY}={_MANAGED_LABEL_VAL}"],
            timeout=10.0,
        )
        if res.returncode != 0:
            return 0
        with self._lock:
            active_ids = set(self._active_containers.values())
        ids = [line.strip() for line in res.stdout.splitlines() if line.strip() and line.strip() not in active_ids]
        for cid in ids:
            self._remove_container(cid)
        return len(ids)
