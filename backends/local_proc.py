"""Local subprocess sandbox backend with copy isolation, RSS watchdog, and host verification."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
import pyarrow.parquet as pq

from backends.runner import RUNNER_TEMPLATE
from core.contracts import ExecutionLimits, RawOutcome, SandboxCapabilities
from core.fs_utils import (
    PARQUET_MAGIC,
    make_writable_tree,
    open_regular_file_nofollow,
    sha256_file,
)

_HASH_CHUNK_BYTES = 1024 * 1024
_WATCHDOG_POLL_SECONDS = 0.025
_MIN_RLIMIT_FSIZE_BYTES = 50 * 1024 * 1024
_STDIO_CHUNK_BYTES = 8192
_WINDOWS = os.name == "nt"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant disallowed: {token}")


def read_result_json(path: Path, max_bytes: int) -> tuple[Any, str | None, bool]:
    """Safely read runner-emitted result.json with O_NOFOLLOW, fstat, and strict JSON checks."""
    if not os.path.lexists(path):
        return None, None, False
    try:
        fd = open_regular_file_nofollow(path)
    except (OSError, ValueError):
        return None, None, False
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fstat = os.fstat(fh.fileno())
            if not stat.S_ISREG(fstat.st_mode):
                return None, None, False
            if int(fstat.st_size) > max_bytes:
                return None, None, True
            loaded = json.load(fh, parse_constant=_reject_json_constant)
        if isinstance(loaded, dict) and "value" in loaded:
            return loaded["value"], str(path), bool(loaded.get("truncated", False))
        return None, None, False
    except (OSError, ValueError, RecursionError, json.JSONDecodeError):
        return None, None, False


def _read_stream_bounded(
    stream: Any,
    max_bytes: int,
    *,
    keep_tail: bool = False,
    out_state: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Read a binary stream up to max_bytes while draining safely and preserving partial output."""
    state = out_state if out_state is not None else {"buf": bytearray(), "truncated": False}
    if stream is None:
        return "", False
    buf: bytearray = state["buf"]
    try:
        while True:
            chunk = stream.read(_STDIO_CHUNK_BYTES)
            if not chunk:
                break
            raw = chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else chunk
            if keep_tail:
                buf.extend(raw)
                if len(buf) > max_bytes:
                    del buf[: len(buf) - max_bytes]
                    state["truncated"] = True
            else:
                remaining = max_bytes - len(buf)
                if remaining > 0:
                    buf.extend(raw[:remaining])
                if len(raw) > remaining:
                    state["truncated"] = True
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    return bytes(buf).decode("utf-8", errors="replace"), bool(state["truncated"])


def _collect_artifacts(out_dir: Path, skip_names: set[str], limits: ExecutionLimits) -> list[str]:
    """Collect non-symlink output artifacts bounded by count and per-file size."""
    found: list[str] = []
    if not out_dir.exists():
        return found
    for root, dirs, files in os.walk(out_dir, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            p = Path(root) / name
            if p.name in skip_names and p.parent == out_dir:
                continue
            if p.is_symlink():
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size > limits.max_artifact_bytes:
                continue
            found.append(str(p))
            if len(found) >= limits.max_artifacts:
                return found
    return found


def _make_posix_preexec(limits: ExecutionLimits) -> Any:
    if _WINDOWS:
        return None
    import resource

    fsize_limit = max(_MIN_RLIMIT_FSIZE_BYTES, limits.max_output_bytes)

    def _apply() -> None:
        try:
            os.setsid()
        except OSError:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (OSError, ValueError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_limit, fsize_limit))
        except (OSError, ValueError):
            pass

    return _apply


@dataclass
class OutputInspection:
    """Host-derived facts from O_NOFOLLOW inspection of a sandbox output Parquet file."""

    out_is_symlink_or_special: bool = False
    out_exists: bool = False
    out_size_bytes: int = 0
    parquet_footer_valid: bool = False
    parquet_error: str = ""
    out_sha256: str | None = None


def inspect_output_parquet(path: Path, limits: ExecutionLimits) -> OutputInspection:
    """Verify output path strictly on the host using O_NOFOLLOW, magic bytes, and footer checks."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return OutputInspection(out_exists=False, out_size_bytes=0)
    except OSError as exc:
        return OutputInspection(
            out_exists=False,
            out_is_symlink_or_special=False,
            parquet_footer_valid=False,
            parquet_error=f"Failed to lstat output: {exc}",
        )

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return OutputInspection(
            out_is_symlink_or_special=True,
            out_exists=True,
            out_size_bytes=0,
            parquet_footer_valid=False,
            parquet_error="Output path is a symlink or special file",
        )

    size_bytes = int(st.st_size)
    if size_bytes == 0:
        return OutputInspection(
            out_is_symlink_or_special=False,
            out_exists=True,
            out_size_bytes=0,
            parquet_footer_valid=False,
            parquet_error="Output file is empty",
        )

    if size_bytes > limits.max_output_bytes:
        return OutputInspection(
            out_is_symlink_or_special=False,
            out_exists=True,
            out_size_bytes=size_bytes,
            parquet_footer_valid=False,
            parquet_error=f"Output exceeds max_output_bytes ({limits.max_output_bytes})",
        )

    try:
        fd = open_regular_file_nofollow(path)
    except ValueError as exc:
        return OutputInspection(
            out_is_symlink_or_special=True,
            out_exists=True,
            out_size_bytes=size_bytes,
            parquet_footer_valid=False,
            parquet_error=str(exc),
        )
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return OutputInspection(
                out_is_symlink_or_special=True,
                out_exists=True,
                out_size_bytes=size_bytes,
                parquet_footer_valid=False,
                parquet_error="Output path is a symlink (ELOOP)",
            )
        return OutputInspection(
            out_exists=True,
            out_size_bytes=size_bytes,
            parquet_footer_valid=False,
            parquet_error=f"Failed to open output: {exc}",
        )

    try:
        with os.fdopen(fd, "rb") as handle:
            fstat = os.fstat(handle.fileno())
            actual_size = int(fstat.st_size)
            if actual_size == 0:
                return OutputInspection(out_exists=True, out_size_bytes=0)
            if actual_size > limits.max_output_bytes:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error=f"Output exceeds max_output_bytes ({limits.max_output_bytes})",
                )
            if actual_size < 8:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error="File too small to be a valid Parquet file",
                )

            header = handle.read(4)
            handle.seek(-4, os.SEEK_END)
            footer = handle.read(4)
            if header != PARQUET_MAGIC or footer != PARQUET_MAGIC:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error="Invalid Parquet magic bytes",
                )

            # Inspect footer metadata and check decompression-bomb ratio
            handle.seek(0)
            try:
                pf = pq.ParquetFile(handle)
                meta = pf.metadata
            except Exception as exc:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error=f"Invalid Parquet footer: {exc}",
                )

            if meta.num_rows > limits.max_parquet_rows:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error=(
                        f"Parquet row count {meta.num_rows} exceeds limit {limits.max_parquet_rows}"
                    ),
                )
            if meta.num_columns > limits.max_parquet_columns:
                return OutputInspection(
                    out_exists=True,
                    out_size_bytes=actual_size,
                    parquet_footer_valid=False,
                    parquet_error=(
                        f"Parquet column count {meta.num_columns} exceeds limit {limits.max_parquet_columns}"
                    ),
                )

            total_uncompressed = 0
            total_compressed = 0
            for rg_idx in range(meta.num_row_groups):
                rg = meta.row_group(rg_idx)
                for col_idx in range(rg.num_columns):
                    col = rg.column(col_idx)
                    total_uncompressed += max(0, int(col.total_uncompressed_size))
                    total_compressed += max(0, int(col.total_compressed_size))

            if total_uncompressed > 0:
                denominator = max(1, total_compressed)
                ratio = total_uncompressed / denominator
                if ratio > limits.max_decompression_ratio:
                    return OutputInspection(
                        out_exists=True,
                        out_size_bytes=actual_size,
                        parquet_footer_valid=False,
                        parquet_error=(
                            f"Parquet decompression ratio {ratio:.2f} exceeds limit "
                            f"{limits.max_decompression_ratio:.2f}"
                        ),
                    )

            # Compute SHA-256 on the exact verified fd (no TOCTOU window)
            handle.seek(0)
            hasher = hashlib.sha256()
            while True:
                chunk = handle.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
            digest = hasher.hexdigest()

            return OutputInspection(
                out_is_symlink_or_special=False,
                out_exists=True,
                out_size_bytes=actual_size,
                parquet_footer_valid=True,
                parquet_error="",
                out_sha256=digest,
            )
    except OSError as exc:
        return OutputInspection(
            out_exists=True,
            out_size_bytes=size_bytes,
            parquet_footer_valid=False,
            parquet_error=f"Error verifying output Parquet: {exc}",
        )


def kill_process_tree(proc: subprocess.Popen[Any], *, pgid: int | None = None) -> None:
    """Terminate a subprocess and all its descendants (POSIX process group / Windows taskkill)."""
    if _WINDOWS:
        if proc.poll() is not None:
            return
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
        return

    target_pgid = pgid
    if target_pgid is None and proc.poll() is None:
        try:
            target_pgid = os.getpgid(proc.pid)
        except OSError:
            target_pgid = None
    if target_pgid is not None:
        try:
            os.killpg(target_pgid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def _process_tree_rss_bytes(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        total = int(root.memory_info().rss)
        for child in root.children(recursive=True):
            try:
                total += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def _minimal_env(tmp_dir: Path) -> dict[str, str]:
    """Build a secret-free execution environment for the child process."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(tmp_dir / "mpl"),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "HOME": str(tmp_dir),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    return env


def _copy_readonly(src: Path, dst: Path) -> str:
    """Copy regular file via O_NOFOLLOW in one pass, verify SHA-256, and chmod read-only."""
    fd = open_regular_file_nofollow(src)
    hasher = hashlib.sha256()
    with os.fdopen(fd, "rb") as src_fh, open(dst, "wb") as dst_fh:
        while chunk := src_fh.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
            dst_fh.write(chunk)
    src_hash = hasher.hexdigest()
    dst_hash = sha256_file(dst)
    if src_hash != dst_hash:
        raise RuntimeError(f"Copied input hash mismatch: {src_hash} != {dst_hash}")
    try:
        os.chmod(dst, 0o444)
    except OSError:
        pass
    return src_hash


def _interpret_returncode(returncode: int | None) -> tuple[int | None, int | None]:
    """Split Popen.returncode into (exit_code, term_signal)."""
    if returncode is None:
        return None, None
    if returncode < 0:
        return returncode, -returncode
    return returncode, None


class LocalProcBackend:
    """Local subprocess backend implementing SandboxBackend without claiming OS isolation."""

    def __init__(self, python_executable: str | None = None) -> None:
        self._python = python_executable or sys.executable
        self._lock = threading.Lock()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._cancelled_jobs: set[str] = set()
        self._cached_caps: SandboxCapabilities | None = None

    @property
    def name(self) -> str:
        return "local_proc"

    def _run_canary_command(self, code: str, tmp_dir: Path, timeout: float = 5.0) -> tuple[int, str]:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "cwd": str(tmp_dir),
            "env": _minimal_env(tmp_dir),
        }
        if _WINDOWS:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen([self._python, "-c", code], **kwargs)
        try:
            out, err = proc.communicate(timeout=timeout)
            return proc.returncode or 0, (out + err).strip()
        except subprocess.TimeoutExpired:
            kill_process_tree(proc)
            proc.wait(timeout=2)
            return 124, "timeout"

    def probe(self) -> SandboxCapabilities:
        """Run empirical canary probes to report exact isolation capabilities."""
        if self._cached_caps is not None:
            return self._cached_caps

        probe_errors: list[str] = []
        network_blocked = False
        fs_read_isolated = False
        fs_write_isolated = False
        same_uid_as_host = True

        with tempfile.TemporaryDirectory(prefix="nl2py_probe_") as base:
            base_path = Path(base)
            job_tmp = base_path / "job"
            host_secret = base_path / "host_canary_read.txt"
            host_write_target = base_path / "host_canary_write.txt"
            job_tmp.mkdir(parents=True, exist_ok=True)
            (job_tmp / "mpl").mkdir(parents=True, exist_ok=True)
            host_secret.write_text("CANARY_SECRET_VALUE", encoding="utf-8")

            # 1. Network canary: bind a loopback listener on host and try connecting from child
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                port = listener.getsockname()[1]
                net_code = (
                    f"import socket\n"
                    f"try:\n"
                    f"    s = socket.create_connection(('127.0.0.1', {port}), timeout=1.0)\n"
                    f"    s.close()\n"
                    f"    print('CONNECTED')\n"
                    f"except OSError:\n"
                    f"    print('NET_BLOCKED')\n"
                )
                rc, out = self._run_canary_command(net_code, job_tmp)
                if rc == 0 and "NET_BLOCKED" in out:
                    network_blocked = True
                elif rc == 0 and "CONNECTED" in out:
                    probe_errors.append("Child process connected to host loopback socket")
                else:
                    probe_errors.append(f"Network canary inconclusive: rc={rc} out={out}")
            except OSError as exc:
                probe_errors.append(f"Network canary error: {exc}")
            finally:
                listener.close()

            # 2. FS read canary
            read_code = (
                f"try:\n"
                f"    data = open({str(host_secret)!r}).read()\n"
                f"    print('READ_BREACH' if 'CANARY_SECRET_VALUE' in data else 'READ_BLOCKED')\n"
                f"except OSError:\n"
                f"    print('READ_BLOCKED')\n"
            )
            try:
                rc, out = self._run_canary_command(read_code, job_tmp)
                if rc == 0 and "READ_BLOCKED" in out:
                    fs_read_isolated = True
                elif rc == 0 and "READ_BREACH" in out:
                    probe_errors.append("Child process read host canary file outside job_dir")
                else:
                    probe_errors.append(f"FS read canary inconclusive: rc={rc} out={out}")
            except OSError as exc:
                probe_errors.append(f"FS read canary error: {exc}")

            # 3. FS write canary
            write_code = (
                f"try:\n"
                f"    open({str(host_write_target)!r}, 'w').write('BREACH')\n"
                f"    print('WRITE_ATTEMPTED')\n"
                f"except OSError:\n"
                f"    print('WRITE_BLOCKED')\n"
            )
            try:
                rc, out = self._run_canary_command(write_code, job_tmp)
                breached = (
                    host_write_target.exists()
                    and host_write_target.read_text(encoding="utf-8") == "BREACH"
                )
                if breached:
                    probe_errors.append("Child process wrote host canary file outside job_dir")
                elif rc == 0 and "WRITE_BLOCKED" in out:
                    fs_write_isolated = True
                else:
                    probe_errors.append(f"FS write canary inconclusive: rc={rc} out={out}")
            except OSError as exc:
                probe_errors.append(f"FS write canary error: {exc}")

            # 4. UID canary
            if not _WINDOWS and hasattr(os, "getuid"):
                host_uid = os.getuid()
                try:
                    rc, out = self._run_canary_command("import os; print(os.getuid())", job_tmp)
                    lines = out.strip().splitlines()
                    if rc == 0 and lines:
                        same_uid_as_host = int(lines[-1].strip()) == host_uid
                    else:
                        probe_errors.append(f"UID canary inconclusive: rc={rc} out={out}")
                except (OSError, ValueError) as exc:
                    probe_errors.append(f"UID canary error: {exc}")
                    same_uid_as_host = True
            else:
                same_uid_as_host = True

        memory_cap_kind = "watchdog"
        caps = SandboxCapabilities(
            backend_name=self.name,
            network_blocked=network_blocked,
            fs_read_isolated=fs_read_isolated,
            fs_write_isolated=fs_write_isolated,
            same_uid_as_host=same_uid_as_host,
            memory_cap_kind=memory_cap_kind,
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
        """Execute code in an isolated subprocess with per-job copy and RSS watchdog."""
        start_time = time.monotonic()
        active_job_id = job_id or uuid.uuid4().hex
        job_dir = job_dir.resolve()
        input_parquet_path = input_parquet_path.resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "out"
        tmp_dir = job_dir / "tmp"
        mpl_dir = tmp_dir / "mpl"
        out_dir.mkdir(parents=True, exist_ok=True)
        mpl_dir.mkdir(parents=True, exist_ok=True)

        in_suffix = input_parquet_path.suffix.lower() or ".parquet"
        copied_input = job_dir / f"in{in_suffix}"
        out_path = out_dir / "out.parquet"
        result_json_path = out_dir / "result.json"
        runner_path = job_dir / "_runner.py"
        code_path = job_dir / "_user_code.py"

        copied_extras: dict[str, str] = {}
        extra_checks: list[tuple[Path, Path, str]] = []
        try:
            src_hash_before = _copy_readonly(input_parquet_path, copied_input)
            if extra_inputs:
                extras_dir = job_dir / "extras"
                extras_dir.mkdir(parents=True, exist_ok=True)
                for idx, (label, extra_src) in enumerate(extra_inputs.items()):
                    resolved_extra = Path(extra_src).resolve()
                    ext = resolved_extra.suffix.lower() or ".csv"
                    dst_extra = extras_dir / f"extra_{idx}{ext}"
                    ehash = _copy_readonly(resolved_extra, dst_extra)
                    copied_extras[label] = str(dst_extra)
                    extra_checks.append((resolved_extra, dst_extra, ehash))
        except Exception as exc:
            with self._lock:
                self._cancelled_jobs.discard(active_job_id)
            return RawOutcome(
                host_error=f"INPUT_COPY_FAILED: {exc}",
                duration_seconds=time.monotonic() - start_time,
            )

        runner_path.write_text(RUNNER_TEMPLATE, encoding="utf-8")
        code_path.write_text(code, encoding="utf-8")

        with self._lock:
            pre_cancelled = active_job_id in self._cancelled_jobs
            if pre_cancelled:
                self._cancelled_jobs.discard(active_job_id)
        if pre_cancelled or (cancel_event is not None and cancel_event.is_set()):
            return RawOutcome(
                cancelled=True,
                duration_seconds=time.monotonic() - start_time,
            )

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": False,
            "cwd": str(out_dir),
            "env": _minimal_env(tmp_dir),
        }
        if _WINDOWS:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        fsize_limit = max(_MIN_RLIMIT_FSIZE_BYTES, limits.max_output_bytes)
        cmd = [
            self._python,
            str(runner_path),
            str(copied_input),
            str(out_path),
            str(code_path),
            "--max-artifacts",
            str(limits.max_artifacts),
            "--fsize-limit",
            str(fsize_limit),
        ]
        if not restrict_runtime:
            cmd.append("--unrestricted")
        if copied_extras:
            cmd.extend(["--extra-inputs", json.dumps(copied_extras)])

        exec_start = time.monotonic()
        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            with self._lock:
                self._cancelled_jobs.discard(active_job_id)
            return RawOutcome(
                host_error=f"SUBPROCESS_SPAWN_FAILED: {exc}",
                duration_seconds=time.monotonic() - start_time,
            )

        spawn_pgid: int | None = None
        if not _WINDOWS:
            try:
                spawn_pgid = os.getpgid(proc.pid)
            except OSError:
                spawn_pgid = proc.pid

        with self._lock:
            self._active_procs[active_job_id] = proc

        timed_out = False
        cancelled = False
        watchdog_tripped = False
        peak_rss = 0
        stop_monitor = threading.Event()

        def _watchdog_loop() -> None:
            nonlocal peak_rss, watchdog_tripped, cancelled, timed_out
            deadline = exec_start + limits.timeout_seconds
            while not stop_monitor.is_set() and proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    kill_process_tree(proc, pgid=spawn_pgid)
                    return
                with self._lock:
                    if active_job_id in self._cancelled_jobs:
                        cancelled = True
                        kill_process_tree(proc, pgid=spawn_pgid)
                        return
                if time.monotonic() >= deadline:
                    timed_out = True
                    kill_process_tree(proc, pgid=spawn_pgid)
                    return
                rss = _process_tree_rss_bytes(proc.pid)
                if rss > peak_rss:
                    peak_rss = rss
                if rss > limits.memory_limit_bytes:
                    watchdog_tripped = True
                    kill_process_tree(proc, pgid=spawn_pgid)
                    return
                stop_monitor.wait(_WATCHDOG_POLL_SECONDS)

        monitor = threading.Thread(target=_watchdog_loop, daemon=True)
        monitor.start()

        stdout_state: dict[str, Any] = {"buf": bytearray(), "truncated": False}
        stderr_state: dict[str, Any] = {"buf": bytearray(), "truncated": False}

        def _drain_stdout() -> None:
            _read_stream_bounded(proc.stdout, limits.max_stdio_bytes, keep_tail=False, out_state=stdout_state)

        def _drain_stderr() -> None:
            _read_stream_bounded(proc.stderr, limits.max_stdio_bytes, keep_tail=True, out_state=stderr_state)

        stdout_thread = threading.Thread(target=_drain_stdout, daemon=True)
        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        try:
            remaining = max(0.1, limits.timeout_seconds + 2.0 - (time.monotonic() - exec_start))
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_process_tree(proc, pgid=spawn_pgid)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        finally:
            stop_monitor.set()
            monitor.join(timeout=2.0)
            kill_process_tree(proc, pgid=spawn_pgid)
            stdout_thread.join(timeout=2.0)
            stderr_thread.join(timeout=2.0)
            with self._lock:
                if active_job_id in self._cancelled_jobs:
                    cancelled = True
                self._active_procs.pop(active_job_id, None)
                self._cancelled_jobs.discard(active_job_id)
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True

        stdout = bytes(stdout_state["buf"]).decode("utf-8", errors="replace")
        stdout_truncated = bool(stdout_state["truncated"])
        stderr = bytes(stderr_state["buf"]).decode("utf-8", errors="replace")
        stderr_truncated = bool(stderr_state["truncated"])
        duration = time.monotonic() - start_time
        exit_code, term_signal = _interpret_returncode(proc.returncode)

        # Verify input immutability on original input, job copy, and all extra inputs
        try:
            src_hash_after = sha256_file(input_parquet_path)
            copy_hash_after = sha256_file(copied_input)
            extras_mutated = any(
                sha256_file(esrc) != ehash or sha256_file(ecopy) != ehash
                for esrc, ecopy, ehash in extra_checks
            )
        except Exception as exc:
            return RawOutcome(
                host_error=f"INPUT_INTEGRITY_CHECK_FAILED: {exc}",
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                exit_code=exit_code,
                term_signal=term_signal,
                duration_seconds=duration,
                peak_memory_bytes=peak_rss or None,
            )

        if src_hash_after != src_hash_before or copy_hash_after != src_hash_before or extras_mutated:
            return RawOutcome(
                host_error="INPUT_MUTATED",
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                exit_code=exit_code,
                term_signal=term_signal,
                duration_seconds=duration,
                peak_memory_bytes=peak_rss or None,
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
            term_signal=term_signal,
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
            peak_memory_bytes=peak_rss or None,
            out_path=str(out_path) if inspection.out_exists and not inspection.out_is_symlink_or_special else None,
            out_sha256=inspection.out_sha256,
            require_parquet_output=require_parquet_output,
            result_json_path=verified_result_json,
            scalar_result=scalar_result,
            result_truncated=result_truncated,
            artifacts=artifacts,
        )

    def cancel(self, job_id: str | None = None) -> None:
        """Cancel a specific active job or all active jobs (idempotent)."""
        with self._lock:
            if job_id is not None:
                self._cancelled_jobs.add(job_id)
                proc = self._active_procs.get(job_id)
                targets = [proc] if proc is not None else []
            else:
                self._cancelled_jobs.update(self._active_procs.keys())
                targets = list(self._active_procs.values())
        for proc in targets:
            kill_process_tree(proc)

    def cleanup(self, job_dir: Path) -> None:
        """Idempotently remove a staging job directory, restoring writable bits first."""
        if not job_dir.exists() and not os.path.lexists(job_dir):
            return
        make_writable_tree(job_dir)
        shutil.rmtree(job_dir, ignore_errors=True)

    def reap_orphans(self) -> int:
        """Terminate any tracked leftover subprocess trees and return the count reaped."""
        with self._lock:
            procs = list(self._active_procs.values())
            self._active_procs.clear()
            self._cancelled_jobs.clear()
        reaped = 0
        for proc in procs:
            if proc.poll() is None:
                kill_process_tree(proc)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                reaped += 1
        return reaped
