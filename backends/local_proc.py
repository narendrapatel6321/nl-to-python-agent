"""Local subprocess sandbox backend with copy isolation, RSS watchdog, and host verification."""

from __future__ import annotations

import errno
import hashlib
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

from core.contracts import ExecutionLimits, RawOutcome, SandboxCapabilities
from core.profiler import PARQUET_MAGIC, open_regular_file_nofollow

_HASH_CHUNK_BYTES = 1024 * 1024
_WATCHDOG_POLL_SECONDS = 0.025
_WINDOWS = os.name == "nt"

_RUNNER_TEMPLATE = '''"""Isolated job runner executed inside a sandboxed subprocess."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import pandas as pd

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
code_path = Path(sys.argv[3])

code = code_path.read_text(encoding="utf-8")

namespace: dict[str, object] = {
    "__name__": "__main__",
    "INPUT_PATH": str(input_path),
    "OUTPUT_PATH": str(output_path),
    "OUTPUT_DIR": str(output_path.parent),
}

if input_path.exists():
    namespace["df"] = pd.read_parquet(input_path)

try:
    exec(compile(code, "<generated_code>", "exec"), namespace)
except SyntaxError:
    traceback.print_exc()
    sys.exit(2)
except Exception:
    traceback.print_exc()
    sys.exit(1)

if not os.path.lexists(output_path) and "result_df" in namespace:
    res = namespace["result_df"]
    if isinstance(res, pd.DataFrame):
        res.to_parquet(output_path, index=False)
'''


@dataclass
class OutputInspection:
    """Host-derived facts from O_NOFOLLOW inspection of a sandbox output Parquet file."""

    out_is_symlink_or_special: bool = False
    out_exists: bool = False
    out_size_bytes: int = 0
    parquet_footer_valid: bool = False
    parquet_error: str = ""
    out_sha256: str | None = None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a regular file opened with O_NOFOLLOW."""
    fd = open_regular_file_nofollow(path)
    hasher = hashlib.sha256()
    try:
        with os.fdopen(fd, "rb") as handle:
            while True:
                chunk = handle.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    except Exception:
        raise
    return hasher.hexdigest()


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


def make_writable_tree(root: Path) -> None:
    """Restore write permissions recursively so job cleanup can delete read-only copies."""
    if not root.exists() and not os.path.lexists(root):
        return
    if os.path.islink(root):
        return
    try:
        current = os.lstat(root).st_mode
        if stat.S_ISDIR(current):
            os.chmod(root, current | stat.S_IWUSR | stat.S_IXUSR)
            for entry in os.scandir(root):
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    make_writable_tree(Path(entry.path))
                else:
                    try:
                        est = entry.stat(follow_symlinks=False)
                        os.chmod(entry.path, est.st_mode | stat.S_IWUSR)
                    except OSError:
                        pass
        elif stat.S_ISREG(current):
            os.chmod(root, current | stat.S_IWUSR)
    except OSError:
        pass


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a subprocess and all its descendants (POSIX process group / Windows taskkill)."""
    if proc.poll() is not None:
        return
    if _WINDOWS:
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

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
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
    """Copy src to dst (never hardlink!), verify matching SHA-256, and chmod read-only."""
    src_hash = sha256_file(src)
    shutil.copyfile(src, dst)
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
        network_blocked = True
        fs_read_isolated = True
        fs_write_isolated = True
        same_uid_as_host = True

        with tempfile.TemporaryDirectory(prefix="nl2pd_probe_") as base:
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
                    f"import socket, sys\n"
                    f"s = socket.create_connection(('127.0.0.1', {port}), timeout=1.0)\n"
                    f"s.close()\n"
                    f"print('CONNECTED')\n"
                )
                rc, out = self._run_canary_command(net_code, job_tmp)
                if rc == 0 and "CONNECTED" in out:
                    network_blocked = False
                    probe_errors.append("Child process connected to host loopback socket")
            except OSError as exc:
                probe_errors.append(f"Network canary setup error: {exc}")
            finally:
                listener.close()

            # 2. FS read canary
            read_code = (
                f"print(open({str(host_secret)!r}).read())\n"
            )
            rc, out = self._run_canary_command(read_code, job_tmp)
            if rc == 0 and "CANARY_SECRET_VALUE" in out:
                fs_read_isolated = False
                probe_errors.append("Child process read host canary file outside job_dir")

            # 3. FS write canary
            write_code = (
                f"open({str(host_write_target)!r}, 'w').write('BREACH')\n"
                f"print('WROTE')\n"
            )
            rc, out = self._run_canary_command(write_code, job_tmp)
            if host_write_target.exists() and host_write_target.read_text(encoding="utf-8") == "BREACH":
                fs_write_isolated = False
                probe_errors.append("Child process wrote host canary file outside job_dir")

            # 4. UID canary
            if not _WINDOWS and hasattr(os, "getuid"):
                host_uid = os.getuid()
                rc, out = self._run_canary_command("import os; print(os.getuid())", job_tmp)
                if rc == 0:
                    try:
                        same_uid_as_host = int(out.splitlines()[-1].strip()) == host_uid
                    except ValueError:
                        same_uid_as_host = True
            else:
                same_uid_as_host = True

        memory_cap_kind = "job_object" if _WINDOWS else "watchdog"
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
    ) -> RawOutcome:
        """Execute code in an isolated subprocess with per-job copy and RSS watchdog."""
        start_time = time.monotonic()
        active_job_id = job_id or uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / "out"
        tmp_dir = job_dir / "tmp"
        mpl_dir = tmp_dir / "mpl"
        out_dir.mkdir(parents=True, exist_ok=True)
        mpl_dir.mkdir(parents=True, exist_ok=True)

        copied_input = job_dir / "in.parquet"
        out_path = out_dir / "out.parquet"
        runner_path = job_dir / "_runner.py"
        code_path = job_dir / "_user_code.py"

        try:
            src_hash_before = _copy_readonly(input_parquet_path, copied_input)
        except Exception as exc:
            return RawOutcome(
                host_error=f"INPUT_COPY_FAILED: {exc}",
                duration_seconds=time.monotonic() - start_time,
            )

        runner_path.write_text(_RUNNER_TEMPLATE, encoding="utf-8")
        code_path.write_text(code, encoding="utf-8")

        if cancel_event is not None and cancel_event.is_set():
            return RawOutcome(
                cancelled=True,
                duration_seconds=time.monotonic() - start_time,
            )

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "cwd": str(out_dir),
            "env": _minimal_env(tmp_dir),
        }
        if _WINDOWS:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(
                [self._python, str(runner_path), str(copied_input), str(out_path), str(code_path)],
                **popen_kwargs,
            )
        except OSError as exc:
            return RawOutcome(
                host_error=f"SUBPROCESS_SPAWN_FAILED: {exc}",
                duration_seconds=time.monotonic() - start_time,
            )

        with self._lock:
            self._active_procs[active_job_id] = proc

        timed_out = False
        cancelled = False
        watchdog_tripped = False
        peak_rss = 0
        stop_monitor = threading.Event()

        def _watchdog_loop() -> None:
            nonlocal peak_rss, watchdog_tripped, cancelled, timed_out
            deadline = start_time + limits.timeout_seconds
            while not stop_monitor.is_set() and proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    kill_process_tree(proc)
                    return
                with self._lock:
                    if active_job_id in self._cancelled_jobs:
                        cancelled = True
                        kill_process_tree(proc)
                        return
                if time.monotonic() >= deadline:
                    timed_out = True
                    kill_process_tree(proc)
                    return
                rss = _process_tree_rss_bytes(proc.pid)
                if rss > peak_rss:
                    peak_rss = rss
                if rss > limits.memory_limit_bytes:
                    watchdog_tripped = True
                    kill_process_tree(proc)
                    return
                stop_monitor.wait(_WATCHDOG_POLL_SECONDS)

        monitor = threading.Thread(target=_watchdog_loop, daemon=True)
        monitor.start()

        stdout = ""
        stderr = ""
        try:
            remaining = max(0.1, limits.timeout_seconds + 2.0 - (time.monotonic() - start_time))
            stdout, stderr = proc.communicate(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_process_tree(proc)
            stdout, stderr = proc.communicate(timeout=5)
        finally:
            stop_monitor.set()
            monitor.join(timeout=2.0)
            kill_process_tree(proc)
            with self._lock:
                self._active_procs.pop(active_job_id, None)
                self._cancelled_jobs.discard(active_job_id)

        duration = time.monotonic() - start_time
        exit_code, term_signal = _interpret_returncode(proc.returncode)

        # Verify input immutability on BOTH original input and job copy
        try:
            src_hash_after = sha256_file(input_parquet_path)
            copy_hash_after = sha256_file(copied_input)
        except Exception as exc:
            return RawOutcome(
                host_error=f"INPUT_INTEGRITY_CHECK_FAILED: {exc}",
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                term_signal=term_signal,
                duration_seconds=duration,
                peak_memory_bytes=peak_rss or None,
            )

        if src_hash_after != src_hash_before or copy_hash_after != src_hash_before:
            return RawOutcome(
                host_error="INPUT_MUTATED",
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                term_signal=term_signal,
                duration_seconds=duration,
                peak_memory_bytes=peak_rss or None,
            )

        inspection = inspect_output_parquet(out_path, limits)
        artifacts = [
            str(p)
            for p in sorted(out_dir.iterdir())
            if p != out_path and not p.is_symlink() and p.is_file()
        ]

        return RawOutcome(
            host_error=None,
            cancelled=cancelled,
            timed_out=timed_out,
            watchdog_tripped=watchdog_tripped,
            exit_code=exit_code,
            term_signal=term_signal,
            stdout=stdout,
            stderr=stderr,
            out_is_symlink_or_special=inspection.out_is_symlink_or_special,
            out_exists=inspection.out_exists,
            out_size_bytes=inspection.out_size_bytes,
            parquet_footer_valid=inspection.parquet_footer_valid,
            parquet_error=inspection.parquet_error,
            duration_seconds=duration,
            peak_memory_bytes=peak_rss or None,
            out_path=str(out_path) if inspection.out_exists and not inspection.out_is_symlink_or_special else None,
            out_sha256=inspection.out_sha256,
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
