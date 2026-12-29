"""Stdio MCP server exposing inspect_dataset, run_python_code, and optional query_python_agent."""

from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import os
import shutil
import stat
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import SecretStr, ValidationError

from backends.local_proc import LocalProcBackend
from core.ast_guard import ALLOWED_CHART_EXTENSIONS, check_code
from core.config import LLMClient, Settings, load_settings
from core.contracts import ExecutionLimits, classify
from core.data_loader import detect_format, table_summary_from_df
from core.envelope import graph_result_to_envelope, make_envelope
from core.fs_utils import open_regular_file_nofollow
from core.profiler import profile_dataset

_MAX_TOP_K = 50
_MAX_SAMPLE_ROWS = 20
_COPY_CHUNK_BYTES = 1024 * 1024
_TEMP_WORKSPACES: list[Path] = []
_INIT_LOCK = threading.Lock()
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def _cleanup_temp_workspaces() -> None:
    while _TEMP_WORKSPACES:
        ws = _TEMP_WORKSPACES.pop()
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)


atexit.register(_cleanup_temp_workspaces)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY_VALUES


def _ensure_runtime_env() -> None:
    """Force headless Matplotlib backend and ensure a writable MPLCONFIGDIR."""
    os.environ["MPLBACKEND"] = "Agg"
    mpl_dir_raw = os.environ.get("MPLCONFIGDIR", "").strip()
    if mpl_dir_raw:
        mpl_dir = Path(mpl_dir_raw)
        try:
            mpl_dir.mkdir(parents=True, exist_ok=True)
            if os.access(mpl_dir, os.W_OK | os.X_OK):
                return
        except OSError:
            pass
    default_mpl = Path(tempfile.gettempdir()) / "nl2py_mpl_config"
    default_mpl.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(default_mpl)


def _blank_secrets(settings: Settings) -> Settings:
    """Return a copy of settings with all LLM API secret fields cleared."""
    return settings.model_copy(
        update={
            "llm_api_key": SecretStr(""),
            "llm_api_key_2": SecretStr(""),
            "llm_api_keys": SecretStr(""),
            "mcp_disable_llm": True,
        }
    )


def _build_backend(settings: Settings) -> Any:
    """Instantiate the configured sandbox backend strictly (never fall back)."""
    if settings.sandbox_backend == "docker":
        from backends.docker_backend import DockerBackend

        return DockerBackend(image=settings.sandbox_docker_image)
    if settings.sandbox_backend == "local":
        return LocalProcBackend()
    raise ValueError(
        f"Invalid SANDBOX_BACKEND={settings.sandbox_backend!r}; expected strictly 'local' or 'docker'."
    )


def _default_deps(settings: Settings) -> Any:
    if settings.mcp_disable_llm:
        raise RuntimeError("LLM dependencies are disabled in zero-LLM MCP mode.")
    from core.engine import SandboxEngine
    from src.nodes import PipelineDeps

    if settings.mcp_workspace_dir:
        workspace = Path(settings.mcp_workspace_dir).resolve()
    else:
        workspace = Path(tempfile.mkdtemp(prefix="nl_to_python_agent_mcp_"))
        _TEMP_WORKSPACES.append(workspace)
    backend = _build_backend(settings)
    engine = SandboxEngine(
        backend,
        workspace,
        trust_generated_code=settings.trust_generated_code,
    )
    return PipelineDeps(engine=engine, llm_client=LLMClient(settings))


def _resolve_root(raw: Path | str, *, label: str) -> tuple[Path, Path]:
    raw_abs = Path(os.path.abspath(str(raw)))
    if os.path.islink(raw_abs):
        raise ValueError(f"{label} '{raw}' must not be a symlink")
    return raw_abs, raw_abs.resolve()


def _resolve_allowed_data_root(override: Path | str | None, settings: Settings) -> tuple[Path, Path]:
    raw = override if override is not None else (settings.mcp_allowed_data_root or Path.cwd())
    return _resolve_root(raw, label="MCP_ALLOWED_DATA_ROOT")


def _resolve_allowed_output_root(override: Path | str | None, settings: Settings) -> tuple[Path, Path] | None:
    raw = override if override is not None else settings.mcp_allowed_output_root
    if raw is None or not str(raw).strip():
        return None
    return _resolve_root(raw, label="MCP_ALLOWED_OUTPUT_ROOT")


def _assert_no_symlinks_under_root(
    raw_path: str,
    allowed_root: Path,
    *,
    raw_root: Path | None = None,
    label: str,
) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise ValueError(f"{label} must be a non-empty valid path")
    candidate = Path(raw_path)
    if ".." in candidate.parts:
        raise ValueError(f"{label} '{raw_path}' must not contain parent traversal ('..')")
    if not candidate.is_absolute():
        candidate = allowed_root / candidate

    rel: Path | None = None
    try:
        rel = candidate.relative_to(allowed_root)
    except ValueError:
        if raw_root is not None:
            try:
                rel = candidate.relative_to(raw_root)
            except ValueError:
                rel = None
    if rel is None:
        raise ValueError(f"{label} '{raw_path}' must be inside allowed root '{allowed_root}'")

    cur = allowed_root
    for part in rel.parts:
        cur = cur / part
        if os.path.islink(cur):
            raise ValueError(f"{label} '{raw_path}' contains symlink component '{cur}'")

    resolved = cur.resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(f"{label} '{raw_path}' escapes allowed root '{allowed_root}'") from exc
    return cur


def _validate_dataset_path(
    dataset_path: str,
    allowed_root: Path,
    *,
    raw_root: Path | None = None,
) -> Path:
    safe_path = _assert_no_symlinks_under_root(
        dataset_path,
        allowed_root,
        raw_root=raw_root,
        label="dataset_path",
    )
    detect_format(safe_path)
    fd = open_regular_file_nofollow(safe_path)
    os.close(fd)
    return safe_path


def _validate_output_dir(
    output_dir: str,
    output_root_pair: tuple[Path, Path] | None,
    data_root: Path,
) -> Path:
    if output_root_pair is None:
        raise ValueError("MCP_ALLOWED_OUTPUT_ROOT must be configured when output_dir is specified.")
    raw_output_root, output_root = output_root_pair
    safe_out = _assert_no_symlinks_under_root(
        output_dir,
        output_root,
        raw_root=raw_output_root,
        label="output_dir",
    )
    if safe_out.is_relative_to(data_root) or data_root.is_relative_to(safe_out):
        raise ValueError(
            f"output_dir '{output_dir}' must not overlap read-only data root '{data_root}'"
        )
    if os.path.lexists(safe_out):
        st = os.lstat(safe_out)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"output_dir '{output_dir}' must be a regular directory (not a symlink or file)")
        with os.scandir(safe_out) as entries:
            if any(entries):
                raise ValueError(f"output_dir '{output_dir}' must be empty")
    return safe_out


def _ensure_dir_no_symlinks(target: Path, root: Path) -> None:
    rel = target.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"Refusing to traverse non-directory or symlink '{cur}'")
        else:
            cur.mkdir(mode=0o700, exist_ok=False)


def _artifact_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in ALLOWED_CHART_EXTENSIONS:
        return "chart"
    if ext == ".parquet":
        return "parquet"
    return "file"


def _copy_file_exclusive_nofollow(src: Path, dst: Path, *, kind: str) -> dict[str, Any]:
    """Copy a regular file strictly with O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW."""
    src_fd = open_regular_file_nofollow(src)
    write_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        write_flags |= os.O_NOFOLLOW

    hasher = hashlib.sha256()
    size_bytes = 0
    dst_fd: int | None = None
    dst_created = False
    try:
        with os.fdopen(src_fd, "rb") as src_fh:
            dst_fd = os.open(dst, write_flags, 0o600)
            dst_created = True
            with os.fdopen(dst_fd, "wb") as dst_fh:
                dst_fd = None
                while chunk := src_fh.read(_COPY_CHUNK_BYTES):
                    hasher.update(chunk)
                    dst_fh.write(chunk)
                    size_bytes += len(chunk)
    except Exception:
        if dst_fd is not None:
            os.close(dst_fd)
        if dst_created:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return {
        "path": str(dst.resolve()),
        "kind": kind,
        "size_bytes": size_bytes,
        "sha256": hasher.hexdigest(),
    }


def _persist_artifacts(
    raw: Any,
    job_dir: Path,
    safe_out_dir: Path,
    output_root: Path,
) -> list[dict[str, Any]]:
    _ensure_dir_no_symlinks(safe_out_dir, output_root)
    with os.scandir(safe_out_dir) as entries:
        if any(entries):
            raise ValueError(f"output_dir '{safe_out_dir}' is no longer empty")

    persisted: list[dict[str, Any]] = []
    raw_stage_root = job_dir / "out"
    out_stage_resolved = raw_stage_root.resolve()

    for src_art in raw.artifacts or ():
        sp = Path(src_art)
        if not os.path.lexists(sp):
            continue
        _assert_no_symlinks_under_root(
            str(sp),
            out_stage_resolved,
            raw_root=raw_stage_root,
            label="artifact",
        )
        rel = sp.resolve().relative_to(out_stage_resolved)
        if ".." in rel.parts:
            raise ValueError(f"Refusing unsafe artifact path: {rel}")
        dst = safe_out_dir / rel
        if dst.parent != safe_out_dir:
            _ensure_dir_no_symlinks(dst.parent, safe_out_dir)
        persisted.append(_copy_file_exclusive_nofollow(sp, dst, kind=_artifact_kind(sp)))

    if raw.out_path and os.path.lexists(raw.out_path) and raw.parquet_footer_valid:
        out_p = Path(raw.out_path)
        _assert_no_symlinks_under_root(
            str(out_p),
            out_stage_resolved,
            raw_root=raw_stage_root,
            label="result_df.parquet",
        )
        dst_pq = safe_out_dir / "result_df.parquet"
        persisted.append(_copy_file_exclusive_nofollow(out_p, dst_pq, kind="parquet"))

    return persisted


def create_mcp_server(
    deps: Any | None = None,
    *,
    allowed_data_root: Path | str | None = None,
    allowed_output_root: Path | str | None = None,
    disable_llm: bool | None = None,
) -> MCPServer:
    """Create the MCPServer instance with confined RO/RW roots and unified JSON envelope."""
    _ensure_runtime_env()
    effective_disable_llm = _env_truthy("MCP_DISABLE_LLM") if disable_llm is None else bool(disable_llm)
    with contextlib.redirect_stdout(sys.stderr):
        settings = load_settings(load_env_file=not effective_disable_llm)
        if settings.mcp_disable_llm:
            effective_disable_llm = True
        if effective_disable_llm:
            settings = _blank_secrets(settings)

    server = MCPServer(
        name="nl-to-python-agent",
        instructions=(
            "Dataset-agnostic Python analytics agent. Tool calls run non-blocking "
            "as caller_type='llm' against Parquet/CSV/TSV/JSON/JSONL files inside the configured data root."
        ),
    )

    runtime: dict[str, Any] = {
        "deps": deps,
        "graph": None,
        "settings": settings,
        "backend": None,
        "backend_key": None,
    }
    raw_data_root, data_root = _resolve_allowed_data_root(allowed_data_root, settings)
    output_root_pair = _resolve_allowed_output_root(allowed_output_root, settings)

    def _get_deps() -> Any:
        with _INIT_LOCK:
            if runtime["deps"] is None:
                runtime["deps"] = _default_deps(runtime["settings"])
            return runtime["deps"]

    def _get_graph() -> Any:
        from src.graph import build_graph

        active_deps = _get_deps()
        with _INIT_LOCK:
            if runtime["graph"] is None:
                runtime["graph"] = build_graph(active_deps)
            return runtime["graph"]

    @server.tool()
    def inspect_dataset(
        dataset_path: str,
        top_k: int = 5,
        sample_rows: int = 3,
    ) -> dict[str, Any]:
        """Profile a Parquet/CSV/TSV/JSON/JSONL dataset on the host (zero LLM)."""
        with contextlib.redirect_stdout(sys.stderr):
            if not (1 <= top_k <= _MAX_TOP_K):
                raise ValueError(f"top_k must be between 1 and {_MAX_TOP_K}")
            if not (0 <= sample_rows <= _MAX_SAMPLE_ROWS):
                raise ValueError(f"sample_rows must be between 0 and {_MAX_SAMPLE_ROWS}")
            safe_path = _validate_dataset_path(dataset_path, data_root, raw_root=raw_data_root)
            profile = profile_dataset(safe_path, top_k=top_k, sample_rows=sample_rows)
            tables = [
                {
                    "name": safe_path.stem,
                    "path": str(safe_path),
                    "row_count": profile.row_count,
                    "column_count": profile.column_count,
                }
            ]
            return make_envelope(
                "ok",
                result=profile.model_dump(),
                tables=tables,
                meta={"path": str(safe_path)},
            )

    @server.tool()
    def run_python_code(
        code: str,
        dataset_path: str | None = None,
        dataset_paths: list[str] | None = None,
        output_dir: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        """Run AST-guarded Python/Pandas code directly against confined dataset(s) (zero LLM)."""
        with contextlib.redirect_stdout(sys.stderr):
            raw_paths: list[str] = []
            if dataset_path is not None and dataset_path.strip():
                raw_paths.append(dataset_path)
            if dataset_paths:
                raw_paths.extend(p for p in dataset_paths if p and p.strip())
            if not raw_paths:
                return make_envelope(
                    "error",
                    error="At least one of dataset_path or dataset_paths is required.",
                    error_type="MISSING_DATA_PATH",
                    code=code,
                )

            safe_paths = [
                _validate_dataset_path(p, data_root, raw_root=raw_data_root)
                for p in raw_paths
            ]
            primary_path = safe_paths[0]
            seen_stems: set[str] = {primary_path.stem.lower()}
            extra_inputs: dict[str, Path] = {}
            for extra in safe_paths[1:]:
                stem_key = extra.stem.lower()
                if stem_key in seen_stems:
                    return make_envelope(
                        "error",
                        error=(
                            f"Duplicate dataset stem '{extra.stem}' (case-insensitive collision). "
                            "Rename files to use unique stems."
                        ),
                        error_type="DUPLICATE_DATA_STEM",
                        code=code,
                    )
                seen_stems.add(stem_key)
                extra_inputs[extra.stem] = extra

            safe_out_dir: Path | None = None
            if output_dir is not None:
                safe_out_dir = _validate_output_dir(output_dir, output_root_pair, data_root)

            guard = check_code(code)
            if not guard.allowed:
                err_type = "SYNTAX_ERROR" if guard.syntax_error else "DISALLOWED_OPERATION"
                msg = "; ".join(v.message for v in guard.violations)
                return make_envelope("failed", error=msg, error_type=err_type, code=code, stderr=msg)

            active_deps = runtime["deps"]
            if active_deps is not None:
                engine = active_deps.engine
                caps = engine.capabilities
                if not caps.untrusted_code_safe and not engine.trust_generated_code:
                    return make_envelope(
                        "failed",
                        error="Execution denied by sandbox policy (set TRUST_GENERATED_CODE=true to opt in on local_proc).",
                        error_type="POLICY_DENIED",
                        code=code,
                    )
                # Always execute on the configured engine backend (never downgrade Docker -> local_proc).
                backend = engine.backend
            else:
                try:
                    active_settings = load_settings(load_env_file=not effective_disable_llm)
                    if effective_disable_llm:
                        active_settings = _blank_secrets(active_settings)
                    cache_key = (active_settings.sandbox_backend, active_settings.sandbox_docker_image)
                    with _INIT_LOCK:
                        if runtime["backend"] is None or runtime["backend_key"] != cache_key:
                            runtime["backend"] = _build_backend(active_settings)
                            runtime["backend_key"] = cache_key
                        backend = runtime["backend"]
                except (ValidationError, ValueError) as exc:
                    return make_envelope(
                        "error",
                        error=str(exc),
                        error_type="INFRA_SANDBOX_ERROR",
                        code=code,
                    )
                caps = backend.probe()
                if not caps.untrusted_code_safe and not active_settings.trust_generated_code:
                    return make_envelope(
                        "failed",
                        error="Execution denied by sandbox policy (set TRUST_GENERATED_CODE=true to opt in on local_proc).",
                        error_type="POLICY_DENIED",
                        code=code,
                    )

            limits = ExecutionLimits(timeout_seconds=max(1.0, min(120.0, float(timeout_seconds))))
            with tempfile.TemporaryDirectory(prefix="nl2py_mcp_run_") as tmp_dir:
                job_dir = Path(tmp_dir) / "job"
                raw = backend.execute(
                    code,
                    primary_path,
                    job_dir,
                    limits,
                    require_parquet_output=False,
                    extra_inputs=extra_inputs or None,
                )
                err_type_enum, err_msg = classify(raw, limits)
                result_payload: Any = raw.scalar_result
                tables_out: list[dict[str, Any]] = []
                artifacts_out: list[dict[str, Any]] = []
                if raw.out_path and Path(raw.out_path).exists() and raw.parquet_footer_valid:
                    import pandas as pd

                    out_df = pd.read_parquet(raw.out_path)
                    tables_out.append(table_summary_from_df(out_df, name="result_df"))
                    result_payload = out_df if result_payload is None else {"value": result_payload, "result_df": out_df}

                if err_type_enum is None and safe_out_dir is not None and output_root_pair is not None:
                    artifacts_out = _persist_artifacts(raw, job_dir, safe_out_dir, output_root_pair[1])

            if err_type_enum is not None:
                status = "error" if err_type_enum.value == "INFRA_SANDBOX_ERROR" else "failed"
                return make_envelope(
                    status,
                    error=err_msg,
                    error_type=err_type_enum.value,
                    truncated=bool(raw.stdout_truncated or raw.stderr_truncated or raw.result_truncated),
                    code=code,
                    stdout=raw.stdout,
                    stderr=raw.stderr,
                    tables=tables_out,
                )
            return make_envelope(
                "ok",
                truncated=bool(raw.stdout_truncated or raw.stderr_truncated or raw.result_truncated),
                code=code,
                stdout=raw.stdout,
                stderr=raw.stderr,
                result=result_payload,
                # Without output_dir, temp workspace is cleaned up before returning; omit dangling paths.
                artifacts=artifacts_out,
                tables=tables_out,
                meta={"backend": backend.name, "extra_tables": sorted(extra_inputs.keys())},
            )

    if not effective_disable_llm:
        @server.tool()
        def query_python_agent(
            query: str,
            dataset_path: str,
            max_retries: int = 3,
        ) -> dict[str, Any]:
            """Run an analytics request as caller_type='llm' and return the unified JSON envelope."""
            with contextlib.redirect_stdout(sys.stderr):
                from src.graph import ask

                safe_path = _validate_dataset_path(dataset_path, data_root, raw_root=raw_data_root)
                graph = _get_graph()
                result = ask(
                    graph,
                    query=query,
                    dataset_path=str(safe_path),
                    caller_type="llm",
                    pre_approved=False,
                    max_retries=min(max(0, int(max_retries)), 3),
                )
                return graph_result_to_envelope(result)

    return server


_DEFAULT_MCP: MCPServer | None = None


def get_mcp() -> MCPServer:
    """Lazily instantiate the default MCPServer on first access."""
    global _DEFAULT_MCP
    if _DEFAULT_MCP is None:
        _DEFAULT_MCP = create_mcp_server()
    return _DEFAULT_MCP


def __getattr__(name: str) -> Any:
    if name == "mcp":
        return get_mcp()
    raise AttributeError(f"module 'src.mcp_server' has no attribute {name!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nl-to-python-agent-mcp")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM settings/.env loading and hide query_python_agent.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Start the stdio MCP server."""
    _ensure_runtime_env()
    args = _build_parser().parse_args([] if argv is None else list(argv))
    disable_llm = True if args.no_llm else None
    server = create_mcp_server(disable_llm=disable_llm)
    server.run(transport="stdio")


if __name__ == "__main__":
    main(sys.argv[1:])
