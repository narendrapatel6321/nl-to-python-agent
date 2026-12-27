"""Stdio MCP server exposing inspect_dataset, run_python_code, and query_python_agent."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from backends.local_proc import LocalProcBackend
from core.ast_guard import check_code
from core.config import LLMClient, get_settings
from core.contracts import ExecutionLimits, classify
from core.data_loader import detect_format, table_summary_from_df
from core.envelope import graph_result_to_envelope, make_envelope
from core.fs_utils import open_regular_file_nofollow
from core.profiler import profile_dataset

_MAX_TOP_K = 50
_MAX_SAMPLE_ROWS = 20
_TEMP_WORKSPACES: list[Path] = []
_INIT_LOCK = threading.Lock()


def _cleanup_temp_workspaces() -> None:
    while _TEMP_WORKSPACES:
        ws = _TEMP_WORKSPACES.pop()
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)


atexit.register(_cleanup_temp_workspaces)


def _default_deps() -> Any:
    from core.engine import SandboxEngine
    from src.nodes import PipelineDeps

    settings = get_settings()
    if settings.mcp_workspace_dir:
        workspace = Path(settings.mcp_workspace_dir).resolve()
    else:
        workspace = Path(tempfile.mkdtemp(prefix="nl_to_python_agent_mcp_"))
        _TEMP_WORKSPACES.append(workspace)
    engine = SandboxEngine(
        LocalProcBackend(),
        workspace,
        trust_generated_code=settings.trust_generated_code,
    )
    return PipelineDeps(engine=engine, llm_client=LLMClient(settings))


def _resolve_allowed_root(override: Path | str | None) -> Path:
    if override is not None:
        return Path(override).resolve()
    configured = get_settings().mcp_allowed_data_root
    return Path(configured).resolve() if configured else Path.cwd().resolve()


def _validate_dataset_path(dataset_path: str, allowed_root: Path) -> Path:
    candidate = Path(dataset_path)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"dataset_path '{dataset_path}' must be inside allowed root '{allowed_root}'"
        ) from exc
    detect_format(resolved)
    fd = open_regular_file_nofollow(resolved)
    os.close(fd)
    return resolved


def create_mcp_server(
    deps: Any | None = None,
    *,
    allowed_data_root: Path | str | None = None,
) -> MCPServer:
    """Create the MCPServer instance with confined data access and unified JSON envelope."""
    server = MCPServer(
        name="nl-to-python-agent",
        instructions=(
            "Dataset-agnostic Python analytics agent. Tool calls run non-blocking "
            "as caller_type='llm' against Parquet/CSV/TSV/JSON/JSONL files inside the configured data root."
        ),
    )

    runtime: dict[str, Any] = {"deps": deps, "graph": None}
    data_root = _resolve_allowed_root(allowed_data_root)

    def _get_deps() -> Any:
        with _INIT_LOCK:
            if runtime["deps"] is None:
                runtime["deps"] = _default_deps()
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
        if not (1 <= top_k <= _MAX_TOP_K):
            raise ValueError(f"top_k must be between 1 and {_MAX_TOP_K}")
        if not (0 <= sample_rows <= _MAX_SAMPLE_ROWS):
            raise ValueError(f"sample_rows must be between 0 and {_MAX_SAMPLE_ROWS}")
        safe_path = _validate_dataset_path(dataset_path, data_root)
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
        dataset_path: str,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        """Run AST-guarded Python/Pandas code directly against a confined dataset (zero LLM)."""
        safe_path = _validate_dataset_path(dataset_path, data_root)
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
            settings = get_settings()
            backend = LocalProcBackend()
            caps = backend.probe()
            if not caps.untrusted_code_safe and not settings.trust_generated_code:
                return make_envelope(
                    "failed",
                    error="Execution denied by sandbox policy (set TRUST_GENERATED_CODE=true to opt in on local_proc).",
                    error_type="POLICY_DENIED",
                    code=code,
                )

        limits = ExecutionLimits(timeout_seconds=max(1.0, min(120.0, float(timeout_seconds))))
        with tempfile.TemporaryDirectory(prefix="nl2py_mcp_run_") as tmp_dir:
            raw = backend.execute(
                code,
                safe_path,
                Path(tmp_dir) / "job",
                limits,
                require_parquet_output=False,
            )
            err_type_enum, err_msg = classify(raw, limits)
            result_payload: Any = raw.scalar_result
            tables_out: list[dict[str, Any]] = []
            if raw.out_path and Path(raw.out_path).exists() and raw.parquet_footer_valid:
                import pandas as pd

                out_df = pd.read_parquet(raw.out_path)
                tables_out.append(table_summary_from_df(out_df, name="result_df"))
                result_payload = out_df if result_payload is None else {"value": result_payload, "result_df": out_df}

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
            # Temp workspace is cleaned up before returning; omit dangling paths.
            artifacts=[],
            tables=tables_out,
            meta={"backend": backend.name},
        )

    @server.tool()
    def query_python_agent(
        query: str,
        dataset_path: str,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Run an analytics request as caller_type='llm' and return the unified JSON envelope."""
        from src.graph import ask

        safe_path = _validate_dataset_path(dataset_path, data_root)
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


def main() -> None:
    """Start the stdio MCP server."""
    get_mcp().run(transport="stdio")


if __name__ == "__main__":
    main()
