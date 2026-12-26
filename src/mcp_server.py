"""Stdio MCP server exposing inspect_dataset and query_python_agent."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from backends.local_proc import LocalProcBackend
from core.config import LLMClient, get_settings
from core.engine import SandboxEngine
from core.fs_utils import open_regular_file_nofollow
from core.profiler import profile_parquet
from src.graph import ask, build_graph
from src.nodes import PipelineDeps

_MAX_TOP_K = 50
_MAX_SAMPLE_ROWS = 20


def _default_deps() -> PipelineDeps:
    settings = get_settings()
    workspace = (
        Path(settings.mcp_workspace_dir).resolve()
        if settings.mcp_workspace_dir
        else Path(tempfile.mkdtemp(prefix="nl_to_python_agent_mcp_"))
    )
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
    fd = open_regular_file_nofollow(resolved)
    os.close(fd)
    return resolved


def create_mcp_server(
    deps: PipelineDeps | None = None,
    *,
    allowed_data_root: Path | str | None = None,
) -> MCPServer:
    """Create the MCPServer instance with confined data access and non-blocking LLM execution."""
    server = MCPServer(
        name="nl-to-python-agent",
        instructions=(
            "Dataset-agnostic Python analytics agent. Tool calls run non-blocking "
            "as caller_type='llm' against Parquet files inside the configured data root."
        ),
    )

    runtime: dict[str, Any] = {"deps": deps, "graph": None}
    data_root = _resolve_allowed_root(allowed_data_root)

    def _get_graph() -> Any:
        if runtime["deps"] is None:
            runtime["deps"] = _default_deps()
        if runtime["graph"] is None:
            runtime["graph"] = build_graph(runtime["deps"])
        return runtime["graph"]

    @server.tool()
    def inspect_dataset(
        dataset_path: str,
        top_k: int = 5,
        sample_rows: int = 3,
    ) -> dict[str, Any]:
        """Profile a Parquet dataset on the host (dtypes, nulls, sentinels, shapes, samples)."""
        if not (1 <= top_k <= _MAX_TOP_K):
            raise ValueError(f"top_k must be between 1 and {_MAX_TOP_K}")
        if not (0 <= sample_rows <= _MAX_SAMPLE_ROWS):
            raise ValueError(f"sample_rows must be between 0 and {_MAX_SAMPLE_ROWS}")
        safe_path = _validate_dataset_path(dataset_path, data_root)
        profile = profile_parquet(safe_path, top_k=top_k, sample_rows=sample_rows)
        return profile.model_dump()

    @server.tool()
    def query_python_agent(
        query: str,
        dataset_path: str,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Run an analytics request as caller_type='llm' and return status, diff, or clarification."""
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
        return {
            "thread_id": result.get("thread_id"),
            "caller_type": "llm",
            "status": result.get("status"),
            "clarification_required": result.get("clarification_required"),
            "proposal_id": result.get("proposal_id"),
            "staged_path": result.get("staged_path"),
            "staged_sha256": result.get("staged_sha256"),
            "diff_report": result.get("diff_report"),
            "retry_count": result.get("retry_count", 0),
            "last_error_type": result.get("last_error_type"),
            "last_error_message": result.get("last_error_message"),
            "circuit_breaker_tripped": bool(result.get("circuit_breaker_tripped", False)),
            "execution_trace": result.get("execution_trace", []),
        }

    return server


mcp = create_mcp_server()


def main() -> None:
    """Start the stdio MCP server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
