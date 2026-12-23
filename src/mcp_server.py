"""Thin stdio MCP server exposing inspect_dataset and query_pandas_agent (locked to caller_type='llm')."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from backends.local_proc import LocalProcBackend
from core.config import LLMClient, get_settings
from core.engine import SandboxEngine
from core.profiler import profile_parquet
from src.graph import ask, build_graph
from src.nodes import PipelineDeps


def _default_deps() -> PipelineDeps:
    settings = get_settings()
    workspace = Path(tempfile.gettempdir()) / "nl_to_pandas_agent_mcp_ws"
    engine = SandboxEngine(
        LocalProcBackend(),
        workspace,
        trust_generated_code=settings.trust_generated_code,
    )
    client = LLMClient(settings)
    return PipelineDeps(engine=engine, llm_client=client)


def create_mcp_server(deps: PipelineDeps | None = None) -> MCPServer:
    """Create the MCPServer instance with LLM-safe tools (no approval override params)."""
    server = MCPServer(
        name="nl-to-pandas-agent",
        instructions=(
            "Dataset-agnostic Python/Pandas analytics agent. "
            "All calls to query_pandas_agent are strictly locked to caller_type='llm' "
            "and never accept approval overrides."
        ),
    )

    runtime_deps: dict[str, PipelineDeps | None] = {"deps": deps}

    def _get_deps() -> PipelineDeps:
        if runtime_deps["deps"] is None:
            runtime_deps["deps"] = _default_deps()
        return runtime_deps["deps"]

    @server.tool()
    def inspect_dataset(
        dataset_path: str,
        top_k: int = 5,
        sample_rows: int = 3,
    ) -> dict[str, Any]:
        """Profile a Parquet dataset on the host (dtypes, nulls, sentinels, shapes, samples)."""
        profile = profile_parquet(
            dataset_path,
            top_k=top_k,
            sample_rows=sample_rows,
        )
        return profile.model_dump()

    @server.tool()
    def query_pandas_agent(
        query: str,
        dataset_path: str,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Run an analytics request locked to caller_type='llm' (non-blocking, no approval override)."""
        active_deps = _get_deps()
        graph = build_graph(active_deps)
        result = ask(
            graph,
            query=query,
            dataset_path=dataset_path,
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
