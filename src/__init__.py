"""LangGraph workflow, state schema, nodes, CLI, and MCP server for nl-to-python-agent."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AgentState",
    "PipelineDeps",
    "ask",
    "build_graph",
    "make_initial_state",
    "make_nodes",
    "resume",
]

_LAZY_MAP = {
    "AgentState": ("src.state", "AgentState"),
    "PipelineDeps": ("src.nodes", "PipelineDeps"),
    "ask": ("src.graph", "ask"),
    "build_graph": ("src.graph", "build_graph"),
    "make_initial_state": ("src.state", "make_initial_state"),
    "make_nodes": ("src.nodes", "make_nodes"),
    "resume": ("src.graph", "resume"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    module = importlib.import_module(mod_name)
    return getattr(module, attr_name)
