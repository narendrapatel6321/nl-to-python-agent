"""5-node LangGraph StateGraph wiring plus ask() and resume() helpers."""

from __future__ import annotations

import uuid
from collections import OrderedDict
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from core.contracts import MAX_RETRIES_SEMANTIC, CallerType, ErrorTaxonomy
from src.nodes import PipelineDeps, make_nodes
from src.state import AgentState, make_initial_state


class BoundedMemorySaver(MemorySaver):
    """MemorySaver with LRU thread eviction to prevent unbounded RAM growth."""

    def __init__(self, *, max_threads: int = 100) -> None:
        super().__init__()
        self._max_threads = max(1, max_threads)
        self._order: OrderedDict[str, None] = OrderedDict()

    def _touch(self, thread_id: str | None) -> None:
        if not thread_id:
            return
        if thread_id in self._order:
            self._order.move_to_end(thread_id)
        else:
            self._order[thread_id] = None
        while len(self._order) > self._max_threads:
            evicted, _ = self._order.popitem(last=False)
            self.storage.pop(evicted, None)
            # Delete in place to preserve MemorySaver's defaultdict factories.
            for k in [key for key in self.writes if key[0] == evicted]:
                self.writes.pop(k, None)
            for k in [key for key in self.blobs if key[0] == evicted]:
                self.blobs.pop(k, None)

    def put(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        thread_id = (config.get("configurable") or {}).get("thread_id")
        result = super().put(config, checkpoint, metadata, new_versions)
        self._touch(str(thread_id) if thread_id is not None else None)
        return result


def _route_after_confirm(state: AgentState) -> str:
    if state.get("status") == "needs_clarification":
        return END
    return "generate"


def _route_after_guard(state: AgentState) -> str:
    if state.get("guard_allowed"):
        return "execute"
    if state.get("status") == "running":
        return "generate"
    return END


def _route_after_execute(state: AgentState) -> str:
    if state.get("status") == "running":
        last_msg = str(state.get("last_error_message") or "")
        if (
            state.get("last_error_type") == ErrorTaxonomy.INFRA_SANDBOX_ERROR.value
            and "DIFF_ENGINE_FAILED:" not in last_msg
        ):
            return "execute"
        return "generate"
    return END


def build_graph(deps: PipelineDeps, *, checkpointer: Any | None = None) -> Any:
    """Compile the 5-node LangGraph workflow with checkpointing enabled."""
    nodes = make_nodes(deps)
    workflow = StateGraph(AgentState)

    workflow.add_node("interpret", nodes["interpret"])
    workflow.add_node("confirm", nodes["confirm"])
    workflow.add_node("generate", nodes["generate"])
    workflow.add_node("guard", nodes["guard"])
    workflow.add_node("execute", nodes["execute"])

    workflow.add_edge(START, "interpret")
    workflow.add_edge("interpret", "confirm")
    workflow.add_conditional_edges(
        "confirm",
        _route_after_confirm,
        {"generate": "generate", END: END},
    )
    workflow.add_edge("generate", "guard")
    workflow.add_conditional_edges(
        "guard",
        _route_after_guard,
        {"execute": "execute", "generate": "generate", END: END},
    )
    workflow.add_conditional_edges(
        "execute",
        _route_after_execute,
        {"generate": "generate", "execute": "execute", END: END},
    )

    if checkpointer is False:
        return workflow.compile()
    saver = checkpointer if checkpointer is not None else BoundedMemorySaver()
    return workflow.compile(checkpointer=saver)


def ask(
    graph: Any,
    *,
    query: str,
    dataset_path: str,
    caller_type: CallerType = "human",
    thread_id: str | None = None,
    pre_approved: bool = False,
    max_retries: int = MAX_RETRIES_SEMANTIC,
    key_columns: list[str] | None = None,
    dtype_expectations: dict[str, str] | None = None,
    compute_diff: bool = True,
    require_parquet_output: bool = True,
    skip_interpret: bool = False,
) -> dict[str, Any]:
    """Start a pipeline run and return the resulting state dict (or interrupt payload)."""
    active_thread_id = thread_id or uuid.uuid4().hex
    initial_state = make_initial_state(
        thread_id=active_thread_id,
        query=query,
        dataset_path=dataset_path,
        caller_type=caller_type,
        pre_approved=pre_approved,
        max_retries=max_retries,
        key_columns=key_columns,
        dtype_expectations=dtype_expectations,
        compute_diff=compute_diff,
        require_parquet_output=require_parquet_output,
        skip_interpret=skip_interpret,
    )
    config = {"configurable": {"thread_id": active_thread_id}}
    result = dict(graph.invoke(initial_state, config=config))
    result["thread_id"] = active_thread_id
    return result


def resume(
    graph: Any,
    *,
    thread_id: str,
    response: Any,
) -> dict[str, Any]:
    """Resume a paused human-in-the-loop graph run from a LangGraph interrupt()."""
    config = {"configurable": {"thread_id": thread_id}}
    result = dict(graph.invoke(Command(resume=response), config=config))
    result["thread_id"] = thread_id
    return result
