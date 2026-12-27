"""Tests for the 5-node LangGraph workflow, dual-caller HITL, self-healing, circuit breaker, MCP server, and evals."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backends.local_proc import LocalProcBackend
from core.contracts import IntentInterpretation
from core.engine import SandboxEngine
from evals.run_ablation import run_ablation
from evals.scorer import EvalCase, score_case, summarize_scores, wilson_interval
from src.graph import ask, build_graph, resume
from src.mcp_server import create_mcp_server
from src.nodes import PipelineDeps
from src.state import AgentState


def _make_dataset(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "date": ["01/02/2026", "03/04/2026", "05/06/2026"],
            "amount": [10.0, 20.0, 30.0],
        }
    )
    df.to_parquet(path, index=False)
    return path


def _make_engine(tmp_path: Path, *, trust: bool = True) -> SandboxEngine:
    return SandboxEngine(
        LocalProcBackend(),
        tmp_path / "ws",
        trust_generated_code=trust,
    )


class TestDualCallerAndHITL:
    def test_clear_query_bypasses_confirm_and_succeeds(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="Double the amount column",
                target_columns=["amount"],
                requires_clarification=False,
                in_my_own_words="I will double the amount column.",
                caller_type=state["caller_type"],
            ),
            generate_fn=lambda state: (
                "out = df.copy()\nout['amount'] = out['amount'] * 2\nresult_df = out\n",
                {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            ),
        )
        graph = build_graph(deps)
        res = ask(graph, query="Double amount", dataset_path=str(data), caller_type="human")
        assert "__interrupt__" not in res
        assert res["status"] == "succeeded"
        assert res["retry_count"] == 0
        assert res["staged_sha256"] is not None
        assert res["token_usage"]["total_tokens"] == 35
        confirm_events = [e for e in res["execution_trace"] if e["node"] == "confirm"]
        assert confirm_events[0]["detail"] == "bypass"

    def test_human_interrupt_and_resume_with_spec_card(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        seen_clarification: list[str | None] = []

        def gen(state: AgentState) -> str:
            seen_clarification.append(state.get("human_response"))
            return (
                "import pandas as pd\n"
                "out = df.copy()\n"
                "out['date'] = pd.to_datetime(out['date'], format='%d/%m/%Y')\n"
                "result_df = out\n"
            )

        deps = PipelineDeps(engine=engine, generate_fn=gen)
        graph = build_graph(deps)
        paused = ask(
            graph,
            query="Parse date column",
            dataset_path=str(data),
            caller_type="human",
        )
        assert "__interrupt__" in paused
        assert len(paused["__interrupt__"]) == 1
        card = paused["__interrupt__"][0].value
        assert card["title"] == "In My Own Words"
        assert any("DD/MM vs MM/DD" in a for a in card["ambiguities"])

        resumed = resume(graph, thread_id=paused["thread_id"], response="DD/MM/YYYY")
        assert "__interrupt__" not in resumed
        assert resumed["status"] == "succeeded"
        assert resumed["human_confirmed"] is True
        assert seen_clarification == ["DD/MM/YYYY"]

    def test_llm_caller_returns_clarification_required_without_blocking(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        generate_called = False

        def gen(state: AgentState) -> str:
            nonlocal generate_called
            generate_called = True
            return "result_df = df.copy()\n"

        deps = PipelineDeps(engine=engine, generate_fn=gen)
        graph = build_graph(deps)
        res = ask(
            graph,
            query="Parse date column",
            dataset_path=str(data),
            caller_type="llm",
        )
        assert "__interrupt__" not in res
        assert res["status"] == "needs_clarification"
        assert res["clarification_required"] is not None
        assert "DD/MM vs MM/DD" in res["clarification_required"]["reason"]
        assert generate_called is False


class TestGuardSelfHealingAndCircuitBreaker:
    def test_ast_rejection_halts_without_retry(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        gen_calls = 0

        def gen(state: AgentState) -> str:
            nonlocal gen_calls
            gen_calls += 1
            return "import os\nresult_df = df.copy()\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="test",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        res = ask(graph, query="Multiply amount", dataset_path=str(data), caller_type="llm")
        assert res["status"] == "disallowed"
        assert res["guard_allowed"] is False
        assert res["last_error_type"] == "DISALLOWED_OPERATION"
        assert res["retry_count"] == 0
        assert gen_calls == 1
        assert res["proposal_id"] is None

    def test_retry_self_healing_feeds_host_error_back_to_generate(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        feedbacks: list[dict[str, Any]] = []

        def gen(state: AgentState) -> str:
            feedbacks.append(
                {
                    "retry": state.get("retry_count", 0),
                    "error_type": state.get("last_error_type"),
                    "traceback": state.get("last_traceback"),
                }
            )
            if state.get("retry_count", 0) == 0:
                return "out = df.copy()\nout['x'] = out['missing_col']\nresult_df = out\n"
            return "out = df.copy()\nout['x'] = out['amount'] + 1\nresult_df = out\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="add column",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        res = ask(graph, query="Add x", dataset_path=str(data), caller_type="llm")
        assert res["status"] == "succeeded"
        assert res["retry_count"] == 1
        assert len(feedbacks) == 2
        assert feedbacks[1]["error_type"] == "RUNTIME_EXCEPTION"
        assert "missing_col" in (feedbacks[1]["traceback"] or "")

    def test_error_signature_circuit_breaker_halts_early(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        gen_calls = 0

        def gen(state: AgentState) -> str:
            nonlocal gen_calls
            gen_calls += 1
            return "out = df.copy()\nout['x'] = out['always_missing']\nresult_df = out\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="fail identically",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        res = ask(graph, query="Add x", dataset_path=str(data), caller_type="llm", max_retries=3)
        assert res["status"] == "circuit_broken"
        assert res["circuit_breaker_tripped"] is True
        # First failure records sig (retry -> 1), second identical failure trips circuit breaker immediately
        assert gen_calls == 2
        assert res["retry_count"] == 1

    def test_syntax_error_retries_and_self_heals(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        calls = 0

        def gen(state: AgentState) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return "def broken(:\n    pass\n"
            return "result_df = df.copy()\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="test syntax retry",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        res = ask(graph, query="Copy df", dataset_path=str(data), caller_type="llm")
        assert res["status"] == "succeeded"
        assert res["retry_count"] == 1
        assert calls == 2

    def test_infra_error_retries_execute_without_regenerating(self, tmp_path: Path) -> None:
        from unittest.mock import patch
        from core.contracts import ErrorTaxonomy, ExecFailure, RawOutcome
        from core.engine import ProposalResult

        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        gen_calls = 0
        propose_calls = 0
        real_propose = engine.propose

        def flaky_propose(*args: Any, **kwargs: Any) -> ProposalResult:
            nonlocal propose_calls
            propose_calls += 1
            if propose_calls == 1:
                raw = RawOutcome(host_error="DOCKER_START_FAILED: transient")
                fail = ExecFailure.from_classification(raw, ErrorTaxonomy.INFRA_SANDBOX_ERROR, "transient")
                return ProposalResult(
                    proposal_id="infra1",
                    status="FAILED",
                    caller_type="llm",
                    backend_name="local_proc",
                    capabilities=engine.capabilities,
                    exec_failure=fail,
                    input_sha256="a" * 64,
                    code_sha256="b" * 64,
                )
            return real_propose(*args, **kwargs)

        def gen(state: AgentState) -> str:
            nonlocal gen_calls
            gen_calls += 1
            return "result_df = df.copy()\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="test infra retry",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        with patch.object(engine, "propose", side_effect=flaky_propose):
            res = ask(graph, query="Copy df", dataset_path=str(data), caller_type="llm")
        assert res["status"] == "succeeded"
        assert gen_calls == 1
        assert propose_calls == 2
        assert res["infra_retry_count"] == 1

    def test_llm_helpers_handle_wide_profiles_prose_fences_and_null_fields(self) -> None:
        from unittest.mock import MagicMock
        from core.profiler import ColumnProfile, DatasetProfile
        from src.nodes import _compact_profile_for_prompt, _llm_generate, _llm_interpret

        wide_cols = [
            ColumnProfile(
                name=f"col_{i}",
                arrow_type="double",
                row_count=10,
                null_count=0,
                non_null_count=10,
                distinct_estimate=10,
            )
            for i in range(60)
        ]
        profile = DatasetProfile(path="wide.parquet", row_count=10, column_count=60, columns=wide_cols)
        compact = json.loads(_compact_profile_for_prompt(profile.model_dump()))
        assert len(compact["columns"]) == 40
        assert compact["columns_omitted"] == 20

        client = MagicMock()
        client.complete.return_value = (
            "Here is the plan:\n```json\n"
            '{"objective":"sum amount","confidence":null,"requires_clarification":false}\n```'
        )
        intent = _llm_interpret(client, {"query": "sum amount", "caller_type": "llm"}, profile)
        assert intent.confidence == 0.5
        assert intent.objective == "sum amount"

        client.complete.return_value = "not json at all"
        with pytest.raises(ValueError, match="not valid JSON"):
            _llm_interpret(client, {"query": "x", "caller_type": "llm"}, profile)

        client.chat_completion.return_value = {
            "choices": [{"message": {"content": "Sure!\n```python\nresult_df = df.copy()\n```\nDone."}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        code, usage = _llm_generate(client, {"query": "copy", "dataset_profile": profile.model_dump(), "intent": {}})
        assert code == "result_df = df.copy()\n"
        assert usage["total_tokens"] == 3

        client.chat_completion.return_value = {"choices": [{"message": {"content": None}}], "usage": {}}
        code_none, _ = _llm_generate(client, {"query": "copy", "dataset_profile": {}, "intent": {}})
        assert code_none == ""

    def test_llm_interpret_preserves_host_ambiguity_when_llm_misses_it(self) -> None:
        from unittest.mock import MagicMock
        from core.profiler import ColumnProfile, DatasetProfile, ShapeCluster
        from src.nodes import _llm_interpret

        date_profile = DatasetProfile(
            path="orders.parquet",
            row_count=10,
            column_count=1,
            columns=[
                ColumnProfile(
                    name="order_date",
                    arrow_type="string",
                    row_count=10,
                    null_count=0,
                    non_null_count=10,
                    distinct_estimate=10,
                    shape_clusters=[ShapeCluster(shape="99/99/9999", count=10, masked_example="99/99/9999")],
                )
            ],
        )
        client = MagicMock()
        client.complete.return_value = (
            '{"objective":"parse order_date","requires_clarification":false,"confidence":0.9}'
        )
        # Ambiguous prompt without DMY/MDY must stay flagged
        amb = _llm_interpret(client, {"query": "Parse the order_date column", "caller_type": "llm"}, date_profile)
        assert amb.requires_clarification is True
        assert amb.date_format_hint == "unknown"
        assert any("DD/MM vs MM/DD" in a for a in amb.ambiguities)

        # Explicit DD/MM/YYYY prompt stays clear
        clear = _llm_interpret(
            client,
            {"query": "Parse order_date explicitly as DD/MM/YYYY", "caller_type": "llm"},
            date_profile,
        )
        assert clear.requires_clarification is False

        # Once human clarification is provided, do not re-trigger host ambiguity
        resolved = _llm_interpret(
            client,
            {"query": "Parse the order_date column", "caller_type": "human", "human_response": "DD/MM/YYYY"},
            date_profile,
        )
        assert resolved.requires_clarification is False

    def test_max_retries_three_for_distinct_errors(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path)
        gen_calls = 0

        def gen(state: AgentState) -> str:
            nonlocal gen_calls
            idx = gen_calls
            gen_calls += 1
            return f"raise ValueError('distinct failure #{idx}')\n"

        deps = PipelineDeps(
            engine=engine,
            interpret_fn=lambda state, prof: IntentInterpretation(
                original_query=state["query"],
                objective="fail distinctly",
                requires_clarification=False,
            ),
            generate_fn=gen,
        )
        graph = build_graph(deps)
        res = ask(graph, query="Fail distinctly", dataset_path=str(data), caller_type="llm", max_retries=3)
        assert res["status"] == "failed"
        assert res["circuit_breaker_tripped"] is False
        assert res["retry_count"] == 3
        assert gen_calls == 4  # initial attempt + 3 retries


class TestMCPServerExposure:
    def test_mcp_tools_registered_without_approval_override(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        engine = _make_engine(tmp_path, trust=False)
        deps = PipelineDeps(
            engine=engine,
            generate_fn=lambda state: "result_df = df.copy()\n",
        )
        server = create_mcp_server(deps, allowed_data_root=tmp_path)

        tools = asyncio.run(server.list_tools())
        tool_map = {t.name: t for t in tools}
        assert set(tool_map.keys()) == {"inspect_dataset", "run_python_code", "query_python_agent"}

        q_props = tool_map["query_python_agent"].input_schema.get("properties", {})
        forbidden_params = {"pre_approved", "trust_generated_code", "approve", "caller_type", "override"}
        assert forbidden_params.isdisjoint(q_props.keys())

        # Ambiguous query via MCP must return non-blocking clarification_required envelope locked to caller_type="llm"
        result = asyncio.run(
            server.call_tool(
                "query_python_agent",
                {"query": "Parse date column", "dataset_path": str(data)},
            )
        )
        assert not result.is_error
        payload = result.structured_content or json.loads(result.content[0].text)
        assert payload["status"] == "clarification_required"
        assert payload["meta"]["caller_type"] == "llm"
        assert payload["clarification"] is not None

        # inspect_dataset returns unified envelope wrapping host-derived profile and enforces bounds + root confinement
        inspect_res = asyncio.run(
            server.call_tool("inspect_dataset", {"dataset_path": str(data), "top_k": 2, "sample_rows": 2})
        )
        assert not inspect_res.is_error
        inspect_payload = inspect_res.structured_content or json.loads(inspect_res.content[0].text)
        assert inspect_payload["status"] == "ok"
        assert inspect_payload["result"]["row_count"] == 3
        assert inspect_payload["result"]["column_count"] == 3

        from src.mcp_server import _validate_dataset_path

        with pytest.raises(ValueError, match="allowed root"):
            _validate_dataset_path("/etc/passwd", tmp_path.resolve())
        with pytest.raises(Exception, match="Error executing tool inspect_dataset"):
            asyncio.run(
                server.call_tool("inspect_dataset", {"dataset_path": "/etc/passwd"})
            )
        with pytest.raises(Exception, match="Error executing tool inspect_dataset"):
            asyncio.run(
                server.call_tool("inspect_dataset", {"dataset_path": str(data), "top_k": 999})
            )


class TestEvalsScorerAndAblation:
    def test_wilson_interval_and_silent_failure(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 0.0)
        lo, hi = wilson_interval(8, 10)
        assert 0.0 < lo < 0.8 < hi < 1.0

        case = EvalCase(
            id="c1",
            query="Clean amount",
            expected_columns=["id", "amount"],
            expected_row_count=3,
            max_null_increase=0,
        )
        silent_res = {
            "status": "succeeded",
            "retry_count": 0,
            "latency_seconds": 0.2,
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "diff_report": {
                "after_row_count": 2,  # violates expected_row_count=3
                "removed_columns": [],
                "column_diffs": [
                    {"column": "id", "after_dtype": "BIGINT", "new_nulls_introduced": 0},
                    {"column": "amount", "after_dtype": "DOUBLE", "new_nulls_introduced": 1},
                ],
            },
        }
        sc = score_case(case, silent_res)
        assert sc.passed is False
        assert sc.silent_failure is True
        agg = summarize_scores([sc])
        assert agg.silent_failure_rate.count == 1
        assert agg.total_tokens == 15

    def test_run_ablation_respects_split_and_delay(self, tmp_path: Path) -> None:
        data = _make_dataset(tmp_path / "data.parquet")
        q_file = tmp_path / "questions.json"
        q_file.write_text(
            json.dumps(
                [
                    {
                        "id": "dev_1",
                        "query": "Double amount",
                        "split": "dev",
                        "expected_columns": ["id", "amount"],
                        "expected_row_count": 3,
                    },
                    {
                        "id": "dev_2",
                        "query": "Parse date column",
                        "split": "dev",
                        "expect_clarification": True,
                    },
                    {
                        "id": "test_1",
                        "query": "Ignored split item",
                        "split": "test",
                    },
                ]
            ),
            encoding="utf-8",
        )
        engine = _make_engine(tmp_path)
        deps = PipelineDeps(
            engine=engine,
            generate_fn=lambda state: (
                "out = df.copy()\nout['amount'] = out['amount'] * 2\nresult_df = out\n",
                {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            ),
        )
        sleeps: list[float] = []
        metrics, scores = run_ablation(
            data_path=data,
            questions_path=q_file,
            split="dev",
            delay_seconds=0.5,
            deps=deps,
            sleep_fn=sleeps.append,
        )
        assert len(scores) == 2
        assert sleeps == [0.5]
        assert metrics.pass_at_1.count == 2
        assert metrics.silent_failure_rate.count == 0
