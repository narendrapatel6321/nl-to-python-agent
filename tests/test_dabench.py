"""Offline tests for InfiAgent-DABench parsing, scoring, resume hygiene, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from backends.local_proc import LocalProcBackend
from core.config import LLMClientError
from core.engine import SandboxEngine
from evals.dabench import (
    parse_tagged_answers,
    run_dabench,
    score_dabench_case,
    summarize_dabench_records,
)
from src.nodes import PipelineDeps


def test_parse_tagged_answers_and_tolerance_scoring() -> None:
    parsed = parse_tagged_answers("Computed result: @mean_val[42.501], @label[yes], @outliers[[1, 2, 3]], @p-value[0.05]")
    assert parsed == {"mean_val": "42.501", "label": "yes", "outliers": "[1, 2, 3]", "p-value": "0.05"}

    passed, cat, _ = score_dabench_case(
        {"mean_val": "42.5", "label": "YES", "pct": "25%", "arr": "[1, 2]"},
        {
            "status": "succeeded",
            "scalar_result": {"mean_val": 42.504, "pct": 0.25, "arr": [1.0, 2.0]},
            "stdout": "@label[yes]",
        },
    )
    assert passed is True
    assert cat == ""

    # 25% must NOT match 25, and missing expected labels must fail
    bad_pct, pct_cat, _ = score_dabench_case({"pct": "25%"}, {"status": "succeeded", "scalar_result": {"pct": 25}, "stdout": ""})
    assert bad_pct is False and pct_cat == "wrong_answer"
    missing_lbl, lbl_cat, _ = score_dabench_case({}, {"status": "succeeded", "scalar_result": None, "stdout": ""})
    assert missing_lbl is False and lbl_cat == "label_missing"

    failed, fcat, _ = score_dabench_case(
        {"mean_val": "42.5"},
        {"status": "succeeded", "scalar_result": {"mean_val": 100.0}, "stdout": ""},
    )
    assert failed is False
    assert fcat == "wrong_answer"


def test_summarize_uses_latest_verdict_per_question_id() -> None:
    records = [
        {"question_id": "1", "passed": False, "failure_category": "runtime_exception", "retry_count": 1},
        {"question_id": "1", "passed": True, "failure_category": "", "retry_count": 1},
        {"question_id": "2", "passed": False, "failure_category": "wrong_answer", "retry_count": 0},
    ]
    summary = summarize_dabench_records(records)
    assert summary["total_questions"] == 2
    assert summary["correct"] == 1
    assert summary["exec_accuracy"] == 0.5
    assert summary["repair_recovered"] == 1
    assert summary["repair_recovery_rate"] == 1.0
    assert summary["failure_categories"] == {"wrong_answer": 1}


def test_run_dabench_resume_skips_completed_and_omits_api_error_export(tmp_path: Path) -> None:
    tables = tmp_path / "tables"
    tables.mkdir()
    pd.DataFrame({"x": [10, 20, 30]}).to_csv(tables / "sample.csv", index=False)

    q_path = tmp_path / "da-dev-questions.jsonl"
    l_path = tmp_path / "da-dev-labels.jsonl"
    out_jsonl = tmp_path / "results.jsonl"

    q_path.write_text(
        "\n".join(
            [
                json.dumps({"id": 0, "file_name": "sample.csv", "question": "mean of x", "level": "easy"}),
                json.dumps({"id": 1, "file_name": "sample.csv", "question": "sum of x", "level": "easy"}),
            ]
        ),
        encoding="utf-8",
    )
    l_path.write_text(
        "\n".join(
            [
                json.dumps({"id": 0, "common_answers": [["mean_x", "20.0"]]}),
                json.dumps({"id": 1, "common_answers": [["sum_x", "60.0"]]}),
            ]
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    def gen_first(state: dict) -> str:
        calls.append(state["query"])
        if "sum of x" in state["query"]:
            raise LLMClientError("simulated 429")
        return "result = {'mean_x': float(df['x'].mean())}\n"

    engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
    summary1 = run_dabench(
        questions_path=q_path,
        labels_path=l_path,
        tables_dir=tables,
        output_jsonl=out_jsonl,
        delay_seconds=0.0,
        deps=PipelineDeps(engine=engine, generate_fn=gen_first),
    )
    assert summary1["total_questions"] == 1
    assert summary1["correct"] == 1
    assert summary1["api_error_count"] == 1
    # Only the non-api_error record (id=0) was written to JSONL
    exported_lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["question_id"] for r in exported_lines] == ["0"]

    # Resume with working generator: id=0 must be skipped, id=1 executed and appended cleanly
    def gen_second(state: dict) -> str:
        calls.append(state["query"])
        return "result = {'sum_x': float(df['x'].sum())}\n"

    summary2 = run_dabench(
        questions_path=q_path,
        labels_path=l_path,
        tables_dir=tables,
        output_jsonl=out_jsonl,
        delay_seconds=0.0,
        deps=PipelineDeps(engine=engine, generate_fn=gen_second),
    )
    assert summary2["total_questions"] == 2
    assert summary2["correct"] == 2
    assert summary2["api_error_count"] == 0
    exported_lines2 = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["question_id"] for r in exported_lines2] == ["0", "1"]


def test_run_dabench_stops_cleanly_on_daily_rate_limit(tmp_path: Path) -> None:
    from core.config import DailyRateLimitExceeded

    tables = tmp_path / "tables"
    tables.mkdir()
    pd.DataFrame({"x": [1, 2]}).to_csv(tables / "s.csv", index=False)
    q_path = tmp_path / "q.jsonl"
    l_path = tmp_path / "l.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    q_path.write_text(
        "\n".join(
            json.dumps({"id": i, "file_name": "s.csv", "question": f"q{i}", "level": "easy"})
            for i in range(4)
        ),
        encoding="utf-8",
    )
    l_path.write_text(
        "\n".join(json.dumps({"id": i, "common_answers": [["a", "2"]]}) for i in range(4)),
        encoding="utf-8",
    )
    calls = 0

    def gen(state: dict) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise DailyRateLimitExceeded("all keys exhausted")
        return "result = {'a': 2}\n"

    engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
    summary = run_dabench(
        questions_path=q_path,
        labels_path=l_path,
        tables_dir=tables,
        output_jsonl=out_jsonl,
        delay_seconds=0.0,
        seed=None,
        deps=PipelineDeps(engine=engine, generate_fn=gen),
    )
    assert calls == 2  # stopped immediately without looping through q2, q3
    assert summary["total_questions"] == 1
    assert summary["correct"] == 1
    assert "stopped_early_reason" in summary
