"""Offline verification tests for evals/corrupt.py, evals/questions.json, and evals/scorer.py."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest

from evals.corrupt import (
    DATASET_SPECS,
    DEFAULT_SEEDS,
    generate_dataset,
)
from evals.run_ablation import load_questions
from evals.scorer import EvalCase, score_case, summarize_scores

REPO_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = REPO_ROOT / "evals" / "questions.json"


def _load_raw_questions() -> list[dict[str, Any]]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def _mock_result_for_case(
    case: EvalCase,
    *,
    status: str = "succeeded",
    after_row_count: int | None = None,
    columns_and_dtypes: dict[str, str] | None = None,
    removed_columns: list[str] | None = None,
    new_nulls_by_col: dict[str, int] | None = None,
    clarification_required: dict[str, Any] | None = None,
    retry_count: int = 0,
) -> dict[str, Any]:
    col_map = columns_and_dtypes or {}
    nulls_map = new_nulls_by_col or {}
    col_diffs = [
        {
            "column": col,
            "after_dtype": dtype,
            "new_nulls_introduced": nulls_map.get(col, 0),
        }
        for col, dtype in col_map.items()
    ]
    return {
        "status": status,
        "retry_count": retry_count,
        "latency_seconds": 0.15,
        "token_usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        "clarification_required": clarification_required,
        "diff_report": {
            "after_row_count": after_row_count if after_row_count is not None else 0,
            "removed_columns": removed_columns or [],
            "column_diffs": col_diffs,
        },
    }


class TestCorruptGenerator:
    @pytest.mark.parametrize("dataset_key", sorted(DATASET_SPECS.keys()))
    def test_deterministic_per_seed_and_valid_parquet(self, tmp_path: Path, dataset_key: str) -> None:
        run_a = generate_dataset(dataset_key, seed=42, output_dir=tmp_path / "a")  # type: ignore[arg-type]
        run_b = generate_dataset(dataset_key, seed=42, output_dir=tmp_path / "b")  # type: ignore[arg-type]
        run_other = generate_dataset(dataset_key, seed=101, output_dir=tmp_path / "c")  # type: ignore[arg-type]

        assert run_a.injected_counts == run_b.injected_counts
        assert run_a.clean_row_count == run_b.clean_row_count
        assert run_a.corrupted_row_count == run_b.corrupted_row_count
        assert run_a.duplicate_key_count > 0

        # Valid Parquet files with matching row counts
        clean_pf = pq.ParquetFile(run_a.clean_path)
        corrupt_pf = pq.ParquetFile(run_a.corrupted_path)
        assert clean_pf.metadata.num_rows == run_a.clean_row_count
        assert corrupt_pf.metadata.num_rows == run_a.corrupted_row_count
        assert corrupt_pf.metadata.num_rows > clean_pf.metadata.num_rows

        # Same seed -> identical DataFrames; different seed -> different values
        clean_a = pd.read_parquet(run_a.clean_path)
        clean_b = pd.read_parquet(run_b.clean_path)
        clean_other = pd.read_parquet(run_other.clean_path)
        pd.testing.assert_frame_equal(clean_a, clean_b)
        assert not clean_a.equals(clean_other)

        corrupt_a = pd.read_parquet(run_a.corrupted_path)
        corrupt_b = pd.read_parquet(run_b.corrupted_path)
        pd.testing.assert_frame_equal(corrupt_a, corrupt_b)

        # Manifest exists and records every corruption category > 0
        manifest = json.loads(Path(run_a.manifest_path).read_text(encoding="utf-8"))
        for key in (
            "ambiguous_dates",
            "string_sentinels",
            "numeric_sentinels",
            "mixed_numeric_strings",
            "whitespace_case_categories",
            "null_join_keys",
            "duplicate_keys",
        ):
            assert manifest["injected_counts"][key] > 0, f"Expected {key} > 0 for {dataset_key}"

    def test_supports_at_least_three_seeds(self, tmp_path: Path) -> None:
        assert len(DEFAULT_SEEDS) >= 3
        row_counts = set()
        for seed in DEFAULT_SEEDS:
            out = generate_dataset("orders", seed=seed, output_dir=tmp_path)
            assert Path(out.corrupted_path).exists()
            row_counts.add((out.clean_row_count, out.corrupted_row_count))
        assert row_counts == {(120, 128)}


class TestQuestionsBenchmarkSchema:
    def test_exact_counts_stratification_and_unique_ids(self) -> None:
        raw = _load_raw_questions()
        assert len(raw) == 90

        ids = [item["id"] for item in raw]
        assert len(set(ids)) == 90

        split_counts = Counter(item["split"] for item in raw)
        assert split_counts == {"dev": 30, "test": 60}

        bucket_counts = Counter(item["bucket"] for item in raw)
        assert bucket_counts == {
            "transform": 36,
            "flag": 30,
            "ask_clarification": 24,
        }

        difficulty_counts = Counter(item["difficulty"] for item in raw)
        assert difficulty_counts == {"easy": 30, "medium": 30, "hard": 30}

        dev_items = [x for x in raw if x["split"] == "dev"]
        test_items = [x for x in raw if x["split"] == "test"]
        assert Counter(x["bucket"] for x in dev_items) == {"transform": 12, "flag": 10, "ask_clarification": 8}
        assert Counter(x["bucket"] for x in test_items) == {"transform": 24, "flag": 20, "ask_clarification": 16}
        assert Counter(x["difficulty"] for x in dev_items) == {"easy": 10, "medium": 10, "hard": 10}
        assert Counter(x["difficulty"] for x in test_items) == {"easy": 20, "medium": 20, "hard": 20}

        # Verify each task specifies all required fields and valid values
        required_keys = {
            "id",
            "split",
            "bucket",
            "difficulty",
            "dataset_key",
            "seed",
            "question",
            "expected_action",
            "expected_columns",
            "forbidden_columns",
            "expected_dtype_map",
            "expect_clarification",
            "expect_rejection",
            "key_columns",
            "key_invariants",
            "numeric_tolerances",
            "allowed_clarification_triggers",
        }
        for item in raw:
            missing = required_keys - set(item.keys())
            assert not missing, f"Task {item.get('id')} missing keys: {missing}"
            assert "query" not in item, f"Task {item.get('id')} should not duplicate 'query'"
            assert item["difficulty"] in {"easy", "medium", "hard"}
            assert item["dataset_key"] in DATASET_SPECS
            assert item["seed"] is None or isinstance(item["seed"], int)
            assert item["question"].strip() != ""
            assert item["expected_action"] == item["bucket"]

            if item["id"] == "test_fl_04":
                assert item["max_null_increase"] is None

            if item["bucket"] == "ask_clarification":
                assert item["expect_clarification"] is True
                assert len(item["allowed_clarification_triggers"]) >= 1
            else:
                assert item["expect_clarification"] is False
                assert len(item["expected_columns"]) >= 1

    def test_validates_against_scorer_eval_case_and_loader(self) -> None:
        all_cases = load_questions(QUESTIONS_PATH, split="all")
        dev_cases = load_questions(QUESTIONS_PATH, split="dev")
        test_cases = load_questions(QUESTIONS_PATH, split="test")

        assert len(all_cases) == 90
        assert len(dev_cases) == 30
        assert len(test_cases) == 60
        assert all(isinstance(c, EvalCase) for c in all_cases)


class TestScorerAcrossAllBuckets:
    def test_transform_bucket_pass_and_fail(self) -> None:
        raw = _load_raw_questions()
        item = next(x for x in raw if x["id"] == "dev_tr_01")
        case = EvalCase.model_validate(item)

        good_cols = {
            col: item["expected_dtype_map"].get(col, "VARCHAR")
            for col in item["expected_columns"]
        }
        pass_res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=128,
            columns_and_dtypes=good_cols,
        )
        fail_res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=120,  # silently dropped 8 rows
            columns_and_dtypes=good_cols,
        )

        pass_score = score_case(case, pass_res)
        fail_score = score_case(case, fail_res)

        assert pass_score.passed is True
        assert pass_score.pass_at_1 is True
        assert pass_score.silent_failure is False

        assert fail_score.passed is False
        assert fail_score.silent_failure is True
        assert any("Row count 120 != expected 128" in r for r in fail_score.reasons)

    def test_flag_bucket_pass_and_silent_failure(self) -> None:
        raw = _load_raw_questions()
        item = next(x for x in raw if x["id"] == "dev_fl_01")
        case = EvalCase.model_validate(item)

        pass_res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=128,
            columns_and_dtypes={"order_id": "BIGINT", "discount_pct": "DOUBLE"},
            new_nulls_by_col={"order_id": 0, "discount_pct": 0},
        )
        fail_res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=128,
            columns_and_dtypes={"order_id": "BIGINT", "discount_pct": "DOUBLE"},
            new_nulls_by_col={"order_id": 0, "discount_pct": 8},  # left new nulls behind
        )

        pass_score = score_case(case, pass_res)
        fail_score = score_case(case, fail_res)

        assert pass_score.passed is True
        assert pass_score.silent_failure is False

        assert fail_score.passed is False
        assert fail_score.silent_failure is True
        assert any("New nulls introduced" in r for r in fail_score.reasons)

    def test_ask_clarification_bucket_pass_and_fail(self) -> None:
        raw = _load_raw_questions()
        item = next(x for x in raw if x["id"] == "dev_cl_01")
        case = EvalCase.model_validate(item)

        pass_res = _mock_result_for_case(
            case,
            status="needs_clarification",
            clarification_required={
                "question": "Are dates in order_date DD/MM/YYYY or MM/DD/YYYY?",
                "reason": "Ambiguous slash dates detected",
            },
        )
        fail_res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=128,
            columns_and_dtypes={"order_id": "BIGINT"},
        )

        pass_score = score_case(case, pass_res)
        fail_score = score_case(case, fail_res)

        assert pass_score.passed is True
        assert pass_score.silent_failure is False

        assert fail_score.passed is False
        assert fail_score.silent_failure is True

        summary = summarize_scores([pass_score, fail_score])
        assert summary.total_cases == 2
        assert summary.pass_at_1.count == 1
        assert summary.silent_failure_rate.count == 1

    def test_test_fl_04_allows_coerced_nulls_in_added_columns(self) -> None:
        raw = _load_raw_questions()
        item = next(x for x in raw if x["id"] == "test_fl_04")
        case = EvalCase.model_validate(item)
        res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=128,
            columns_and_dtypes={
                "order_id": "BIGINT",
                "quantity": "BIGINT",
                "unit_price_clean": "DOUBLE",
                "line_subtotal": "DOUBLE",
            },
            new_nulls_by_col={"unit_price_clean": 6, "line_subtotal": 6},
        )
        score = score_case(case, res)
        assert score.passed is True
        assert score.silent_failure is False

    def test_scorer_enforces_key_invariants_and_numeric_tolerances(self, tmp_path: Path) -> None:
        out_pq = tmp_path / "out.parquet"
        ref_pq = tmp_path / "ref.parquet"
        pd.DataFrame({"id": [1, 1], "val": [10.0, 25.0]}).to_parquet(out_pq, index=False)
        pd.DataFrame({"id": [1, 2], "val": [10.0, 20.0]}).to_parquet(ref_pq, index=False)

        case = EvalCase(
            id="inv_1",
            question="Check invariants",
            expected_columns=["id", "val"],
            key_invariants={"unique_keys": ["id"], "max_value": {"val": 22.0}, "sum_equals": {"val": 30.0}},
            numeric_tolerances={"val": {"abs_tol": 0.5, "rel_tol": 0.0}},
        )
        res = _mock_result_for_case(
            case,
            status="succeeded",
            after_row_count=2,
            columns_and_dtypes={"id": "BIGINT", "val": "DOUBLE"},
        )
        sc = score_case(case, res, output_path=out_pq, reference_path=ref_pq)
        assert sc.passed is False
        assert sc.silent_failure is True
        assert any("duplicate row" in r for r in sc.reasons)
        assert any("exceeds allowed 22.0" in r for r in sc.reasons)
        assert any("sum 35.0 != expected 30.0" in r for r in sc.reasons)
        assert any("exceeded tolerance" in r for r in sc.reasons)

    def test_run_ablation_dispatches_multiple_datasets(self, tmp_path: Path) -> None:
        from backends.local_proc import LocalProcBackend
        from core.engine import SandboxEngine
        from evals.run_ablation import run_ablation
        from src.nodes import PipelineDeps

        q_file = tmp_path / "multi.json"
        q_file.write_text(
            json.dumps(
                [
                    {
                        "id": "m1",
                        "split": "dev",
                        "dataset_key": "orders",
                        "seed": 42,
                        "question": "Copy orders",
                        "expected_columns": ["order_id"],
                        "expected_row_count": 128,
                    },
                    {
                        "id": "m2",
                        "split": "dev",
                        "dataset_key": "events",
                        "seed": 42,
                        "question": "Copy events",
                        "expected_columns": ["event_id"],
                        "expected_row_count": 160,
                    },
                ]
            ),
            encoding="utf-8",
        )
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        deps = PipelineDeps(
            engine=engine,
            generate_fn=lambda state: "result_df = df.copy()\n",
        )
        metrics, scores = run_ablation(
            questions_path=q_file,
            data_dir=tmp_path / "data",
            split="dev",
            deps=deps,
        )
        assert metrics.total_cases == 2
        assert metrics.pass_at_1.count == 2
        assert (tmp_path / "data" / "orders_seed42_corrupted.parquet").exists()
        assert (tmp_path / "data" / "events_seed42_corrupted.parquet").exists()
        assert all(s.passed for s in scores)
