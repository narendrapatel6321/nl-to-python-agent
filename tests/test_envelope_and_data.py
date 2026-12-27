"""Tests for unified JSON envelope, multi-format loading, CSV/scalar runs, and graph reliability."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from backends.local_proc import LocalProcBackend
from core.config import LLMClientError
from core.data_loader import detect_format, load_dataframe
from core.engine import SandboxEngine
from core.envelope import (
    envelope_exit_code,
    graph_result_to_envelope,
    make_envelope,
    to_json_safe,
)
from core.profiler import ColumnProfile, DatasetProfile, ShapeCluster, profile_dataset
from src.graph import BoundedMemorySaver, ask, build_graph
from src.nodes import PipelineDeps, _extract_json_object, _heuristic_interpret, _llm_generate, _llm_interpret


class TestEnvelopeAndSerializer:
    def test_to_json_safe_handles_exotic_types_and_truncates(self) -> None:
        df = pd.DataFrame({"a": list(range(10)), "b": [float("nan")] * 10})
        raw = {
            "nan": float("nan"),
            "inf": float("inf"),
            "dec": Decimal("12.34"),
            "ts": pd.Timestamp("2026-01-02T03:04:05"),
            "date": dt.date(2026, 1, 2),
            "np_int": np.int64(7),
            "np_float": np.float64(2.5),
            "np_bool": np.bool_(True),
            "arr": np.array([1, 2, 3]),
            "bytes": b"hello",
            "na": pd.NA,
            "df": df,
        }
        safe, truncated = to_json_safe(raw, max_rows=3)
        assert truncated is True
        assert safe["nan"] is None
        assert safe["inf"] is None
        assert safe["dec"] == 12.34
        assert safe["ts"].startswith("2026-01-02T03:04:05")
        assert safe["date"] == "2026-01-02"
        assert safe["np_int"] == 7 and type(safe["np_int"]) is int
        assert safe["np_float"] == 2.5 and type(safe["np_float"]) is float
        assert safe["np_bool"] is True
        assert safe["arr"] == [1, 2, 3]
        assert safe["bytes"] == "<bytes len=5>"
        assert safe["na"] is None
        assert safe["df"]["row_count"] == 10
        assert len(safe["df"]["rows"]) == 3
        assert safe["df"]["truncated"] is True
        # Strictly valid JSON without NaN/Infinity tokens
        encoded = json.dumps(safe, allow_nan=False)
        assert "NaN" not in encoded

    def test_envelope_statuses_and_exit_codes(self) -> None:
        assert envelope_exit_code(make_envelope("ok")) == 0
        assert envelope_exit_code(make_envelope("clarification_required")) == 0
        assert envelope_exit_code(make_envelope("failed")) == 1
        assert envelope_exit_code(make_envelope("error")) == 1

        mapped_ok = graph_result_to_envelope({"status": "succeeded", "scalar_result": 42, "generated_code": "result = 42"})
        assert mapped_ok["status"] == "ok"
        assert mapped_ok["result"] == 42
        assert mapped_ok["code"] == "result = 42"

        mapped_clar = graph_result_to_envelope(
            {"status": "needs_clarification", "clarification_required": {"question": "Which date format?"}}
        )
        assert mapped_clar["status"] == "clarification_required"
        assert mapped_clar["clarification"]["question"] == "Which date format?"

        mapped_infra = graph_result_to_envelope(
            {"status": "failed", "last_error_type": "INFRA_SANDBOX_ERROR", "last_error_message": "boom"}
        )
        assert mapped_infra["status"] == "error"
        assert mapped_infra["error_type"] == "INFRA_SANDBOX_ERROR"


class TestMultiFormatDataAndScalarExecution:
    def test_load_and_profile_csv_tsv_json_jsonl(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "date_str": ["01/02/2026", "03/04/2026", "N/A"],
                "val": [10.0, 999.0, 30.0],
            }
        )
        csv_p = tmp_path / "data.csv"
        tsv_p = tmp_path / "data.tsv"
        json_p = tmp_path / "data.json"
        jsonl_p = tmp_path / "data.jsonl"
        df.to_csv(csv_p, index=False)
        df.to_csv(tsv_p, sep="\t", index=False)
        df.to_json(json_p, orient="records")
        df.to_json(jsonl_p, orient="records", lines=True)

        for p in (csv_p, tsv_p, json_p, jsonl_p):
            loaded = load_dataframe(p)
            assert len(loaded) == 3
            prof = profile_dataset(p, top_k=2, sample_rows=2)
            assert prof.row_count == 3
            assert prof.column_count == 3
            by_col = {c.name: c for c in prof.columns}
            assert any(s.value == "N/A" for s in by_col["date_str"].sentinel_candidates)
            assert any(sc.shape == "99/99/9999" for sc in by_col["date_str"].shape_clusters)

        with pytest.raises(ValueError, match="Unsupported"):
            detect_format(tmp_path / "evil.exe")

    def test_duplicate_column_headers_do_not_crash_profiler(self, tmp_path: Path) -> None:
        dup_csv = tmp_path / "dup.csv"
        dup_csv.write_text("a,a,b\n1,2,3\n4,5,6\n", encoding="utf-8")
        prof = profile_dataset(dup_csv)
        assert prof.row_count == 2
        assert prof.column_count == 3

    def test_csv_scalar_result_without_parquet_output(self, tmp_path: Path) -> None:
        csv_p = tmp_path / "sales.csv"
        pd.DataFrame({"amount": [10.0, 20.0, 30.0]}).to_csv(csv_p, index=False)
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        prop = engine.propose(
            "result = {'mean': float(df['amount'].mean()), 'count': len(df)}\nprint('MEAN=', result['mean'])\n",
            csv_p,
            compute_diff=False,
            require_parquet_output=False,
        )
        assert prop.status == "STAGED"
        assert prop.exec_success is not None
        assert prop.diff_report is None
        assert prop.exec_success.scalar_result == {"mean": 20.0, "count": 3}
        assert "MEAN= 20.0" in prop.exec_success.stdout


class TestGraphReliabilityFixes:
    def test_extract_json_brace_fallback_and_interpret_retry(self) -> None:
        parsed = _extract_json_object('Sure, here is the JSON: {"objective": "sum", "confidence": 0.8} hope that helps!')
        assert parsed["objective"] == "sum"

        profile = DatasetProfile(path="x.csv", row_count=1, column_count=1, columns=[])
        client = MagicMock()
        client.complete.side_effect = [
            "broken json response",
            '{"objective": "fixed", "requires_clarification": false, "confidence": 0.9}',
        ]
        intent = _llm_interpret(client, {"query": "sum", "caller_type": "llm"}, profile)
        assert intent.objective == "fixed"
        assert client.complete.call_count == 2

    def test_llm_generate_raises_on_empty_choices(self) -> None:
        client = MagicMock()
        client.chat_completion.return_value = {"choices": [], "usage": {}}
        with pytest.raises(LLMClientError, match="no choices"):
            _llm_generate(client, {"query": "x", "dataset_profile": {}, "intent": {}})

    def test_heuristic_word_boundary_and_punctuation(self) -> None:
        prof = DatasetProfile(
            path="t.csv",
            row_count=5,
            column_count=1,
            columns=[
                ColumnProfile(
                    name="order_dt",
                    arrow_type="string",
                    row_count=5,
                    null_count=0,
                    non_null_count=5,
                    distinct_estimate=5,
                    shape_clusters=[ShapeCluster(shape="99/99/9999", count=5, masked_example="99/99/9999")],
                )
            ],
        )
        # "update" contains substring "date" but is not a date query
        update_intent = _heuristic_interpret({"query": "update labels", "caller_type": "llm"}, prof)
        assert update_intent.requires_clarification is False
        # Trailing punctuation on vague term must still trigger clarification
        vague_intent = _heuristic_interpret({"query": "clean it.", "caller_type": "llm"}, prof)
        assert vague_intent.requires_clarification is True

    def test_bounded_memory_saver_evicts_oldest_threads(self) -> None:
        saver = BoundedMemorySaver(max_threads=2)
        for tid in ("t1", "t2", "t3"):
            saver.put(
                {"configurable": {"thread_id": tid, "checkpoint_ns": ""}},
                {"id": f"cp-{tid}", "channel_values": {}, "channel_versions": {}, "versions_seen": {}, "v": 1, "ts": "2026-01-01T00:00:00Z"},
                {"source": "input", "step": 0, "parents": {}},
                {},
            )
        assert "t1" not in saver.storage
        assert "t2" in saver.storage
        assert "t3" in saver.storage
        # Must preserve defaultdict factory after eviction so put_writes() does not KeyError
        saver.put_writes(
            {"configurable": {"thread_id": "t2", "checkpoint_ns": "", "checkpoint_id": "cp-t2"}},
            [("ch", "val")],
            "task-1",
        )

    def test_stale_profile_refreshed_on_file_change(self, tmp_path: Path) -> None:
        csv_p = tmp_path / "changing.csv"
        pd.DataFrame({"a": [1, 2]}).to_csv(csv_p, index=False)
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        deps = PipelineDeps(
            engine=engine,
            generate_fn=lambda state: "result = len(df)\n",
        )
        graph = build_graph(deps)
        res1 = ask(graph, query="count rows", dataset_path=str(csv_p), thread_id="same-thread", compute_diff=False, require_parquet_output=False)
        assert res1["dataset_profile"]["row_count"] == 2
        assert res1["scalar_result"] == 2

        pd.DataFrame({"a": [1, 2, 3, 4, 5]}).to_csv(csv_p, index=False)
        res2 = ask(graph, query="count rows", dataset_path=str(csv_p), thread_id="same-thread", compute_diff=False, require_parquet_output=False)
        assert res2["dataset_profile"]["row_count"] == 5
        assert res2["scalar_result"] == 5
