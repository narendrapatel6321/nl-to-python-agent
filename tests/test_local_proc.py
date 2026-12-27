"""Tests for LocalProcBackend, profiler, diff_engine, SandboxEngine, and backend contracts."""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from backends.docker_backend import DockerBackend
from backends.local_proc import LocalProcBackend
from core.contracts import (
    ErrorTaxonomy,
    ExecutionLimits,
    SandboxBackend,
    classify,
)
from core.diff_engine import diff_parquet
from core.engine import SandboxEngine
from core.fs_utils import dtype_matches, sha256_file
from core.profiler import mask_value_shape, profile_parquet


def _write_sample_parquet(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "date": ["2026-01-10", "2026-01-11", "N/A", "2026-01-13"],
            "amount": [100.0, 999.0, 50.0, None],
            "category": ["A", "B", "A", "-"],
        }
    )
    df.to_parquet(path, index=False)
    return path


class TestLocalProcBackend:
    def test_conforms_to_sandbox_backend_protocol(self) -> None:
        assert isinstance(LocalProcBackend(), SandboxBackend)
        assert isinstance(DockerBackend(), SandboxBackend)

    def test_probe_fails_closed_when_canaries_crash(self) -> None:
        backend = LocalProcBackend()
        with patch.object(backend, "_run_canary_command", side_effect=OSError("spawn failed")):
            caps = backend.probe()
        assert caps.network_blocked is False
        assert caps.fs_read_isolated is False
        assert caps.fs_write_isolated is False
        assert caps.same_uid_as_host is True
        assert caps.untrusted_code_safe is False
        assert len(caps.probe_errors) >= 3

    def test_probe_reports_untrusted_code_safe_false(self) -> None:
        backend = LocalProcBackend()
        caps = backend.probe()
        assert caps.backend_name == "local_proc"
        assert caps.untrusted_code_safe is False

    def test_symlink_output_rejected(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "input.parquet")
        target = tmp_path / "secret.parquet"
        _write_sample_parquet(target)
        job_dir = tmp_path / "job_symlink"

        code = f"import os\nos.symlink({str(target)!r}, OUTPUT_PATH)\n"
        backend = LocalProcBackend()
        try:
            raw = backend.execute(
                code,
                input_pq,
                job_dir,
                ExecutionLimits(timeout_seconds=10.0),
                restrict_runtime=False,
            )
            assert raw.out_is_symlink_or_special is True
            err_type, _ = classify(raw)
            assert err_type == ErrorTaxonomy.OUTPUT_INVALID_PARQUET
        finally:
            backend.cleanup(job_dir)
            # Idempotent cleanup
            backend.cleanup(job_dir)
            assert not job_dir.exists()

    def test_timeout_triggers_cleanup_and_kills_process_tree(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "input.parquet")
        job_dir = tmp_path / "job_timeout"
        code = "while True:\n    pass\n"
        backend = LocalProcBackend()
        try:
            raw = backend.execute(
                code,
                input_pq,
                job_dir,
                ExecutionLimits(timeout_seconds=0.6),
            )
            assert raw.timed_out is True
            assert classify(raw)[0] == ErrorTaxonomy.TIMEOUT
            assert raw.duration_seconds < 10.0
        finally:
            backend.cleanup(job_dir)
            assert not job_dir.exists()
        assert backend.reap_orphans() == 0

    def test_input_immutability_verified(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "input.parquet")
        before_hash = sha256_file(input_pq)
        job_dir = tmp_path / "job_mutate"

        # Attempt to overwrite the copied input file inside job_dir (should fail due to 0o444 or get caught)
        code = (
            "df['amount'] = df['amount'].fillna(0.0)\n"
            "result_df = df\n"
        )
        backend = LocalProcBackend()
        try:
            raw = backend.execute(
                code,
                input_pq,
                job_dir,
                ExecutionLimits(timeout_seconds=10.0),
                restrict_runtime=False,
            )
            assert classify(raw) == (None, "")
            assert sha256_file(input_pq) == before_hash
        finally:
            backend.cleanup(job_dir)

        # Explicitly mutate original file from child process to confirm host SHA-256 catches it
        job_dir2 = tmp_path / "job_mutate_host"
        mutate_code = f"open({str(input_pq)!r}, 'ab').write(b'TAMPER')\n"
        try:
            raw2 = backend.execute(
                mutate_code,
                input_pq,
                job_dir2,
                ExecutionLimits(timeout_seconds=10.0),
                restrict_runtime=False,
            )
            assert raw2.host_error == "INPUT_MUTATED"
            assert classify(raw2)[0] == ErrorTaxonomy.INFRA_SANDBOX_ERROR
        finally:
            backend.cleanup(job_dir2)

    def test_no_secret_env_leaked(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_API_KEY", "sk-super-secret-value")
        input_pq = _write_sample_parquet(tmp_path / "input.parquet")
        job_dir = tmp_path / "job_env"
        code = (
            "import os\n"
            "assert 'LLM_API_KEY' not in os.environ, 'secret leaked!'\n"
            "result_df = df.copy()\n"
        )
        backend = LocalProcBackend()
        try:
            raw = backend.execute(
                code,
                input_pq,
                job_dir,
                ExecutionLimits(timeout_seconds=10.0),
                restrict_runtime=False,
            )
            assert classify(raw) == (None, "")
        finally:
            backend.cleanup(job_dir)


class TestSandboxEngineAndLedger:
    def test_policy_gate_denies_untrusted_backend_without_opt_in(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(
            LocalProcBackend(),
            tmp_path / "ws",
            trust_generated_code=False,
        )
        assert engine.capabilities.untrusted_code_safe is False

        result = engine.propose(
            "result_df = df.copy()\n",
            input_pq,
            caller_type="llm",
        )
        assert result.status == "POLICY_DENIED"
        assert result.exec_failure is not None
        assert result.exec_failure.error_type == ErrorTaxonomy.POLICY_DENIED
        assert result.exec_failure.is_retryable is False
        assert engine.list_snapshots() == []

        # Confirm SQLite ledger is in WAL mode
        con = sqlite3.connect(engine.db_path)
        try:
            mode = con.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"
        finally:
            con.close()

    def test_propose_commit_sha256_promotion_and_replay(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(
            LocalProcBackend(),
            tmp_path / "ws",
            trust_generated_code=True,
        )
        code = (
            "import pandas as pd\n"
            "out = df.copy()\n"
            "out['amount'] = out['amount'].fillna(0.0)\n"
            "result_df = out\n"
        )
        prop = engine.propose(
            code,
            input_pq,
            caller_type="human",
            key_columns=["id"],
            dtype_expectations={"amount": "DOUBLE"},
        )
        assert prop.status == "STAGED"
        assert prop.exec_success is not None
        assert prop.staged_sha256 is not None
        assert prop.diff_report is not None
        assert prop.diff_report.all_dtype_assertions_passed is True
        # No canonical snapshot promoted before commit
        assert engine.list_snapshots() == []

        # Mismatched expected SHA-256 must refuse promotion
        with pytest.raises(ValueError, match="does not match"):
            engine.commit(prop.proposal_id, expected_sha256="0" * 64)
        assert engine.list_snapshots() == []

        # Verified atomic commit promotes snapshot
        commit = engine.commit(prop.proposal_id, expected_sha256=prop.staged_sha256)
        assert commit.snapshot_id == "step_1"
        assert commit.step_index == 1
        snap_path = Path(commit.snapshot_path)
        assert snap_path.exists()
        assert sha256_file(snap_path) == commit.sha256 == prop.staged_sha256

        # Re-committing is rejected
        with pytest.raises(ValueError, match="cannot be committed"):
            engine.commit(prop.proposal_id)

        # Replay verify passes
        replay = engine.replay_verify(commit.snapshot_id)
        assert replay.verified is True
        assert replay.data_equivalent is True

    def test_ast_guard_blocks_os_import_in_engine(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(
            LocalProcBackend(),
            tmp_path / "ws",
            trust_generated_code=True,
        )
        prop = engine.propose("import os\nresult_df = df\n", input_pq)
        assert prop.status == "FAILED"
        assert prop.exec_failure is not None
        assert prop.exec_failure.error_type == ErrorTaxonomy.DISALLOWED_OPERATION

    def test_propose_rejects_missing_parent_snapshot(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        with pytest.raises(KeyError, match="Parent snapshot not found"):
            engine.propose("result_df = df.copy()\n", input_pq, parent_snapshot_id="step_999")

    def test_diff_failure_cleans_job_dir_and_records_failed(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        with patch("core.diff_engine.diff_parquet", side_effect=RuntimeError("duckdb boom")):
            prop = engine.propose("result_df = df.copy()\n", input_pq)
        assert prop.status == "FAILED"
        assert prop.exec_failure is not None
        assert prop.exec_failure.error_type == ErrorTaxonomy.INFRA_SANDBOX_ERROR
        assert "DIFF_ENGINE_FAILED" in prop.exec_failure.message
        job_dir = engine.workspace_dir / "staging" / prop.proposal_id
        assert not job_dir.exists()
        assert engine.get_proposal(prop.proposal_id)["status"] == "FAILED"

    def test_commit_cleans_replaced_snapshot_on_db_error(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "step_0.parquet")
        engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
        prop = engine.propose("result_df = df.copy()\n", input_pq)
        assert prop.status == "STAGED"

        real_connect = engine._connect

        class _FailingConn:
            def __init__(self, inner) -> None:
                self._inner = inner

            def execute(self, sql: str, params=()):
                if "UPDATE proposals SET status = 'COMMITTED'" in sql:
                    raise sqlite3.OperationalError("simulated disk full")
                return self._inner.execute(sql, params)

            def commit(self) -> None:
                self._inner.commit()

            def rollback(self) -> None:
                self._inner.rollback()

            def close(self) -> None:
                self._inner.close()

        with patch.object(engine, "_connect", side_effect=lambda: _FailingConn(real_connect())):
            with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
                engine.commit(prop.proposal_id, expected_sha256=prop.staged_sha256)

        assert engine.list_snapshots() == []
        assert list((engine.workspace_dir / "snapshots").glob("step_*.parquet")) == []


class TestProfilerAndDiffEngine:
    def test_profiler_extracts_sentinels_shapes_and_samples(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "sample.parquet")
        prof = profile_parquet(input_pq, top_k=3, sample_rows=3)
        assert prof.row_count == 4
        assert prof.column_count == 4
        assert len(prof.sample_rows_delimited) == 3

        by_name = {c.name: c for c in prof.columns}
        assert by_name["amount"].null_count == 1
        assert any(s.value == "999.0" for s in by_name["amount"].sentinel_candidates)
        assert any(s.value == "N/A" for s in by_name["date"].sentinel_candidates)
        assert any(s.value == "-" for s in by_name["category"].sentinel_candidates)
        assert mask_value_shape("2026-01-10") == "9999-99-99"
        assert any(cl.shape == "9999-99-99" for cl in by_name["date"].shape_clusters)

    def test_diff_engine_reports_changed_pct_new_nulls_and_samples(self, tmp_path: Path) -> None:
        before = tmp_path / "before.parquet"
        after = tmp_path / "after.parquet"
        pd.DataFrame({"id": [1, 2, 3, 4], "val": [10.0, 20.0, 30.0, 40.0]}).to_parquet(before, index=False)
        pd.DataFrame({"id": [1, 2, 3, 4], "val": [10.0, None, 35.0, 40.0]}).to_parquet(after, index=False)

        report = diff_parquet(
            before,
            after,
            key_columns=["id"],
            dtype_expectations={"val": "DOUBLE"},
        )
        assert report.matched_rows == 4
        assert report.rows_added == 0
        assert report.rows_removed == 0
        assert report.all_dtype_assertions_passed is True
        val_diff = next(cd for cd in report.column_diffs if cd.column == "val")
        assert val_diff.changed_cells == 2
        assert pytest.approx(val_diff.pct_cells_changed, abs=1e-4) == 50.0
        assert val_diff.new_nulls_introduced == 1
        assert len(report.worst_case_samples) == 2

    def test_diff_engine_duplicate_keys_no_fanout_and_numeric_order(self, tmp_path: Path) -> None:
        before = tmp_path / "before_dup.parquet"
        after = tmp_path / "after_dup.parquet"
        pd.DataFrame({"k": [1, 1, 2], "v": [10.0, 20.0, 30.0]}).to_parquet(before, index=False)
        pd.DataFrame({"k": [1, 1, 2], "v": [10.0, 25.0, 35.0]}).to_parquet(after, index=False)
        report = diff_parquet(before, after, key_columns=["k"])
        assert report.matched_rows == 3
        assert report.rows_added == 0
        assert report.rows_removed == 0
        v_diff = next(cd for cd in report.column_diffs if cd.column == "v")
        assert v_diff.changed_cells == 2

        b2 = tmp_path / "b2.parquet"
        a2 = tmp_path / "a2.parquet"
        pd.DataFrame({"v": list(range(12))}).to_parquet(b2, index=False)
        pd.DataFrame({"v": [x + 1 for x in range(12)]}).to_parquet(a2, index=False)
        unkeyed = diff_parquet(b2, a2, max_sample_diffs=12)
        assert [s.row_key for s in unkeyed.worst_case_samples[:3]] == ["1", "2", "3"]

    def test_dtype_matches_exact_families(self) -> None:
        assert dtype_matches("INT", "BIGINT") is True
        assert dtype_matches("INT", "INTEGER") is True
        assert dtype_matches("INT", "INTERVAL") is False
        assert dtype_matches("INT", "UINT8") is False
        assert dtype_matches("DOUBLE", "DOUBLE") is True
        assert dtype_matches("VARCHAR", "VARCHAR") is True

    def test_docker_backend_mocked_probe_cancel_and_reap(self, tmp_path: Path) -> None:
        docker = DockerBackend()
        assert docker.image == "nl-to-python-agent-sandbox:latest"

        # Probe falls back to memory_cap_kind="none" when ephemeral commands fail
        with patch.object(docker, "docker_available", return_value=True), patch.object(
            docker, "_run_ephemeral_command", return_value=(1, "", "boom", False, 0)
        ):
            caps = docker.probe()
        assert caps.memory_cap_kind == "none"
        assert caps.untrusted_code_safe is False

        # Pre-cancelling a job before container creation returns cancelled=True
        input_pq = _write_sample_parquet(tmp_path / "in.parquet")
        docker.cancel("job-precancel")
        with patch.object(docker, "docker_available", return_value=True):
            raw = docker.execute(
                "result_df = df\n",
                input_pq,
                tmp_path / "job_dir",
                ExecutionLimits(timeout_seconds=5.0),
                job_id="job-precancel",
            )
        assert raw.cancelled is True

        # reap_orphans removes labeled containers
        removed: list[list[str]] = []

        def fake_run(args: list[str], *, timeout: float = 30.0):
            removed.append(args)
            if args[:2] == ["ps", "-aq"]:
                return subprocess.CompletedProcess(args, 0, stdout="cid1\ncid2\n", stderr="")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        with patch.object(docker, "docker_available", return_value=True), patch.object(
            docker, "_run_docker", side_effect=fake_run
        ):
            assert docker.reap_orphans() == 2
        assert ["rm", "-f", "cid1"] in removed
        assert ["rm", "-f", "cid2"] in removed

    def test_docker_backend_flags_and_optional_probe(self, tmp_path: Path) -> None:
        docker = DockerBackend()
        cmd = docker.build_create_cmd(
            job_id="testjob",
            in_dir=tmp_path,
            out_dir=tmp_path,
            limits=ExecutionLimits(),
            command=["python3", "-c", "print(1)"],
        )
        assert "--rm" not in cmd
        assert "--network=none" in cmd
        assert "--read-only" in cmd
        assert "--cap-drop=ALL" in cmd
        assert "--security-opt=no-new-privileges" in cmd

        if not docker.docker_available():
            pytest.skip("Docker daemon unavailable")
        caps = docker.probe()
        assert caps.backend_name == "docker"

    def test_runner_blocks_imports_and_builtins_even_without_ast_guard(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "in.parquet")
        backend = LocalProcBackend()
        job_dir = tmp_path / "job_restrict"
        try:
            raw = backend.execute(
                "import os\nresult_df = df\n",
                input_pq,
                job_dir,
                ExecutionLimits(timeout_seconds=10.0),
                restrict_runtime=True,
            )
            err_type, _ = classify(raw)
            assert err_type == ErrorTaxonomy.DISALLOWED_OPERATION
        finally:
            backend.cleanup(job_dir)

    def test_stdout_and_stderr_are_truncated_safely(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "in.parquet")
        backend = LocalProcBackend()
        job_dir = tmp_path / "job_stdio"
        limits = ExecutionLimits(timeout_seconds=10.0, max_stdio_bytes=512)
        code = "print('A' * 5000)\nresult_df = df.copy()\n"
        try:
            raw = backend.execute(code, input_pq, job_dir, limits)
            assert classify(raw) == (None, "")
            assert raw.stdout_truncated is True
            assert len(raw.stdout.encode("utf-8")) <= 512
        finally:
            backend.cleanup(job_dir)

    def test_savefig_confined_to_output_dir(self, tmp_path: Path) -> None:
        input_pq = _write_sample_parquet(tmp_path / "in.parquet")
        backend = LocalProcBackend()
        job_ok = tmp_path / "job_chart_ok"
        job_esc = tmp_path / "job_chart_esc"
        escape_path = tmp_path / "escaped.png"
        ok_code = (
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([1, 2], [3, 4])\n"
            "plt.savefig('plot.png')\n"
            "fig.savefig('fig_plot.svg')\n"
            "result_df = df.copy()\n"
        )
        esc_code = (
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([1, 2], [3, 4])\n"
            f"plt.savefig({str(escape_path)!r})\n"
            "result_df = df.copy()\n"
        )
        try:
            raw_ok = backend.execute(ok_code, input_pq, job_ok, ExecutionLimits(timeout_seconds=30.0))
            assert classify(raw_ok) == (None, "")
            names = {Path(p).name for p in raw_ok.artifacts}
            assert "plot.png" in names
            assert "fig_plot.svg" in names

            raw_esc = backend.execute(esc_code, input_pq, job_esc, ExecutionLimits(timeout_seconds=30.0))
            assert classify(raw_esc)[0] == ErrorTaxonomy.DISALLOWED_OPERATION
            assert not escape_path.exists()
        finally:
            backend.cleanup(job_ok)
            backend.cleanup(job_esc)
