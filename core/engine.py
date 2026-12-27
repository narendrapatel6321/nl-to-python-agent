"""Synchronous SandboxEngine with propose/commit/replay_verify backed by SQLite WAL."""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.ast_guard import check_code
from core.contracts import (
    CallerType,
    ErrorTaxonomy,
    ExecFailure,
    ExecSuccess,
    ExecutionLimits,
    RawOutcome,
    SandboxBackend,
    SandboxCapabilities,
    classify,
)
from core.fs_utils import make_writable_tree, open_regular_file_nofollow, sha256_file

ProposalStatus = Literal["STAGED", "COMMITTED", "FAILED", "POLICY_DENIED"]

_HASH_CHUNK_BYTES = 1024 * 1024

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    caller_type TEXT NOT NULL,
    input_path TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    parent_snapshot_id TEXT,
    code TEXT NOT NULL,
    code_sha256 TEXT NOT NULL,
    staged_job_dir TEXT,
    staged_path TEXT,
    staged_sha256 TEXT,
    staged_size_bytes INTEGER,
    diff_report_json TEXT,
    error_type TEXT,
    error_signature TEXT,
    error_message TEXT,
    backend_name TEXT NOT NULL,
    untrusted_code_safe INTEGER NOT NULL,
    pre_approved INTEGER NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    peak_memory_bytes INTEGER,
    created_at TEXT NOT NULL,
    committed_at TEXT
);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    step_index INTEGER NOT NULL UNIQUE,
    proposal_id TEXT NOT NULL UNIQUE,
    parent_snapshot_id TEXT,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (proposal_id) REFERENCES proposals (proposal_id)
);
"""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stage_verified_copy(src: Path, dst_dir: Path, dst_name: str, *, expected_sha256: str) -> tuple[Path, str, int]:
    """Open src with O_NOFOLLOW, verify SHA-256 while copying to a temp file, and fsync."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_dir / f".{dst_name}.{uuid.uuid4().hex}.tmp"
    hasher = hashlib.sha256()
    total_bytes = 0
    fd = open_regular_file_nofollow(src)
    try:
        with os.fdopen(fd, "rb") as src_fh, open(tmp_dst, "wb") as dst_fh:
            while chunk := src_fh.read(_HASH_CHUNK_BYTES):
                hasher.update(chunk)
                dst_fh.write(chunk)
                total_bytes += len(chunk)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        actual_sha = hasher.hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"SHA-256 verification failed during commit: expected {expected_sha256}, got {actual_sha}"
            )
        return tmp_dst, actual_sha, total_bytes
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise


class ProposalResult(BaseModel):
    """Outcome of SandboxEngine.propose() — never mutates canonical snapshots."""

    model_config = ConfigDict(frozen=True)

    proposal_id: str
    status: ProposalStatus
    caller_type: CallerType
    backend_name: str
    capabilities: SandboxCapabilities
    exec_success: ExecSuccess | None = None
    exec_failure: ExecFailure | None = None
    staged_path: str | None = None
    staged_sha256: str | None = None
    input_sha256: str
    code_sha256: str
    diff_report: Any = None


class CommitResult(BaseModel):
    """Outcome of pure, SHA-256-verified atomic snapshot promotion."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    step_index: int
    proposal_id: str
    snapshot_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    committed_at: str


class ReplayVerifyResult(BaseModel):
    """Outcome of re-executing a committed snapshot's code to verify reproducibility."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    proposal_id: str
    verified: bool
    sha256_match: bool
    data_equivalent: bool
    expected_sha256: str
    replayed_sha256: str | None = None
    error_type: ErrorTaxonomy | None = None
    message: str = ""


class SandboxEngine:
    """Pure synchronous control-plane engine exposing propose(), commit(), and replay_verify()."""

    def __init__(
        self,
        backend: SandboxBackend,
        workspace_dir: Path | str,
        *,
        trust_generated_code: bool = False,
        default_limits: ExecutionLimits | None = None,
        run_ast_guard: bool = True,
        probe_on_init: bool = True,
    ) -> None:
        self._backend = backend
        self._workspace_dir = Path(workspace_dir).resolve()
        self._staging_root = self._workspace_dir / "staging"
        self._snapshots_root = self._workspace_dir / "snapshots"
        self._db_path = self._workspace_dir / "ledger.sqlite3"
        self._trust_generated_code = trust_generated_code
        self._default_limits = default_limits or ExecutionLimits()
        self._run_ast_guard = run_ast_guard
        self._cached_caps: SandboxCapabilities | None = None
        self._db_lock = threading.Lock()

        self._staging_root.mkdir(parents=True, exist_ok=True)
        self._snapshots_root.mkdir(parents=True, exist_ok=True)
        self._init_db()

        if probe_on_init:
            self._cached_caps = self._backend.probe()

    @property
    def workspace_dir(self) -> Path:
        return self._workspace_dir

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def backend(self) -> SandboxBackend:
        return self._backend

    @property
    def trust_generated_code(self) -> bool:
        return self._trust_generated_code

    @property
    def capabilities(self) -> SandboxCapabilities:
        if self._cached_caps is None:
            self._cached_caps = self._backend.probe()
        return self._cached_caps

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._db_path, timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init_db(self) -> None:
        with self._db_lock:
            con = self._connect()
            try:
                con.executescript(_SCHEMA_SQL)
                con.commit()
            finally:
                con.close()

    def _is_execution_allowed(self, caps: SandboxCapabilities, pre_approved: bool) -> bool:
        """Check whether observed capabilities or explicit approval allow running code."""
        return caps.untrusted_code_safe or self._trust_generated_code or pre_approved

    def _safe_cleanup(self, job_dir: Path) -> None:
        cleanup_fn = getattr(self._backend, "cleanup", None)
        if callable(cleanup_fn):
            cleanup_fn(job_dir)
            return
        if job_dir.exists() or os.path.lexists(job_dir):
            make_writable_tree(job_dir)
            shutil.rmtree(job_dir, ignore_errors=True)

    def _record_proposal(
        self,
        *,
        proposal_id: str,
        status: ProposalStatus,
        caller_type: CallerType,
        input_path: Path,
        input_sha256: str,
        parent_snapshot_id: str | None,
        code: str,
        code_sha256: str,
        staged_job_dir: Path | None,
        staged_path: str | None,
        staged_sha256: str | None,
        staged_size_bytes: int | None,
        diff_report_json: str | None,
        failure: ExecFailure | None,
        caps: SandboxCapabilities,
        pre_approved: bool,
        duration_seconds: float,
        peak_memory_bytes: int | None,
    ) -> None:
        with self._db_lock:
            con = self._connect()
            try:
                con.execute(
                    """
                    INSERT INTO proposals (
                        proposal_id, status, caller_type, input_path, input_sha256,
                        parent_snapshot_id, code, code_sha256, staged_job_dir,
                        staged_path, staged_sha256, staged_size_bytes, diff_report_json,
                        error_type, error_signature, error_message, backend_name,
                        untrusted_code_safe, pre_approved, duration_seconds,
                        peak_memory_bytes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        proposal_id,
                        status,
                        caller_type,
                        str(input_path),
                        input_sha256,
                        parent_snapshot_id,
                        code,
                        code_sha256,
                        str(staged_job_dir) if staged_job_dir is not None else None,
                        staged_path,
                        staged_sha256,
                        staged_size_bytes,
                        diff_report_json,
                        failure.error_type.value if failure is not None else None,
                        failure.signature if failure is not None else None,
                        failure.message if failure is not None else None,
                        caps.backend_name,
                        1 if caps.untrusted_code_safe else 0,
                        1 if pre_approved else 0,
                        duration_seconds,
                        peak_memory_bytes,
                        _utc_now_iso(),
                    ),
                )
                con.commit()
            finally:
                con.close()

    def _finalize_failure(
        self,
        *,
        proposal_id: str,
        status: ProposalStatus,
        caller_type: CallerType,
        input_path: Path,
        input_sha: str,
        parent_snapshot_id: str | None,
        code: str,
        code_sha: str,
        failure: ExecFailure,
        caps: SandboxCapabilities,
        pre_approved: bool,
        duration_seconds: float,
        peak_memory_bytes: int | None,
    ) -> ProposalResult:
        self._record_proposal(
            proposal_id=proposal_id,
            status=status,
            caller_type=caller_type,
            input_path=input_path,
            input_sha256=input_sha,
            parent_snapshot_id=parent_snapshot_id,
            code=code,
            code_sha256=code_sha,
            staged_job_dir=None,
            staged_path=None,
            staged_sha256=None,
            staged_size_bytes=None,
            diff_report_json=None,
            failure=failure,
            caps=caps,
            pre_approved=pre_approved,
            duration_seconds=duration_seconds,
            peak_memory_bytes=peak_memory_bytes,
        )
        return ProposalResult(
            proposal_id=proposal_id,
            status=status,
            caller_type=caller_type,
            backend_name=caps.backend_name,
            capabilities=caps,
            exec_failure=failure,
            input_sha256=input_sha,
            code_sha256=code_sha,
        )

    def propose(
        self,
        code: str,
        input_parquet_path: Path | str,
        *,
        caller_type: CallerType = "human",
        pre_approved: bool = False,
        parent_snapshot_id: str | None = None,
        limits: ExecutionLimits | None = None,
        key_columns: Sequence[str] | None = None,
        dtype_expectations: Mapping[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        compute_diff: bool = True,
        require_parquet_output: bool = True,
    ) -> ProposalResult:
        """Execute generated code in a staging job dir without mutating canonical snapshots."""
        proposal_id = uuid.uuid4().hex
        active_limits = limits or self._default_limits
        caps = self.capabilities
        input_raw = Path(input_parquet_path)
        input_sha = sha256_file(input_raw)
        input_path = input_raw.resolve()
        code_sha = _sha256_text(code)

        if parent_snapshot_id is not None and self.get_snapshot(parent_snapshot_id) is None:
            raise KeyError(f"Parent snapshot not found: {parent_snapshot_id}")

        # 1. Capability-driven policy gate
        if not self._is_execution_allowed(caps, pre_approved):
            raw = RawOutcome(host_error="POLICY_DENIED")
            err_type, err_msg = classify(raw, active_limits)
            assert err_type is not None
            return self._finalize_failure(
                proposal_id=proposal_id,
                status="POLICY_DENIED",
                caller_type=caller_type,
                input_path=input_path,
                input_sha=input_sha,
                parent_snapshot_id=parent_snapshot_id,
                code=code,
                code_sha=code_sha,
                failure=ExecFailure.from_classification(raw, err_type, err_msg),
                caps=caps,
                pre_approved=pre_approved,
                duration_seconds=0.0,
                peak_memory_bytes=None,
            )

        # 2. Host-side AST safety guard
        if self._run_ast_guard:
            guard = check_code(code)
            if not guard.allowed:
                if guard.syntax_error:
                    msg = guard.violations[0].message if guard.violations else "SyntaxError"
                    raw = RawOutcome(exit_code=1, syntax_error=True, stderr=msg)
                else:
                    msg = "; ".join(v.message for v in guard.violations)
                    raw = RawOutcome(
                        exit_code=1,
                        disallowed_operation=True,
                        disallowed_reason=msg,
                        stderr=f"DISALLOWED_OPERATION: {msg}",
                    )
                err_type, err_msg = classify(raw, active_limits)
                assert err_type is not None
                return self._finalize_failure(
                    proposal_id=proposal_id,
                    status="FAILED",
                    caller_type=caller_type,
                    input_path=input_path,
                    input_sha=input_sha,
                    parent_snapshot_id=parent_snapshot_id,
                    code=code,
                    code_sha=code_sha,
                    failure=ExecFailure.from_classification(raw, err_type, err_msg),
                    caps=caps,
                    pre_approved=pre_approved,
                    duration_seconds=0.0,
                    peak_memory_bytes=None,
                )

        # 3. Execute in staging directory
        job_dir = self._staging_root / proposal_id
        raw = self._backend.execute(
            code,
            input_path,
            job_dir,
            active_limits,
            cancel_event=cancel_event,
            require_parquet_output=require_parquet_output,
        )
        err_type, err_msg = classify(raw, active_limits)
        if err_type is not None:
            self._safe_cleanup(job_dir)
            return self._finalize_failure(
                proposal_id=proposal_id,
                status="FAILED",
                caller_type=caller_type,
                input_path=input_path,
                input_sha=input_sha,
                parent_snapshot_id=parent_snapshot_id,
                code=code,
                code_sha=code_sha,
                failure=ExecFailure.from_classification(raw, err_type, err_msg),
                caps=caps,
                pre_approved=pre_approved,
                duration_seconds=raw.duration_seconds,
                peak_memory_bytes=raw.peak_memory_bytes,
            )

        diff_report: Any = None
        should_diff = (
            compute_diff
            and raw.out_path is not None
            and raw.out_sha256 is not None
            and input_path.suffix.lower() == ".parquet"
        )
        if should_diff:
            from core.diff_engine import diff_parquet

            assert raw.out_path is not None
            staged_out = Path(raw.out_path)
            limit_mb = max(1, active_limits.memory_limit_bytes // (1024 * 1024))
            diff_mem_mb = min(256, max(64, limit_mb // 4))
            try:
                diff_report = diff_parquet(
                    input_path,
                    staged_out,
                    key_columns=key_columns,
                    memory_limit=f"{diff_mem_mb}MB",
                    dtype_expectations=dtype_expectations,
                )
            except Exception as exc:
                self._safe_cleanup(job_dir)
                diff_raw = RawOutcome(host_error=f"DIFF_ENGINE_FAILED: {exc}", duration_seconds=raw.duration_seconds)
                diff_err_type, diff_err_msg = classify(diff_raw, active_limits)
                assert diff_err_type is not None
                return self._finalize_failure(
                    proposal_id=proposal_id,
                    status="FAILED",
                    caller_type=caller_type,
                    input_path=input_path,
                    input_sha=input_sha,
                    parent_snapshot_id=parent_snapshot_id,
                    code=code,
                    code_sha=code_sha,
                    failure=ExecFailure.from_classification(diff_raw, diff_err_type, diff_err_msg),
                    caps=caps,
                    pre_approved=pre_approved,
                    duration_seconds=raw.duration_seconds,
                    peak_memory_bytes=raw.peak_memory_bytes,
                )

        exec_success = ExecSuccess(
            output_path=raw.out_path,
            output_sha256=raw.out_sha256,
            output_size_bytes=raw.out_size_bytes,
            scalar_result=raw.scalar_result,
            result_truncated=raw.result_truncated,
            stdout=raw.stdout,
            stderr=raw.stderr,
            stdout_truncated=raw.stdout_truncated,
            stderr_truncated=raw.stderr_truncated,
            duration_seconds=raw.duration_seconds,
            peak_memory_bytes=raw.peak_memory_bytes,
            artifacts=list(raw.artifacts),
        )
        self._record_proposal(
            proposal_id=proposal_id,
            status="STAGED",
            caller_type=caller_type,
            input_path=input_path,
            input_sha256=input_sha,
            parent_snapshot_id=parent_snapshot_id,
            code=code,
            code_sha256=code_sha,
            staged_job_dir=job_dir,
            staged_path=raw.out_path,
            staged_sha256=raw.out_sha256,
            staged_size_bytes=raw.out_size_bytes,
            diff_report_json=diff_report.model_dump_json() if diff_report is not None else None,
            failure=None,
            caps=caps,
            pre_approved=pre_approved,
            duration_seconds=raw.duration_seconds,
            peak_memory_bytes=raw.peak_memory_bytes,
        )
        return ProposalResult(
            proposal_id=proposal_id,
            status="STAGED",
            caller_type=caller_type,
            backend_name=caps.backend_name,
            capabilities=caps,
            exec_success=exec_success,
            staged_path=raw.out_path,
            staged_sha256=raw.out_sha256,
            input_sha256=input_sha,
            code_sha256=code_sha,
            diff_report=diff_report,
        )

    def commit(
        self,
        proposal_id: str,
        *,
        expected_sha256: str | None = None,
    ) -> CommitResult:
        """Pure, SHA-256-verified atomic promotion of a staged proposal to a canonical snapshot."""
        # Validate status and perform copy+fsync outside the SQLite write lock.
        row = self.get_proposal(proposal_id)
        if row is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        if row["status"] != "STAGED":
            raise ValueError(
                f"Proposal {proposal_id} cannot be committed from status '{row['status']}'"
            )

        if not row["staged_path"] or not row["staged_sha256"]:
            raise ValueError(f"Proposal {proposal_id} has no staged Parquet artifact to commit")
        recorded_sha = str(row["staged_sha256"])
        if expected_sha256 is not None and expected_sha256 != recorded_sha:
            raise ValueError(
                f"Caller expected_sha256 {expected_sha256} does not match staged SHA-256 {recorded_sha}"
            )

        staged_path = Path(str(row["staged_path"]))
        tmp_dst, verified_sha, size_bytes = _stage_verified_copy(
            staged_path,
            self._snapshots_root,
            proposal_id,
            expected_sha256=recorded_sha,
        )

        replaced_target: Path | None = None
        try:
            with self._db_lock:
                con = self._connect()
                try:
                    con.execute("BEGIN IMMEDIATE")
                    fresh = con.execute(
                        "SELECT status, staged_sha256, parent_snapshot_id, staged_job_dir FROM proposals WHERE proposal_id = ?",
                        (proposal_id,),
                    ).fetchone()
                    if fresh is None:
                        raise KeyError(f"Proposal not found: {proposal_id}")
                    if fresh["status"] != "STAGED":
                        raise ValueError(
                            f"Proposal {proposal_id} cannot be committed from status '{fresh['status']}'"
                        )
                    if str(fresh["staged_sha256"]) != verified_sha:
                        raise ValueError("Staged SHA-256 changed concurrently during commit")

                    next_step_row = con.execute(
                        "SELECT COALESCE(MAX(step_index), 0) + 1 AS next_step FROM snapshots"
                    ).fetchone()
                    step_index = int(next_step_row["next_step"])
                    snapshot_id = f"step_{step_index}"
                    target_path = self._snapshots_root / f"{snapshot_id}.parquet"

                    os.replace(tmp_dst, target_path)
                    replaced_target = target_path

                    now_iso = _utc_now_iso()
                    con.execute(
                        """
                        INSERT INTO snapshots (
                            snapshot_id, step_index, proposal_id, parent_snapshot_id,
                            path, sha256, size_bytes, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            snapshot_id,
                            step_index,
                            proposal_id,
                            fresh["parent_snapshot_id"],
                            str(target_path),
                            verified_sha,
                            size_bytes,
                            now_iso,
                        ),
                    )
                    con.execute(
                        "UPDATE proposals SET status = 'COMMITTED', committed_at = ? WHERE proposal_id = ?",
                        (now_iso, proposal_id),
                    )
                    con.commit()
                    staged_job_dir = fresh["staged_job_dir"]
                except Exception:
                    try:
                        con.rollback()
                    except Exception:
                        pass
                    if replaced_target is not None and replaced_target.exists():
                        try:
                            replaced_target.unlink()
                        except OSError:
                            pass
                    raise
                finally:
                    con.close()
        finally:
            if tmp_dst.exists():
                try:
                    tmp_dst.unlink()
                except OSError:
                    pass

        if staged_job_dir:
            self._safe_cleanup(Path(str(staged_job_dir)))

        return CommitResult(
            snapshot_id=snapshot_id,
            step_index=step_index,
            proposal_id=proposal_id,
            snapshot_path=str(target_path),
            sha256=verified_sha,
            size_bytes=size_bytes,
            committed_at=now_iso,
        )

    def replay_verify(
        self,
        snapshot_id: str,
        *,
        pre_approved: bool = False,
        limits: ExecutionLimits | None = None,
    ) -> ReplayVerifyResult:
        """Re-execute a committed snapshot's code and verify SHA-256 and data equivalence."""
        snap = self.get_snapshot(snapshot_id)
        if snap is None:
            raise KeyError(f"Snapshot not found: {snapshot_id}")
        prop = self.get_proposal(str(snap["proposal_id"]))
        if prop is None:
            raise KeyError(f"Proposal not found for snapshot: {snapshot_id}")

        snap_path = Path(str(snap["path"]))
        expected_sha = str(snap["sha256"])
        if not snap_path.exists() or sha256_file(snap_path) != expected_sha:
            return ReplayVerifyResult(
                snapshot_id=snapshot_id,
                proposal_id=str(prop["proposal_id"]),
                verified=False,
                sha256_match=False,
                data_equivalent=False,
                expected_sha256=expected_sha,
                message="Canonical snapshot missing or SHA-256 tampered",
            )

        caps = self.capabilities
        if not self._is_execution_allowed(caps, pre_approved):
            return ReplayVerifyResult(
                snapshot_id=snapshot_id,
                proposal_id=str(prop["proposal_id"]),
                verified=False,
                sha256_match=False,
                data_equivalent=False,
                expected_sha256=expected_sha,
                error_type=ErrorTaxonomy.POLICY_DENIED,
                message="Execution denied by sandbox policy during replay_verify",
            )

        active_limits = limits or self._default_limits
        replay_dir = self._staging_root / f"replay_{uuid.uuid4().hex}"
        try:
            raw = self._backend.execute(
                str(prop["code"]),
                Path(str(prop["input_path"])),
                replay_dir,
                active_limits,
            )
            err_type, err_msg = classify(raw, active_limits)
            if err_type is not None:
                return ReplayVerifyResult(
                    snapshot_id=snapshot_id,
                    proposal_id=str(prop["proposal_id"]),
                    verified=False,
                    sha256_match=False,
                    data_equivalent=False,
                    expected_sha256=expected_sha,
                    error_type=err_type,
                    message=err_msg,
                )

            assert raw.out_path is not None and raw.out_sha256 is not None
            sha_match = raw.out_sha256 == expected_sha
            if sha_match:
                data_eq = True
            else:
                from core.diff_engine import diff_parquet

                diff = diff_parquet(snap_path, Path(raw.out_path))
                data_eq = (
                    diff.before_row_count == diff.after_row_count
                    and not diff.added_columns
                    and not diff.removed_columns
                    and all(cd.changed_cells == 0 and not cd.dtype_changed for cd in diff.column_diffs)
                )

            return ReplayVerifyResult(
                snapshot_id=snapshot_id,
                proposal_id=str(prop["proposal_id"]),
                verified=sha_match or data_eq,
                sha256_match=sha_match,
                data_equivalent=data_eq,
                expected_sha256=expected_sha,
                replayed_sha256=raw.out_sha256,
                message="Replay matched SHA-256" if sha_match else (
                    "Replay matched data content (Parquet bytes differed)" if data_eq else "Replay output diverged"
                ),
            )
        finally:
            self._safe_cleanup(replay_dir)

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._db_lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT * FROM proposals WHERE proposal_id = ?",
                    (proposal_id,),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                con.close()

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._db_lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT * FROM snapshots WHERE snapshot_id = ?",
                    (snapshot_id,),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                con.close()

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self._db_lock:
            con = self._connect()
            try:
                rows = con.execute(
                    "SELECT * FROM snapshots ORDER BY step_index ASC"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                con.close()
