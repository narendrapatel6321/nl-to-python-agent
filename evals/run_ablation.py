"""Paced ablation evaluation runner supporting multi-dataset dispatch and --delay pacing."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from backends.local_proc import LocalProcBackend
from core.config import DailyRateLimitExceeded, LLMClient, LLMClientError, get_settings
from core.engine import SandboxEngine
from evals.corrupt import DATASET_SPECS, generate_dataset
from evals.scorer import AggregateMetrics, CaseScore, EvalCase, score_case, summarize_scores
from src.graph import ask, build_graph
from src.nodes import PipelineDeps


def load_questions(path: Path, *, split: str = "all") -> list[EvalCase]:
    """Load EvalCase items from a JSON array or JSONL file, optionally filtered by split."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else parsed.get("questions", [])
    cases = [EvalCase.model_validate(item) for item in items]
    if split != "all":
        cases = [c for c in cases if c.split == split]
    return cases


def _resolve_case_dataset(
    case: EvalCase,
    *,
    data_path: Path | None,
    data_dir: Path,
    cache: dict[tuple[str, int], Path],
) -> Path:
    if data_path is not None:
        return data_path
    if case.dataset_key is None or case.dataset_key not in DATASET_SPECS:
        raise ValueError(
            f"Case '{case.id}' has missing/unknown dataset_key '{case.dataset_key}'; pass --data to override."
        )
    seed = case.seed if case.seed is not None else 42
    cache_key = (case.dataset_key, seed)
    if cache_key in cache:
        return cache[cache_key]
    expected = data_dir / f"{case.dataset_key}_seed{seed}_corrupted.parquet"
    if not expected.exists():
        generated = generate_dataset(case.dataset_key, seed=seed, output_dir=data_dir)  # type: ignore[arg-type]
        expected = Path(generated.corrupted_path)
    cache[cache_key] = expected
    return expected


def _latest_records_by_id(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for rec in records:
        cid = str(rec.get("case_id") or rec.get("id") or "")
        if cid:
            latest[cid] = rec
    return latest


def _summarize_failure_breakdown(scores: Sequence[CaseScore]) -> dict[str, Any]:
    total = len(scores)
    exec_errors = 0
    retried = 0
    recovered = 0
    categories: dict[str, int] = {}
    for sc in scores:
        if sc.retry_count > 0:
            retried += 1
            if sc.passed:
                recovered += 1
        if sc.status not in {"succeeded", "needs_clarification", "disallowed", "policy_denied"}:
            exec_errors += 1
        if not sc.passed:
            key = sc.status if sc.status != "succeeded" else ("silent_failure" if sc.silent_failure else "failed")
            categories[key] = categories.get(key, 0) + 1
    return {
        "error_rate": round((exec_errors / total) if total > 0 else 0.0, 6),
        "retried_cases": retried,
        "repair_recovered": recovered,
        "repair_recovery_rate": round((recovered / retried) if retried > 0 else 0.0, 6),
        "failure_categories": dict(sorted(categories.items())),
    }


def run_ablation(
    *,
    questions_path: Path,
    data_path: Path | None = None,
    data_dir: Path | None = None,
    split: str = "all",
    delay_seconds: float = 0.0,
    deps: PipelineDeps | None = None,
    trust_generated_code: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
    jsonl_output: Path | None = None,
    resume: bool = False,
) -> tuple[AggregateMetrics, list[CaseScore]]:
    """Run matching evaluation cases with pacing delay and optional resume-safe JSONL output."""
    cases = load_questions(questions_path, split=split)
    completed_by_id: dict[str, CaseScore] = {}
    if jsonl_output is not None:
        jsonl_output.parent.mkdir(parents=True, exist_ok=True)
        if not resume and jsonl_output.exists():
            jsonl_output.write_text("", encoding="utf-8")
        elif resume and jsonl_output.exists():
            raw_lines: list[dict[str, Any]] = []
            for line in jsonl_output.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    raw_lines.append(rec)
            for cid, rec in _latest_records_by_id(raw_lines).items():
                if rec.get("status") != "api_error":
                    completed_by_id[cid] = CaseScore.model_validate(rec)

    ws_ctx = tempfile.TemporaryDirectory(prefix="nl2py_ablation_") if deps is None else nullcontext(None)
    data_ctx = (
        tempfile.TemporaryDirectory(prefix="nl2py_ablation_data_")
        if data_path is None and data_dir is None
        else nullcontext(None)
    )

    with ws_ctx as ws_tmp, data_ctx as data_tmp:
        if deps is None:
            assert ws_tmp is not None
            settings = get_settings()
            engine = SandboxEngine(
                LocalProcBackend(),
                Path(ws_tmp),
                trust_generated_code=trust_generated_code or settings.trust_generated_code,
            )
            active_deps = PipelineDeps(engine=engine, llm_client=LLMClient(settings))
        else:
            active_deps = deps

        resolved_data_dir = data_dir if data_dir is not None else (Path(data_tmp) if data_tmp else Path("."))
        dataset_cache: dict[tuple[str, int], Path] = {}
        graph = build_graph(active_deps, checkpointer=False)
        scores_by_id: dict[str, CaseScore] = dict(completed_by_id)
        executed_count = 0

        for case in cases:
            if case.id in completed_by_id:
                continue
            if executed_count > 0 and delay_seconds > 0:
                sleep_fn(delay_seconds)
            executed_count += 1
            case_data_path = _resolve_case_dataset(
                case,
                data_path=data_path,
                data_dir=resolved_data_dir,
                cache=dataset_cache,
            )
            t0 = time.monotonic()
            try:
                result: dict[str, Any] = ask(
                    graph,
                    query=case.question,
                    dataset_path=str(case_data_path),
                    caller_type="llm",
                    pre_approved=False,
                    key_columns=case.key_columns or None,
                    dtype_expectations=case.expected_dtype_map or None,
                )
            except DailyRateLimitExceeded:
                break
            except LLMClientError as exc:
                result = {
                    "status": "api_error",
                    "last_error_message": str(exc),
                    "retry_count": 0,
                    "latency_seconds": time.monotonic() - t0,
                    "token_usage": {},
                }
            wall_latency = time.monotonic() - t0
            result.setdefault("latency_seconds", wall_latency)
            if float(result.get("latency_seconds", 0.0)) < wall_latency:
                result["latency_seconds"] = wall_latency
            staged = Path(str(result["staged_path"])) if result.get("staged_path") else None
            # Do not pass clean_path as reference_path: tasks expect corrupted row counts or derived columns.
            sc = score_case(case, result, output_path=staged)
            scores_by_id[case.id] = sc
            if jsonl_output is not None and sc.status != "api_error":
                with jsonl_output.open("a", encoding="utf-8") as fh:
                    fh.write(sc.model_dump_json() + "\n")

    ordered_scores = [scores_by_id[c.id] for c in cases if c.id in scores_by_id]
    return summarize_scores(ordered_scores), ordered_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run paced ablation evals for nl-to-python-agent."
    )
    parser.add_argument(
        "--data",
        default=None,
        type=Path,
        help="Optional single Parquet file overriding per-task dataset_key/seed resolution.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        type=Path,
        help="Directory holding (or receiving) generated eval datasets when --data is omitted.",
    )
    parser.add_argument(
        "--questions",
        required=True,
        type=Path,
        help="Path to JSON or JSONL evaluation question file.",
    )
    parser.add_argument(
        "--split",
        default="all",
        help="Dataset split filter (e.g. dev, test, all).",
    )
    parser.add_argument(
        "--delay",
        default=0.0,
        type=float,
        help="Pacing delay in seconds between consecutive evaluation cases.",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Optional path to write full JSON evaluation report.",
    )
    parser.add_argument(
        "--jsonl-output",
        default=None,
        type=Path,
        help="Optional path to append non-api_error per-case JSONL records incrementally.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --jsonl-output skipping completed non-api_error case IDs.",
    )
    parser.add_argument(
        "--trust-generated-code",
        action="store_true",
        help="Explicit opt-in when running on a local backend whose untrusted_code_safe is False.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    metrics, scores = run_ablation(
        data_path=args.data,
        data_dir=args.data_dir,
        questions_path=args.questions,
        split=args.split,
        delay_seconds=max(0.0, float(args.delay)),
        trust_generated_code=bool(args.trust_generated_code),
        jsonl_output=args.jsonl_output,
        resume=bool(args.resume),
    )
    payload = {
        "split": args.split,
        "delay_seconds": args.delay,
        "metrics": metrics.model_dump(),
        "breakdown": _summarize_failure_breakdown(scores),
        "cases": [s.model_dump() for s in scores],
    }
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
