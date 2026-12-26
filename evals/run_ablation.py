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
from core.config import LLMClient, get_settings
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
) -> tuple[AggregateMetrics, list[CaseScore]]:
    """Run matching evaluation cases with pacing delay and return metrics + per-case scores."""
    cases = load_questions(questions_path, split=split)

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
        graph = build_graph(active_deps)
        scores: list[CaseScore] = []

        for idx, case in enumerate(cases):
            if idx > 0 and delay_seconds > 0:
                sleep_fn(delay_seconds)
            case_data_path = _resolve_case_dataset(
                case,
                data_path=data_path,
                data_dir=resolved_data_dir,
                cache=dataset_cache,
            )
            t0 = time.monotonic()
            result: dict[str, Any] = ask(
                graph,
                query=case.question,
                dataset_path=str(case_data_path),
                caller_type="llm",
                pre_approved=False,
                key_columns=case.key_columns or None,
                dtype_expectations=case.expected_dtype_map or None,
            )
            wall_latency = time.monotonic() - t0
            result.setdefault("latency_seconds", wall_latency)
            if float(result.get("latency_seconds", 0.0)) < wall_latency:
                result["latency_seconds"] = wall_latency
            staged = Path(str(result["staged_path"])) if result.get("staged_path") else None
            # Do not pass clean_path as reference_path: tasks expect corrupted row counts or derived columns.
            scores.append(score_case(case, result, output_path=staged))

    return summarize_scores(scores), scores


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
    )
    payload = {
        "split": args.split,
        "delay_seconds": args.delay,
        "metrics": metrics.model_dump(),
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
