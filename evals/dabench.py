"""Resume-safe InfiAgent-DABench benchmark runner and @key[value] scorer."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from backends.local_proc import LocalProcBackend
from core.config import DailyRateLimitExceeded, LLMClient, LLMClientError, get_settings
from core.engine import SandboxEngine
from evals.scorer import wilson_interval
from src.graph import ask, build_graph
from src.nodes import PipelineDeps

_TAG_VALUE_RE = re.compile(r"@([A-Za-z0-9_]+)\[([^\]]*)\]")


def parse_tagged_answers(text: str) -> dict[str, str]:
    """Extract `@key[value]` pairs from stdout or formatted string output."""
    if not text:
        return {}
    return {match.group(1).strip(): match.group(2).strip().strip('"').strip("'") for match in _TAG_VALUE_RE.finditer(text)}


def _normalize_label_answers(label_record: Mapping[str, Any]) -> dict[str, str]:
    """Normalize official InfiAgent-DABench label formats into a {key: expected_value} dict."""
    common = label_record.get("common_answers")
    if isinstance(common, list):
        out: dict[str, str] = {}
        for pair in common:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out[str(pair[0]).strip()] = str(pair[1]).strip()
        if out:
            return out
    raw_label = label_record.get("label") or label_record.get("ground_truth") or ""
    if isinstance(raw_label, dict):
        return {str(k).strip(): str(v).strip() for k, v in raw_label.items()}
    return parse_tagged_answers(str(raw_label))


def _values_match(expected: str, actual: Any, *, rel_tol: float = 1e-2, abs_tol: float = 1e-2) -> bool:
    if actual is None:
        return False
    exp_str = str(expected).strip().strip('"').strip("'")
    act_str = str(actual).strip().strip('"').strip("'")
    if exp_str.lower() == act_str.lower():
        return True
    try:
        exp_num = float(exp_str.replace(",", "").rstrip("%"))
        act_num = float(act_str.replace(",", "").rstrip("%"))
        if math.isfinite(exp_num) and math.isfinite(act_num):
            return math.isclose(exp_num, act_num, rel_tol=rel_tol, abs_tol=abs_tol)
    except ValueError:
        pass
    return False


def extract_predicted_answers(
    expected_keys: Sequence[str],
    scalar_result: Any,
    stdout: str,
) -> dict[str, Any]:
    """Extract predicted answers from structured `result` dict/scalar or `@key[value]` stdout."""
    preds: dict[str, Any] = {}
    if isinstance(scalar_result, Mapping):
        for k, v in scalar_result.items():
            preds[str(k).strip().lstrip("@")] = v
    elif scalar_result is not None and len(expected_keys) == 1:
        preds[expected_keys[0]] = scalar_result

    tagged = parse_tagged_answers(stdout)
    for k, v in tagged.items():
        preds.setdefault(k, v)
    return preds


def score_dabench_case(
    expected: Mapping[str, str],
    result: Mapping[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    """Return (passed, failure_category, predicted_answers) for a single DABench item."""
    status = str(result.get("status", "unknown"))
    err_type = str(result.get("last_error_type") or "")
    if status != "succeeded":
        if status == "api_error":
            return False, "api_error", {}
        if err_type:
            return False, err_type.lower(), {}
        return False, status.lower() or "execution_error", {}

    preds = extract_predicted_answers(
        list(expected.keys()),
        result.get("scalar_result"),
        str(result.get("stdout") or ""),
    )
    if not expected:
        return True, "", preds
    if not preds:
        return False, "missing_answer", preds

    pred_lower = {k.lower(): v for k, v in preds.items()}
    for key, exp_val in expected.items():
        if key not in preds and key.lower() not in pred_lower:
            return False, "missing_answer", preds
        act_val = preds[key] if key in preds else pred_lower[key.lower()]
        if not _values_match(exp_val, act_val):
            return False, "wrong_answer", preds
    return True, "", preds


def load_dabench_dataset(
    questions_path: Path,
    labels_path: Path,
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Load official InfiAgent-DABench JSONL questions paired with normalized ground-truth labels."""
    labels_by_id: dict[str, dict[str, str]] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = str(rec.get("id") if rec.get("id") is not None else rec.get("query_id"))
        labels_by_id[qid] = _normalize_label_answers(rec)

    items: list[dict[str, Any]] = []
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = str(rec.get("id") if rec.get("id") is not None else rec.get("query_id"))
        csv_name = str(rec.get("file_name") or rec.get("csv_name") or rec.get("table_name") or "")
        items.append(
            {
                "id": qid,
                "question": str(rec.get("question") or ""),
                "constraints": str(rec.get("constraints") or ""),
                "format": str(rec.get("format") or rec.get("format_spec") or ""),
                "level": str(rec.get("level") or rec.get("difficulty") or ""),
                "csv_path": str((tables_dir / csv_name).resolve()),
                "expected": labels_by_id.get(qid, {}),
            }
        )
    return items


def build_dabench_prompt(item: Mapping[str, Any]) -> str:
    """Format a DABench question requesting both `result` dict and `@key[value]` stdout."""
    parts = [str(item["question"]).strip()]
    if item.get("constraints"):
        parts.append(f"Constraints: {item['constraints']}")
    fmt = str(item.get("format") or "").strip()
    expected_keys = list((item.get("expected") or {}).keys())
    if fmt:
        parts.append(f"Required format: {fmt}")
    if expected_keys:
        keys_str = ", ".join(repr(k) for k in expected_keys)
        parts.append(
            f"Assign a Python dict named `result` containing keys [{keys_str}] "
            "AND print each answer in `@key[value]` format."
        )
    else:
        parts.append("Assign your final answer to a Python variable named `result` and print it.")
    return "\n".join(parts)


def latest_records_by_question(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load JSONL keeping only the latest verdict per question_id."""
    latest: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return latest
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = str(rec.get("question_id") or rec.get("id") or "")
        if qid:
            latest[qid] = rec
    return latest


def summarize_dabench_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize latest verdict per question_id into accuracy, CI, errors, and repair stats."""
    latest: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        qid = str(rec.get("question_id") or rec.get("id") or "")
        if qid:
            latest[qid] = rec

    verdicts = list(latest.values())
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.get("passed"))
    exec_errors = sum(
        1 for v in verdicts if v.get("failure_category") not in {"", "wrong_answer", "missing_answer", "api_error"}
    )
    api_errors = sum(1 for v in verdicts if v.get("failure_category") == "api_error")
    retried = sum(1 for v in verdicts if int(v.get("retry_count", 0)) > 0)
    recovered = sum(1 for v in verdicts if int(v.get("retry_count", 0)) > 0 and v.get("passed"))
    categories = Counter(
        str(v.get("failure_category")) for v in verdicts if not v.get("passed") and v.get("failure_category")
    )
    ci_low, ci_high = wilson_interval(passed, total)
    latencies = [float(v.get("latency_seconds", 0.0)) for v in verdicts]
    tokens = sum(int(v.get("total_tokens", 0)) for v in verdicts)
    return {
        "total_questions": total,
        "correct": passed,
        "exec_accuracy": round((passed / total) if total > 0 else 0.0, 6),
        "wilson_95_ci": [ci_low, ci_high],
        "error_rate": round((exec_errors / total) if total > 0 else 0.0, 6),
        "api_error_count": api_errors,
        "retried_cases": retried,
        "repair_recovered": recovered,
        "repair_recovery_rate": round((recovered / retried) if retried > 0 else 0.0, 6),
        "failure_categories": dict(sorted(categories.items())),
        "mean_latency_seconds": round((sum(latencies) / total) if total > 0 else 0.0, 4),
        "total_tokens": tokens,
    }


def run_dabench(
    *,
    questions_path: Path,
    labels_path: Path,
    tables_dir: Path,
    output_jsonl: Path,
    summary_path: Path | None = None,
    delay_seconds: float = 8.0,
    limit: int | None = None,
    seed: int | None = 42,
    resume: bool = True,
    skip_interpret: bool = True,
    trust_generated_code: bool = False,
    deps: PipelineDeps | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run InfiAgent-DABench with resume-safe JSONL (only non-api_error exported)."""
    items = load_dabench_dataset(questions_path, labels_path, tables_dir)
    if seed is not None:
        items = list(items)
        random.Random(seed).shuffle(items)
    if limit is not None:
        items = items[: max(0, limit)]

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing = latest_records_by_question(output_jsonl) if resume else {}
    done_ids = {qid for qid, rec in existing.items() if rec.get("failure_category") != "api_error"}
    all_records: dict[str, dict[str, Any]] = {qid: rec for qid, rec in existing.items() if qid in done_ids}

    ws_ctx = tempfile.TemporaryDirectory(prefix="nl2py_dabench_") if deps is None else nullcontext(None)
    executed = 0
    stopped_early_reason: str | None = None
    with ws_ctx as ws_tmp:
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

        graph = build_graph(active_deps, checkpointer=False)
        for item in items:
            qid = item["id"]
            if qid in done_ids:
                continue
            if executed > 0 and delay_seconds > 0:
                sleep_fn(delay_seconds)
            executed += 1

            prompt = build_dabench_prompt(item)
            t0 = time.monotonic()
            try:
                result = ask(
                    graph,
                    query=prompt,
                    dataset_path=item["csv_path"],
                    caller_type="llm",
                    compute_diff=False,
                    require_parquet_output=False,
                    skip_interpret=skip_interpret,
                )
            except DailyRateLimitExceeded as exc:
                stopped_early_reason = str(exc)
                break
            except (LLMClientError, Exception) as exc:
                result = {
                    "status": "api_error",
                    "last_error_message": str(exc),
                    "retry_count": 0,
                    "token_usage": {},
                }
            latency = time.monotonic() - t0
            passed, category, preds = score_dabench_case(item["expected"], result)
            usage = result.get("token_usage") or {}
            record = {
                "question_id": qid,
                "level": item.get("level", ""),
                "passed": passed,
                "failure_category": category,
                "status": str(result.get("status", "unknown")),
                "retry_count": int(result.get("retry_count", 0)),
                "latency_seconds": round(latency, 4),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "expected": item["expected"],
                "predicted": preds,
                "error_message": result.get("last_error_message"),
            }
            all_records[qid] = record
            # Only persist non-api_error records so retried API failures never leave duplicate IDs.
            if category != "api_error":
                with output_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")

    summary = summarize_dabench_records(list(all_records.values()))
    if stopped_early_reason is not None:
        summary["stopped_early_reason"] = stopped_early_reason
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run resume-safe InfiAgent-DABench evaluation.")
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--tables-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="JSONL path for non-api_error results.")
    parser.add_argument("--summary", default=None, type=Path, help="Optional JSON summary output path.")
    parser.add_argument("--delay", default=8.0, type=float)
    parser.add_argument("--limit", default=None, type=int)
    parser.add_argument("--seed", default=42, type=int, help="Shuffle seed for balanced partial runs (-1 disables).")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--with-interpret", action="store_true")
    parser.add_argument("--trust-generated-code", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_dabench(
        questions_path=args.questions,
        labels_path=args.labels,
        tables_dir=args.tables_dir,
        output_jsonl=args.output,
        summary_path=args.summary,
        delay_seconds=max(0.0, float(args.delay)),
        limit=args.limit,
        seed=None if args.seed < 0 else args.seed,
        resume=not args.no_resume,
        skip_interpret=not args.with_interpret,
        trust_generated_code=bool(args.trust_generated_code),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
