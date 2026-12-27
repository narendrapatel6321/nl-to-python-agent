"""Zero-LLM default CLI (`nl2py`) emitting the unified JSON envelope.

Subcommands:
- `inspect-data <path>`: profile CSV/TSV/JSON/JSONL/Parquet without any LLM key.
- `run-python --data <path> --code - | --code "..." | --file script.py`: run guarded Python code
  in LocalProcBackend or DockerBackend without any LLM key.
- `ask --data <path> --query "..."`: optional standalone LLM-powered LangGraph mode.
- `mcp`: optional stdio MCP server launcher.

Zero-LLM subcommands (`inspect-data`, `run-python`) never import langgraph, duckdb, or mcp.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backends.local_proc import LocalProcBackend
from core.ast_guard import check_code
from core.contracts import ExecutionLimits, classify
from core.data_loader import detect_format, table_summary_from_df
from core.envelope import DEFAULT_MAX_ROWS, envelope_exit_code, make_envelope
from core.profiler import profile_dataset


def _emit(envelope: dict[str, Any]) -> int:
    print(json.dumps(envelope, indent=2, allow_nan=False))
    return envelope_exit_code(envelope)


def _read_code_arg(code_arg: str | None, file_arg: Path | None) -> str:
    if code_arg is not None and file_arg is not None:
        raise ValueError("Pass either --code or --file, not both.")
    if code_arg is not None:
        if code_arg == "-":
            return sys.stdin.read()
        return code_arg
    if file_arg is not None:
        return file_arg.read_text(encoding="utf-8")
    raise ValueError("Provide --code (use '-' to read stdin) or --file.")


def _cmd_inspect_data(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        fmt = detect_format(path)
        profile = profile_dataset(
            path,
            top_k=max(1, min(50, int(args.top_k))),
            sample_rows=max(0, min(20, int(args.sample_rows))),
        )
    except Exception as exc:
        return _emit(
            make_envelope(
                "error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
        )

    tables = [
        {
            "name": path.stem,
            "path": str(path.resolve()),
            "format": fmt,
            "row_count": profile.row_count,
            "column_count": profile.column_count,
            "columns": [
                {
                    "name": c.name,
                    "dtype": c.arrow_type,
                    "null_count": c.null_count,
                    "distinct_estimate": c.distinct_estimate,
                }
                for c in profile.columns
            ],
        }
    ]
    return _emit(
        make_envelope(
            "ok",
            result=profile.model_dump(),
            tables=tables,
            meta={"format": fmt, "path": str(path.resolve())},
        )
    )


def _cmd_run_python(args: argparse.Namespace) -> int:
    try:
        code = _read_code_arg(args.code, args.file)
    except Exception as exc:
        return _emit(make_envelope("error", error=str(exc), error_type=type(exc).__name__))

    data_paths = [Path(p) for p in (args.data or [])]
    if not data_paths:
        return _emit(
            make_envelope(
                "error",
                error="At least one --data path is required.",
                error_type="MISSING_DATA_PATH",
            )
        )

    primary_path = data_paths[0]
    try:
        detect_format(primary_path)
        for extra in data_paths[1:]:
            detect_format(extra)
    except Exception as exc:
        return _emit(make_envelope("error", error=str(exc), error_type=type(exc).__name__))

    extra_inputs: dict[str, Path] = {}
    for extra in data_paths[1:]:
        stem = extra.stem
        if stem == primary_path.stem or stem in extra_inputs:
            return _emit(
                make_envelope(
                    "error",
                    error=f"Duplicate dataset stem '{stem}' across --data flags. Rename files to use unique stems.",
                    error_type="DUPLICATE_DATA_STEM",
                )
            )
        extra_inputs[stem] = extra.resolve()

    guard = check_code(code)
    if not guard.allowed:
        err_type = "SYNTAX_ERROR" if guard.syntax_error else "DISALLOWED_OPERATION"
        msg = "; ".join(v.message for v in guard.violations)
        return _emit(
            make_envelope(
                "failed",
                error=msg,
                error_type=err_type,
                code=code,
                stderr=msg,
                meta={"violations": [v.model_dump() for v in guard.violations]},
            )
        )

    if args.backend == "docker":
        from backends.docker_backend import DockerBackend

        backend: Any = DockerBackend()
    else:
        backend = LocalProcBackend()

    limits = ExecutionLimits(
        timeout_seconds=max(1.0, float(args.timeout)),
        max_stdio_bytes=max(1024, int(args.max_stdio_bytes)),
    )
    caps = backend.probe()
    if not caps.untrusted_code_safe and not args.allow_local_exec:
        return _emit(
            make_envelope(
                "failed",
                error=(
                    f"Backend '{backend.name}' is not an OS-isolated sandbox "
                    "(untrusted_code_safe=False). Pass --allow-local-exec to opt in or use --backend docker."
                ),
                error_type="POLICY_DENIED",
                code=code,
                meta={"capabilities": caps.model_dump()},
            )
        )

    keep_artifacts_dir = Path(args.out_dir).resolve() if args.out_dir else None
    with tempfile.TemporaryDirectory(prefix="nl2py_cli_") as tmp_dir:
        job_dir = Path(tmp_dir) / "job"
        raw = backend.execute(
            code,
            primary_path.resolve(),
            job_dir,
            limits,
            require_parquet_output=bool(args.require_parquet),
            extra_inputs=extra_inputs or None,
        )
        err_type_enum, err_msg = classify(raw, limits)

        artifacts_out: list[str] = []
        result_payload: Any = raw.scalar_result
        tables_out: list[dict[str, Any]] = []
        max_rows = max(0, int(args.max_rows))

        if err_type_enum is None:
            if keep_artifacts_dir is not None:
                keep_artifacts_dir.mkdir(parents=True, exist_ok=True)
                out_root = Path(raw.out_path).parent if raw.out_path else (job_dir / "out")
                for src_art in raw.artifacts:
                    sp = Path(src_art)
                    if not (sp.exists() and sp.is_file() and not sp.is_symlink()):
                        continue
                    try:
                        rel = sp.resolve().relative_to(out_root.resolve())
                    except ValueError:
                        rel = Path(sp.name)
                    dst = keep_artifacts_dir / rel
                    if os.path.islink(dst):
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sp, dst)
                    artifacts_out.append(str(dst))

            if raw.out_path and Path(raw.out_path).exists() and raw.parquet_footer_valid:
                import pandas as pd

                out_df = pd.read_parquet(raw.out_path)
                tables_out.append(table_summary_from_df(out_df, name="result_df", path=None))
                if keep_artifacts_dir is not None:
                    dst_pq = keep_artifacts_dir / "result_df.parquet"
                    if dst_pq.exists() and str(dst_pq) in artifacts_out:
                        dst_pq = keep_artifacts_dir / "_result_df.parquet"
                    if not os.path.islink(dst_pq):
                        shutil.copy2(raw.out_path, dst_pq)
                        artifacts_out.append(str(dst_pq))
                if result_payload is None:
                    result_payload = out_df
                else:
                    result_payload = {"value": result_payload, "result_df": out_df}

        if err_type_enum is not None:
            status = "error" if err_type_enum.value == "INFRA_SANDBOX_ERROR" else "failed"
            return _emit(
                make_envelope(
                    status,
                    error=err_msg,
                    error_type=err_type_enum.value,
                    truncated=bool(raw.stdout_truncated or raw.stderr_truncated or raw.result_truncated),
                    code=code,
                    stdout=raw.stdout,
                    stderr=raw.stderr,
                    artifacts=artifacts_out,
                    tables=tables_out,
                    meta={
                        "backend": backend.name,
                        "duration_seconds": round(raw.duration_seconds, 4),
                        "peak_memory_bytes": raw.peak_memory_bytes,
                    },
                    max_rows=max_rows,
                )
            )

        return _emit(
            make_envelope(
                "ok",
                truncated=bool(raw.stdout_truncated or raw.stderr_truncated or raw.result_truncated),
                code=code,
                stdout=raw.stdout,
                stderr=raw.stderr,
                result=result_payload,
                artifacts=artifacts_out,
                tables=tables_out,
                meta={
                    "backend": backend.name,
                    "duration_seconds": round(raw.duration_seconds, 4),
                    "peak_memory_bytes": raw.peak_memory_bytes,
                    "extra_tables": sorted(extra_inputs.keys()),
                },
                max_rows=max_rows,
            )
        )


def _cmd_ask(args: argparse.Namespace) -> int:
    try:
        data_path = Path(args.data)
        detect_format(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        from core.config import LLMClient, get_settings
        from core.engine import SandboxEngine
        from core.envelope import graph_result_to_envelope
        from src.graph import ask, build_graph
        from src.nodes import PipelineDeps

        settings = get_settings()
        with tempfile.TemporaryDirectory(prefix="nl2py_ask_") as ws_dir:
            engine = SandboxEngine(
                LocalProcBackend(),
                Path(ws_dir),
                trust_generated_code=bool(args.trust_generated_code or settings.trust_generated_code),
            )
            deps = PipelineDeps(engine=engine, llm_client=LLMClient(settings))
            graph = build_graph(deps, checkpointer=False)
            state = ask(
                graph,
                query=args.query,
                dataset_path=str(data_path.resolve()),
                caller_type="llm",
                max_retries=min(max(0, int(args.max_retries)), 3),
                compute_diff=not args.no_diff,
                require_parquet_output=bool(args.require_parquet),
                skip_interpret=bool(args.skip_interpret),
            )
            # Materialize staged_path preview before temp workspace is deleted.
            staged = state.get("staged_path")
            if staged and Path(str(staged)).exists() and state.get("scalar_result") is None and state.get("diff_report") is None:
                import pandas as pd

                out_df = pd.read_parquet(staged)
                state["scalar_result"] = out_df
                state["tables"] = list(state.get("tables") or []) + [table_summary_from_df(out_df, name="result_df")]
            state["artifacts"] = []
            if staged:
                state["staged_path"] = None
        return _emit(graph_result_to_envelope(state, max_rows=max(0, int(args.max_rows))))
    except Exception as exc:
        return _emit(make_envelope("error", error=str(exc), error_type=type(exc).__name__))


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from src.mcp_server import main as mcp_main

    mcp_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nl2py",
        description="Safe Python/Pandas analytics CLI with unified JSON output.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-data", help="Profile a CSV/TSV/JSON/JSONL/Parquet file (zero LLM).")
    p_inspect.add_argument("path", help="Path to data file.")
    p_inspect.add_argument("--top-k", type=int, default=5)
    p_inspect.add_argument("--sample-rows", type=int, default=3)
    p_inspect.set_defaults(func=_cmd_inspect_data)

    p_run = sub.add_parser("run-python", help="Run AST-guarded Python/Pandas code (zero LLM).")
    p_run.add_argument("--data", action="append", required=True, help="Input data file (repeatable for DATA_FILES).")
    p_run.add_argument("--code", default=None, help="Inline Python code or '-' to read stdin.")
    p_run.add_argument("--file", type=Path, default=None, help="Path to Python script file.")
    p_run.add_argument("--out-dir", default=None, help="Optional directory to persist saved charts/parquet outputs.")
    p_run.add_argument("--backend", choices=["local", "docker"], default="local")
    p_run.add_argument("--timeout", type=float, default=30.0)
    p_run.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    p_run.add_argument("--max-stdio-bytes", type=int, default=256 * 1024)
    p_run.add_argument("--require-parquet", action="store_true")
    p_run.add_argument("--allow-local-exec", action="store_true", help="Explicit opt-in for LocalProcBackend.")
    p_run.set_defaults(func=_cmd_run_python)

    p_ask = sub.add_parser("ask", help="Run standalone LLM-powered analytics workflow (requires LLM_API_KEY).")
    p_ask.add_argument("--data", required=True)
    p_ask.add_argument("--query", required=True)
    p_ask.add_argument("--max-retries", type=int, default=3)
    p_ask.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    p_ask.add_argument("--trust-generated-code", action="store_true")
    p_ask.add_argument("--no-diff", action="store_true")
    p_ask.add_argument("--require-parquet", action="store_true")
    p_ask.add_argument("--skip-interpret", action="store_true")
    p_ask.set_defaults(func=_cmd_ask)

    p_mcp = sub.add_parser("mcp", help="Start optional stdio MCP server.")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
