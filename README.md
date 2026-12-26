# nl-to-python-agent

Standalone, dataset-agnostic Python analytics agent with capability-driven sandboxing, host-verified Parquet diffs, and dual-caller human-in-the-loop control.

The sandbox runs plain Python analytics (`pandas`, `numpy`, `scipy`, `math`, `statistics`, `matplotlib`) against Parquet tables without exposing host secrets or overwriting canonical snapshots.

## Why It Exists

Running raw `exec()` on LLM-generated Pandas code fails in two expensive ways:

1. **Unsafe execution** — unconstrained scripts can import `os`/`subprocess`/`socket`, read API keys, mutate files, or hang.
2. **Silent corruption** — scripts exit `0` while dropping rows, failing to deduplicate conflicting keys, coercing `"$45.50"` to `NaN`, or guessing `MM/DD` on `DD/MM` dates.

## Architecture

- **Control plane (`core/`, `src/`):** holds API keys, profiles Parquet files on the host (`core/profiler.py`), enforces static AST policy (`core/ast_guard.py`), orchestrates the 5-node LangGraph workflow (`interpret -> confirm -> generate -> guard -> execute`), diffs staged outputs with DuckDB (`core/diff_engine.py`), and promotes snapshots atomically with SHA-256 verification and SQLite WAL (`core/engine.py`).
- **Execution plane (`backends/`):** receives zero secrets and a read-only copy of the input Parquet file. Backends run canary probes at init to report `SandboxCapabilities` and compute `untrusted_code_safe`:
  - `LocalProcBackend` — subprocess isolation with read-only copy, minimal env, process-group kill, and `psutil` RSS watchdog (`untrusted_code_safe = False`; requires explicit opt-in).
  - `DockerBackend` — hardened container (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, cgroup memory/PID caps, non-root `65534:65534`).
- **Dual-caller contract:** `caller_type="human"` pauses via LangGraph `interrupt()` with a spec card when a request is ambiguous; `caller_type="llm"` (including the MCP server `src/mcp_server.py`) returns a structured `ClarificationRequired` immediately.

## Quickstart

```bash
uv sync
cp .env.example .env   # add your OpenAI-compatible LLM credentials
uv run pytest -q
```

### Optional Docker Sandbox Image

```bash
docker build -t nl-to-python-agent-sandbox:latest .
```

### MCP Server (stdio)

Exposes `inspect_dataset` and `query_python_agent` (confined to `MCP_ALLOWED_DATA_ROOT`, defaulting to the current working directory):

```bash
uv run python -m src.mcp_server
```

## Offline 90-Task Benchmark (`evals/`)

- `evals/corrupt.py` generates deterministic clean/corrupted Parquet pairs (`orders`, `events`, `measurements` across seeds `42, 101, 2026`) with ambiguous slash dates, sentinels, mixed currency strings, conflicting duplicate keys, whitespace/case drift, and NULL-heavy join traps.
- `evals/questions.json` holds 90 contract-scored tasks (`30 dev` / `60 test`: `36 transform`, `30 flag`, `24 ask_clarification`, evenly balanced across `easy` / `medium` / `hard` — 30 each).
- `evals/scorer.py` scores output contracts, flags silent failures, and computes Wilson 95% confidence intervals.

```bash
uv run python -m evals.corrupt --dataset all --output-dir evals/data
uv run python -m evals.run_ablation \
  --data-dir evals/data \
  --questions evals/questions.json \
  --split dev \
  --delay 7.5 \
  --output evals/results/dev_run.json \
  --trust-generated-code
```

No live LLM benchmark scores are committed in this repository; run `evals.run_ablation` with your own API key to generate reports under `evals/results/`.

## Honest Limits

- `LocalProcBackend` is not an OS sandbox (`untrusted_code_safe = False`; runs as host UID without network/mount namespaces).
- `DockerBackend` requires a running Docker daemon (not available by default on Google Colab).
- Static AST checks are defense-in-depth, not isolation; runtime watchdogs and containers enforce CPU/memory bounds.
- `evals/` does not bundle precomputed golden outputs; `numeric_tolerances` run only when a caller passes an expected-output `reference_path` to `score_case()`.

## License

MIT — see [LICENSE](LICENSE).
