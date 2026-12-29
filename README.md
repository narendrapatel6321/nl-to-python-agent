# nl-to-python-agent

Dataset-agnostic Python & Pandas analytics CLI, MCP server, and LangGraph agent with capability-driven sandboxing, multi-format tabular support (`CSV`, `TSV`, `JSON`, `JSONL`, `Parquet`), and a unified JSON contract.

Zero-LLM CLI commands (`nl2py inspect-data`, `nl2py run-python`) work out of the box without any `LLM_API_KEY` and do not import `langgraph`, `duckdb`, or `mcp`.

## Why It Exists

Running raw `exec()` on generated Pandas code fails in two expensive ways:

1. **Unsafe execution** — unconstrained scripts can import `os`/`subprocess`/`socket`, leak API keys, write arbitrary files, flood stdout, or hang.
2. **Silent corruption** — scripts exit `0` while dropping rows, failing to deduplicate conflicting keys, coercing `"$45.50"` to `NaN`, or guessing `MM/DD` on `DD/MM` dates.

## Architecture

![Architecture](architecture.svg)

- **Zero-LLM CLI (`src/cli.py`):** exposes `nl2py inspect-data` and `nl2py run-python --code -` (stdin), returning the unified JSON envelope (`status`: `ok | failed | error | clarification_required`, exit code `0` for `ok`/`clarification_required` and `1` for `failed`/`error`).
- **Defense-in-depth guardrails (`core/ast_guard.py`, `backends/runner.py`):** strict import allowlist (`pandas`, `numpy`, `scipy`, `math`, `statistics`, `matplotlib`, `datetime`, `re`, `sklearn`, `statsmodels`, with `sklearn.datasets`/`externals`, `statsmodels.datasets`, and `joblib` blocked), blocked reflection/`str.format`/filesystem methods, restricted runtime `__builtins__` + import hook, and `OUTPUT_DIR`-confined `savefig` wrappers (preserving `io.BytesIO`).
- **Execution plane (`backends/`):** secret-free subprocess/container isolation, bounded stdout/stderr streaming (`truncated=true` when capped), POSIX `RLIMIT_CORE=0` / `RLIMIT_FSIZE`, process-group kill, `psutil` RSS watchdog, and canary-probed `SandboxCapabilities`:
  - `LocalProcBackend` — copy isolation, read-only input, SHA-256 immutability check (`untrusted_code_safe = False`; requires `--allow-local-exec` / `TRUST_GENERATED_CODE=true`).
  - `DockerBackend` — hardened container (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, cgroup memory/PID caps, non-root `65534:65534`).
- **Control plane (`core/`, `src/`):** multi-format safe `O_NOFOLLOW` loader (`core/data_loader.py`), host-side profiler (`core/profiler.py`), DuckDB Parquet diff engine (`core/diff_engine.py`), SQLite WAL snapshot ledger (`core/engine.py`), bounded LRU `BoundedMemorySaver` checkpointer (`src/graph.py`), and dual-caller HITL (`caller_type="human"` pauses via `interrupt()`; `caller_type="llm"` returns structured `clarification_required`).

## Installation

```bash
# Lean zero-LLM CLI core
uv sync

# Optional extras:
#   uv sync --extra agent   # LangGraph + DuckDB diff engine
#   uv sync --extra ml      # scikit-learn + statsmodels for ML/stats analysis
#   uv sync --extra mcp     # Stdio MCP server (pins cryptography<49 on Intel macOS)
#   uv sync --extra eval    # Evaluation & test suite
```

## Quickstart (Zero-LLM CLI)

```bash
# 1. Inspect any CSV, TSV, JSON, JSONL, or Parquet file
uv run nl2py inspect-data data/orders.csv --top-k 5 --sample-rows 3

# 2. Run guarded Python/Pandas code via stdin
uv run nl2py run-python --data data/orders.csv --code - --allow-local-exec <<'PY'
result = {
    "rows": len(df),
    "columns": list(df.columns),
}
result_df = df.head(10)
PY

# 3. Optional Docker isolation
docker build -t nl-to-python-agent-sandbox:latest .
uv run nl2py run-python --data data/orders.csv --code - --backend docker <<'PY'
result = float(df["amount"].sum())
PY
```

## Unified JSON Envelope

All CLI (`nl2py`), graph, and MCP calls emit:

```json
{
  "status": "ok",
  "error": null,
  "error_type": null,
  "truncated": false,
  "code": "...",
  "stdout": "",
  "stderr": "",
  "result": {},
  "artifacts": [],
  "tables": [],
  "clarification": null,
  "meta": {}
}
```

## Optional LLM & MCP Modes

Copy `.env.example` to `.env` (leave `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` blank for reasoning models):

```bash
cp .env.example .env

# Standalone LLM workflow
uv run nl2py ask --data data/orders.csv --query "Compute mean revenue by region" --trust-generated-code

# Stdio MCP server (inspect_dataset, run_python_code, query_python_agent)
uv run nl2py mcp

# Zero-LLM MCP server mode (skips .env, hides query_python_agent, separate RO/RW roots)
MCP_ALLOWED_DATA_ROOT=/path/to/ro \
MCP_ALLOWED_OUTPUT_ROOT=/path/to/artifacts \
SANDBOX_BACKEND=local \
uv run python -m src.mcp_server --no-llm
```

## Benchmarks (`evals/`)

### 1. Synthetic 90-Task Messy-Data Suite (`evals/corrupt.py`, `evals/questions.json`)

Deterministic clean/corrupted Parquet pairs (`orders`, `events`, `measurements` across seeds `42, 101, 2026`): `30 dev` / `60 test` (`36 transform`, `30 flag`, `24 ask_clarification`, evenly balanced `easy`/`medium`/`hard`).

Evaluated on the **frozen 60-task `test` split** (`gemini-3.5-flash-lite`, `--delay 7.5`):

| Split | Cases | `pass@1` | 95% Wilson CI | `success@3` | Silent Failure | Mean Latency | Total Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dev` *(tuned)* | 30 | **96.7%** (29/30) | — | 96.7% | **3.3%** (1/30) | 4.81s | 77,120 |
| **`test` *(frozen)*** | **60** | **86.7%** (52/60) | **75.8%–93.1%** | **86.7%** | **6.7%** (4/60) | **5.29s** | **153,810** |

- **By bucket (`test`):** `transform` **95.8%** (23/24) · `ask_clarification` **87.5%** (14/16) · `flag` **75.0%** (15/20).
- **By difficulty (`test`):** `easy` **95.0%** (19/20) · `medium` **90.0%** (18/20) · `hard` **75.0%** (15/20).

### 2. InfiAgent-DABench (`evals/dabench.py`)

Evaluated on the full **257-question InfiAgent-DABench** dataset (`gemini-3.5-flash-lite`, `--delay 7.5`, strict 6-library baseline allowlist prior to adding optional `sklearn`/`statsmodels`/`re`/`datetime`):

| Questions | Correct | `exec_accuracy` | 95% Wilson CI | Guard-Admitted Accuracy | Error Rate (`disallowed_operation`) | `wrong_answer` | Repair Recovery | Mean Latency | Total Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **257** *(0 API errors)* | **210** | **81.7%** (210/257) | **76.5%–86.0%** | **90.1%** (210/233) | **9.3%** (24/257) | **8.9%** (23/257) | **100.0%** (4/4) | **3.85s** | **1,020,565** |

- **Zero runtime/format failures:** `0` syntax errors, `0` runtime exceptions, `0` timeouts, `0` missing answers, `0` API errors.
- **Breakdown of the 24 `disallowed_operation` blocks:** `17` `sklearn` ML tasks, `3` bare `object` dtype refs (`astype(object)` / `select_dtypes(include=object)`), `1` `statsmodels.api`, `1` `re` + `datetime`, `1` `.to_csv()`, `1` `time`.
- **Follow-up update:** `datetime`, `re`, `sklearn`, and `statsmodels` (blocking `datasets`, `externals`, `joblib`, `get_rdataset`) are now allowed with `scikit-learn`/`statsmodels` under the optional `ml` extra, and `_llm_generate` explicitly instructs using `'object'` string. *(Re-run of the 24 previously blocked cases pending — numbers above reflect the unmodified strict 6-library run.)*

Resume-safe JSONL harness with `--delay`, optional `--with-interpret`, `@key[value]` + structured `result` extraction, Wilson 95% CI, error rate, repair recovery rate, and failure-category breakdown:

```bash
uv run python -m evals.dabench \
  --questions evals/data/dabench/da-dev-questions.jsonl \
  --labels evals/data/dabench/da-dev-labels.jsonl \
  --tables-dir evals/data/dabench/da-dev-tables \
  --output evals/results/dabench.jsonl \
  --summary evals/results/dabench_summary.json \
  --delay 7.5 \
  --trust-generated-code
```

## Honest Limits

- `LocalProcBackend` is not an OS sandbox (`untrusted_code_safe = False`; runs as host UID without network/mount namespaces).
- `DockerBackend` requires a running Docker daemon.
- Static AST checks and restricted builtins are defense-in-depth, not isolation; containers enforce hard cgroup CPU/memory/PID/filesystem bounds.
- InfiAgent-DABench numbers above were measured on the strict 6-library allowlist; the optional `ml` extra (`scikit-learn`, `statsmodels`) is not yet re-benchmarked on the 24 previously blocked tasks.

## Orchestrator Integration

Part of a three-repo suite alongside [`nl-to-sql-agent`](https://github.com/narendrapatel6321/nl-to-sql-agent) (read-only SQL) and [`data-analyst-agent`](https://github.com/narendrapatel6321/data-analyst-agent) (multi-step async LangGraph orchestrator). In `--no-llm` MCP mode, `run_python_code` supports multi-file `dataset_paths` (case-insensitive unique stems), persistent `output_dir` artifacts copied with `O_NOFOLLOW | O_EXCL` under a separate `MCP_ALLOWED_OUTPUT_ROOT`, and strict fail-closed `SANDBOX_BACKEND=local|docker` selection.

## Repository

`https://github.com/narendrapatel6321/nl-to-python-agent`

## License

MIT — see [LICENSE](LICENSE).
