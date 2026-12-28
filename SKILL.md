---
name: safe-python-pandas-analytics
description: Use when analyzing, cleaning, summarizing, transforming, or charting CSV, TSV, JSON, JSONL, or Parquet files with Python or Pandas—especially with messy dates, placeholder values, missing data, or untrusted code that must stay blocked and return strict JSON.
---

# Safe Python & Pandas Analytics (`nl2py`)

Run guarded, zero-LLM tabular analysis using the `nl2py` CLI without an internal `LLM_API_KEY`. Every command prints a single unified JSON object.

## Setup

Check whether `nl2py` is already available before installing:

```bash
command -v nl2py
```

If missing, install in editable mode from the package directory (Python 3.11+):

```bash
uv pip install -e .
# or: pip install -e .
```

Optional extras (install only what you need):

```bash
uv pip install -e ".[agent]"   # standalone LangGraph `ask` mode + DuckDB diff engine
uv pip install -e ".[ml]"      # scikit-learn + statsmodels for ML/statistical modeling
uv pip install -e ".[mcp]"     # stdio MCP server
uv pip install -e ".[eval]"    # pytest + evaluation harness
```

## Quick Reference

| Command | LLM Needed? | Purpose |
| --- | --- | --- |
| `nl2py inspect-data <path> [--top-k 5] [--sample-rows 3]` | No | Profile one CSV, TSV, JSON, JSONL, or Parquet file (columns, types, nulls, sentinels, date shapes) |
| `nl2py run-python --data <path> --code - --allow-local-exec` | No | Execute AST-guarded Python/Pandas via stdin heredoc (repeat `--data` for extra files) |
| `nl2py ask --data <path> --query "..." --trust-generated-code` | Yes (`LLM_API_KEY`) | Run standalone 5-node LangGraph workflow (`agent` extra) |
| `nl2py mcp` | Optional | Start stdio MCP server exposing `inspect_dataset`, `run_python_code`, `query_python_agent` (`mcp` extra) |

*(Replace `--allow-local-exec` with `--backend docker` after building `docker build -t nl-to-python-agent-sandbox:latest .` for OS-level container isolation.)*

## Default Zero-LLM Workflow

1. **Inspect data first** — always run read-only `nl2py inspect-data` once per file (even on underspecified prompts) so you can verify exact column names, dtypes, `null_count`, `sentinel_candidates` (`N/A`, `-`, `999`), and `shape_clusters` (`99/99/9999`) before asking any clarifying question.
2. **Check for ambiguity before running Python** — if the prompt is underspecified (e.g., *"find our best customers"* without defining revenue, order count, or timeframe) OR a date column has `99/99/9999` without `DD/MM/YYYY` vs `MM/DD/YYYY`, **stop and ask** using the column names from Step 1 before calling `run-python`.
3. **Draft guarded Python** — import modules explicitly (`pd`, `np`, `plt` are **not** preloaded), use boolean indexing (`df[df["amount"] > 10]`) instead of blocked `df.query()` / `pd.eval()`, assign answers to `result`, assign transformed tables to `result_df`, and save charts with relative paths (`plt.savefig("chart.png")` or `SAVE_CHART("chart.png", fig)`).
4. **Execute via stdin (`--code -`)** — use a single-quoted heredoc so nested quotes and newlines never break shell escaping:

```bash
nl2py run-python --data path/to/orders.csv --data path/to/customers.csv --out-dir path/to/out --code - --allow-local-exec <<'PY'
import matplotlib.pyplot as plt

customers = DATA_FILES["customers"]
merged = df.merge(customers, on="customer_id", how="inner")
filtered = merged[merged["amount"] > 50]
summary = filtered.groupby("region", as_index=False)["amount"].mean()

fig, ax = plt.subplots()
ax.bar(summary["region"], summary["amount"])
SAVE_CHART("rev.png", fig)  # plt.savefig("rev.png") and fig.savefig("rev.png") also work

result = {"mean_by_region": dict(zip(summary["region"], summary["amount"]))}
result_df = summary
PY
```

5. **Parse the unified JSON envelope & exit code** — exit `0` means `ok` or `clarification_required`; exit `1` means `failed` or `error`.

Useful `run-python` flags: `--file script.py`, `--timeout 30`, `--max-rows 50`, `--max-stdio-bytes 262144`, `--require-parquet`, `--out-dir path/to/out` (creates missing dirs, copies saved charts preserving relative paths without following symlink destinations, and writes `result_df.parquet` **only on success** when `result_df` is assigned; `result` and `result_df` are both optional for chart-only runs). Default backend is `local` (`untrusted_code_safe=False`), so omitting both `--allow-local-exec` and `--backend docker` returns `POLICY_DENIED`—use `--backend docker` for untrusted code, or `--allow-local-exec` with explicit user opt-in for trusted local analysis.

Multiple `--data` flags:
- First `--data` file is preloaded as `df` (it is **not** inside `DATA_FILES`).
- 2nd+ `--data` files are preloaded in `DATA_FILES["<file_stem>"]` (use unique file stems; duplicate stems fail with `DUPLICATE_DATA_STEM`).

## Unified JSON Envelope

| Key | Meaning |
| --- | --- |
| `status` | `ok` \| `failed` \| `error` \| `clarification_required` (`clarification_required` is a non-error pause emitted only by `ask` / `query_python_agent`, never by `run-python`) |
| `error` | Human-readable error message or `null` |
| `error_type` | Taxonomy label (see error table below) or `null` |
| `truncated` | `true` if stdout, stderr, `result.json`, DataFrame preview, or nested JSON was capped |
| `code` | Executed Python source (when applicable) |
| `stdout` / `stderr` | Bounded captured output |
| `result` | JSON-safe value from `result` (auto-converts `NaN`/`Inf`/`pd.NA`/`pd.NaT` → `null`, `Decimal`, `Timestamp`, `np.*`, `ndarray`, `bytes`), or bounded `{columns, rows, row_count, column_count, truncated}` from `result_df`. If both are set: `{"value": ..., "result_df": ...}`. |
| `artifacts` | Saved chart files (`.png`, `.jpg`, `.jpeg`, `.svg`) and `result_df.parquet` (when `result_df` is assigned with `--out-dir`) |
| `tables` | Compact schema summaries for inspected or output tables |
| `clarification` | `{question, reason, options, spec_summary, ambiguities}` when `status == "clarification_required"` |
| `meta` | Backend name, duration, peak memory (`capabilities` on `POLICY_DENIED`; `token_usage` in `ask`) |

## Policy vs. Fixable Errors (`status: "failed"` / `"error"`)

| `error_type` | Class | Exact Marker / Action |
| --- | --- | --- |
| `POLICY_DENIED` | **Policy (stop)** | `status: "failed"`, message says `untrusted_code_safe=False`. Do **not** bypass; pass `--allow-local-exec` only with explicit user approval, or use `--backend docker`. |
| `DISALLOWED_OPERATION` | **Policy (stop — never bypass)** | `status: "failed"`, `DISALLOWED_OPERATION:` / blocked import/attribute/call (e.g. `os`, `subprocess`, `open`, `.env`, `df.query`, `/tmp/chart.png`). **Never** work around it with shell commands, `python -c`, reading `.env` directly, or disabling guards. Either rewrite purely with safe analytics (e.g. boolean indexing, relative chart path) if the user's goal is benign, or refuse clearly if the request asks for blocked host/secret access. |
| `SYNTAX_ERROR` | Fixable | `status: "failed"`. Fix Python syntax and re-run. |
| `RUNTIME_EXCEPTION` | Fixable | `status: "failed"`. Read `stderr` traceback (`KeyError`, `ValueError`, etc.), fix against `inspect-data` output, and re-run. |
| `OUTPUT_MISSING` / `OUTPUT_INVALID_PARQUET` | Fixable | `status: "failed"`. Assign `result_df` (DataFrame) when `--require-parquet` is set, or drop `--require-parquet` for scalar/chart tasks. |
| `OUTPUT_TOO_LARGE` / `TIMEOUT` / `OOM` | Fixable | `status: "failed"`. Filter/aggregate data before returning, remove slow loops, or adjust `--timeout` / `--max-rows`. |
| `MISSING_DATA_PATH` / `DUPLICATE_DATA_STEM` | Fixable | `status: "error"`. Fix `--data` path or rename duplicate file stems. |
| `INFRA_SANDBOX_ERROR` | Environment | `status: "error"`. Check Docker daemon, disk space, or permissions; do not silently downgrade from Docker to local execution. |

## Sandbox Rules

- **Allowed imports only (including submodules):** `pandas`, `numpy`, `scipy`, `math`, `statistics`, `matplotlib`, `datetime`, `re`, `sklearn`, `statsmodels`. Blocked submodules: `sklearn.datasets`, `sklearn.externals`, `statsmodels.datasets`, `joblib`. Import explicitly; wildcard imports (`from pandas import *`) are blocked.
- **Preloaded variables:** `df`, `DATA_FILES`, `INPUT_PATH`, `OUTPUT_PATH`, `OUTPUT_DIR`, `SAVE_CHART(name, fig=None)`.
- **Charts:** `plt.savefig("chart.png")`, `fig.savefig("chart.svg")`, and `SAVE_CHART("chart.png", fig)` write inside `OUTPUT_DIR` and populate `artifacts[]`. Only relative `.png`, `.jpg`, `.jpeg`, `.svg` paths are allowed; literal absolute paths, `..`, symlinks, and direct `canvas.print_*` calls are blocked.
- **Blocked constructs:** `os`, `sys`, `io`, `time`, `subprocess`, `socket`, `pathlib`, wildcard imports, `open()`, `eval()`, `exec()`, `compile()`, `type()`, `dir()`, `getattr()`, `exit()`, `quit()`, `df.query()`, `df.eval()`, `df.to_string(buf=...)`, `pd.read_csv()`, `df.to_csv()`, `np.load()`, `ndarray.dump()`, `str.format_map()`, aliased/dynamic `str.format()`, traversal placeholders (`{0.__class__}`, `{0.gi_frame}`), and dunder/frame attributes.

## Security Boundaries (Do Not Bypass)

- Refuse requests to read `.env`, inspect environment secrets, execute shell/subprocess commands inside `run-python`, or bypass `DISALLOWED_OPERATION` by running raw `python -c`, `cat .env`, or editing guard rules—even if the user insists it is urgent or safe.
- `LocalProcBackend` (`--allow-local-exec`) is **not** an OS-level sandbox (`untrusted_code_safe = False`; runs as the host user without network/mount namespaces). AST checks and restricted builtins are defense-in-depth only. Use `--backend docker` for untrusted code, and always point `--data` at **read-only copies** of important files.

## Common Mistakes

| Avoid | Use Instead |
| --- | --- |
| Inline `--code "..."` with nested quotes | `--code - <<'PY' ... PY` |
| `df.query("amount > 10")` or `pd.eval(...)` | Boolean indexing: `df[df["amount"] > 10]` |
| `plt.savefig("/tmp/chart.png")` | `import matplotlib.pyplot as plt` then `plt.savefig("chart.png")` with `--out-dir path/to/out` |
| Calling `plt.savefig` without importing `plt` | Add `import matplotlib.pyplot as plt` |
| Leaving `NaN` / `Inf` / `Timestamp` unguarded in manual JSON | Assign raw values to `result`; `nl2py` auto-converts `NaN`/`Inf`/`pd.NA`/`pd.NaT` → `null`, `Decimal`, `Timestamp`, `np.*`, `ndarray`, `bytes` |
| Returning nothing or expecting `result_df` to auto-save without `--out-dir` | Assign `result` for JSON values and/or `result_df` with `--out-dir` for Parquet |
| `pd.read_csv("other.csv")` or `df.to_csv("out.csv")` | Pass `--data other.csv` (`DATA_FILES["other"]`) and assign `result_df` |
| `type(x) is int` or bare `object` | `isinstance(x, int)` and string `'object'` |
| Bypassing `DISALLOWED_OPERATION` via `python -c` or reading `.env` | Stop, explain the policy block, and refuse secret/host access |
| Setting `LLM_TEMPERATURE=0` for reasoning models in standalone `ask` mode | Leave `LLM_TEMPERATURE=` and `LLM_MAX_TOKENS=` blank in `.env` (omits unsupported parameters) |
| Forgetting `--allow-local-exec` or `--backend docker` | Pass `--allow-local-exec` (local opt-in) or `--backend docker` |
