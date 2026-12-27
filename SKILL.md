---
name: safe-python-pandas-analytics
description: Use when inspecting, cleaning, summarizing, transforming, or charting CSV, TSV, JSON, JSONL, or Parquet files with Python or Pandas where untrusted code must be blocked and outputs returned as strict JSON.
---

# Safe Python & Pandas Analytics (`nl2py`)

Use the `nl2py` zero-LLM CLI to inspect tabular data and run guarded Python/Pandas code without an internal `LLM_API_KEY`. Every command prints a single unified JSON object.

## Core Workflow

1. **Inspect before coding** — run `nl2py inspect-data` once per file to verify column names, dtypes, `null_count`, `sentinel_candidates` (`N/A`, `-`, `999`), and `shape_clusters` (watch for `99/99/9999`).
2. **Ask on real ambiguity** — if a date column shows `99/99/9999` and the user did not specify `DD/MM/YYYY` vs `MM/DD/YYYY`, stop and ask before parsing.
3. **Run guarded Python via stdin** — prefer `--code -` with a heredoc (`<<'PY' ... PY`) so quotes and newlines never break shell escaping.
4. **Check `status` and `error_type`** — exit code `0` means `ok` or `clarification_required`; exit code `1` means `failed` or `error`.

## Commands

### Inspect dataset (zero LLM, one file per call)

```bash
nl2py inspect-data path/to/data.csv --top-k 5 --sample-rows 3
```

Supports `.csv`, `.tsv`, `.json`, `.jsonl`, and `.parquet`. Key fields inside `result`: `row_count`, `column_count`, `columns[]` (`name`, `arrow_type`, `null_count`, `distinct_estimate`, `top_k_values`, `sentinel_candidates`, `shape_clusters`), `sample_header_delimited`, and `sample_rows_delimited`.

### Run Python / Pandas code (zero LLM)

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

Useful flags:
- `--file script.py` — read code from a file instead of `--code -` / inline `--code "..."`.
- `--timeout 30` — wall-clock execution timeout in seconds (default `30`).
- `--max-rows 50` — maximum preview rows serialized in JSON output (default `50`).
- `--max-stdio-bytes 262144` — cap captured stdout/stderr bytes (default 256 KB).
- `--require-parquet` — fail if no `result_df` Parquet output is produced.
- `--out-dir path/to/out` — copies saved charts preserving relative paths and writes `path/to/out/result_df.parquet` **only on success** when `result_df` is assigned. (Omit `result_df` if you only want charts copied.)
- `--allow-local-exec` — explicit opt-in for `LocalProcBackend` (omitting it returns exit `1`, `status: "failed"`, `error_type: "POLICY_DENIED"`).
- `--backend docker` — run inside the hardened container image instead (`docker build -t nl-to-python-agent-sandbox:latest .`); input `--data` files are auto-mounted read-only inside the container.

Multiple input files (repeated `--data` flags):
- The **first** `--data` file is preloaded as `df` (it is **not** placed in `DATA_FILES`).
- The **2nd+** `--data` files are preloaded in `DATA_FILES["<file_stem>"]` — use distinct file stems to avoid key collisions.

## Unified JSON Envelope

Every CLI and MCP call returns these keys:

| Key | Meaning |
| --- | --- |
| `status` | `ok` \| `failed` \| `error` \| `clarification_required` (`clarification_required` is a non-error pause emitted only by `nl2py ask` / `query_python_agent`, never by `run-python`) |
| `error` | Human-readable error message or `null` |
| `error_type` | Taxonomy label (`DISALLOWED_OPERATION`, `SYNTAX_ERROR`, `RUNTIME_EXCEPTION`, `TIMEOUT`, `OOM`, `CANCELLED`, `OUTPUT_MISSING`, `OUTPUT_TOO_LARGE`, `OUTPUT_INVALID_PARQUET`, `POLICY_DENIED`, `INFRA_SANDBOX_ERROR`, `MISSING_DATA_PATH`, `DUPLICATE_DATA_STEM`) or `null` |
| `truncated` | `true` if stdout, stderr, `result.json`, DataFrame preview, or nested JSON was capped |
| `code` | Executed Python source (when applicable) |
| `stdout` / `stderr` | Bounded captured output |
| `result` | JSON-safe value from `result` (auto-converts `NaN`/`Inf`/`pd.NA`/`pd.NaT` → `null`, `Decimal`, `Timestamp`, `np.*`, `ndarray`, `bytes`), or bounded `{columns, rows, row_count, column_count, truncated}` from `result_df`. If both are set, returns `{"value": ..., "result_df": ...}`. |
| `artifacts` | Saved chart files (`.png`, `.jpg`, `.jpeg`, `.svg`) and `result_df.parquet` (when `result_df` is assigned with `--out-dir`) |
| `tables` | Compact schema summaries for inspected or output tables |
| `clarification` | `{question, reason, options, spec_summary, ambiguities}` when `status == "clarification_required"` (ask the user before re-running) |
| `meta` | Backend name, duration, peak memory (plus `capabilities` on `POLICY_DENIED`, and `token_usage` in `ask`) |

## Sandbox Rules (Important)

- **Allowed imports only (including submodules):** `pandas`, `numpy`, `scipy`, `math`, `statistics`, `matplotlib`, `datetime`, `re`, `sklearn`, `statsmodels` (e.g. `import matplotlib.pyplot as plt`, `from scipy import stats`; `sklearn.datasets`/`externals`, `statsmodels.datasets`, and `joblib` are blocked). `pd`, `np`, and `plt` are **not** preloaded — import them explicitly. Wildcard imports (`from pandas import *`) are blocked.
- **Preloaded variables:** `df` (first `--data` file), `DATA_FILES` (dict of 2nd+ `--data` files by stem), `INPUT_PATH`, `OUTPUT_PATH`, `OUTPUT_DIR`, `SAVE_CHART(name, fig=None)`.
- **Outputs:** assign answers to `result` and transformed DataFrames to `result_df`.
- **Charts:** `plt.savefig("chart.png")`, `fig.savefig("chart.svg")`, and `SAVE_CHART("chart.png", fig)` all write inside `OUTPUT_DIR` and automatically populate `artifacts[]`. Only relative `.png`, `.jpg`, `.jpeg`, and `.svg` paths are allowed (literal absolute paths, `..`, symlinks, and direct `canvas.print_*` calls are blocked).
- **Blocked constructs:** `os`, `sys`, `io`, `subprocess`, `socket`, `pathlib`, wildcard imports, `open()`, `eval()`, `exec()`, `compile()`, `type()`, `dir()`, `getattr()`, `exit()`, `quit()`, `df.query()`, `df.eval()`, `df.to_string(buf=...)`, `pd.read_csv()`, `df.to_csv()`, `np.load()`, `ndarray.dump()`, `str.format_map()`, aliased/dynamic `str.format()`, traversal placeholders like `{0.__class__}` / `{0.gi_frame}`, and dunder/frame attributes.

## Common Mistakes

| Avoid | Use Instead |
| --- | --- |
| `df.query("amount > 10")` | `df[df["amount"] > 10]` |
| `type(x) is int` | `isinstance(x, int)` |
| `pd.read_csv("other.csv")` | Pass `--data other.csv` then read `DATA_FILES["other"]` |
| `df.to_csv("out.csv")` | Assign `result_df = df` (add `--out-dir` to save Parquet) |
| `plt.savefig("/tmp/chart.png")` | `import matplotlib.pyplot as plt` then `plt.savefig("chart.png")` with `--out-dir /tmp` |
| Calling `plt.savefig` without importing `plt` | Add `import matplotlib.pyplot as plt` |
| Inline `--code "..."` with nested quotes | `--code - <<'PY' ... PY` |
| `tmpl.format(x)` where `tmpl` is a variable | `f"{x:.2f}"` |
| Forgetting `--allow-local-exec` or `--backend docker` | Pass `--allow-local-exec` (local opt-in) or `--backend docker` |

## Honest Security Note

`LocalProcBackend` (`--allow-local-exec`) runs as the host user (`untrusted_code_safe = False`); AST checks and restricted builtins are defense-in-depth, not OS isolation. Use `--backend docker` for untrusted code.

## Optional Standalone Modes

- `nl2py ask --data file.csv --query "..." --trust-generated-code` — runs the full LangGraph pipeline (requires `LLM_API_KEY` and optional `agent` extra).
- `nl2py mcp` — starts the stdio MCP server exposing `inspect_dataset`, `run_python_code`, and `query_python_agent` (requires optional `mcp` extra).
