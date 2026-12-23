Read AGENTS.md completely and treat every rule in it as a hard constraint.
Execute Phase A only:
1. pyproject.toml (Python 3.11+, uv, pydantic>=2, pydantic-settings, langgraph, pandas, numpy, scipy, matplotlib, pyarrow, duckdb, mcp[cli], pytest)
2. core/__init__.py
3. core/contracts.py (ErrorTaxonomy, RETRY_CLASS, RawOutcome, exact 14-step classify(), ExecutionLimits, ExecSuccess/ExecFailure, SandboxCapabilities, SandboxBackend protocol, IntentInterpretation, error_signature())
4. core/config.py (pydantic-settings + OpenAI-compatible LLMClient with 429/5xx backoff & daily RPD cap)
5. core/ast_guard.py (AST import allowlist allowing pandas/numpy/scipy/math/statistics/matplotlib; blocking os/sys/subprocess/socket/pathlib/open/eval/exec/__import__)
6. tests/test_contracts.py and tests/test_ast_guard.py

Run `uv sync` and `uv run pytest -q`. Show the exact output and stop—do NOT start Phase B yet.
