"""Tests for the zero-LLM nl2py CLI, lazy imports, and MCP unified envelope."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from backends.local_proc import LocalProcBackend
from core.engine import SandboxEngine
from src.mcp_server import create_mcp_server
from src.nodes import PipelineDeps

REQUIRED_ENVELOPE_KEYS = {
    "status",
    "error",
    "error_type",
    "truncated",
    "code",
    "stdout",
    "stderr",
    "result",
    "artifacts",
    "tables",
    "clarification",
    "meta",
}


def _make_csv(path: Path) -> Path:
    pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "region": ["North", "South", "North", "East"],
            "revenue": [10.0, 20.0, 30.0, 40.0],
        }
    ).to_csv(path, index=False)
    return path


def test_cli_inspect_data_csv_without_heavy_imports(tmp_path: Path) -> None:
    csv_p = _make_csv(tmp_path / "orders.csv")
    probe_script = (
        "import json, sys\n"
        "from src.cli import main\n"
        f"rc = main(['inspect-data', {str(csv_p)!r}])\n"
        "assert 'langgraph' not in sys.modules, 'langgraph imported!'\n"
        "assert 'duckdb' not in sys.modules, 'duckdb imported!'\n"
        "assert 'mcp' not in sys.modules, 'mcp imported!'\n"
        "sys.exit(rc)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert REQUIRED_ENVELOPE_KEYS.issubset(payload.keys())
    assert payload["status"] == "ok"
    assert payload["result"]["row_count"] == 4
    assert payload["tables"][0]["format"] == "csv"


def test_cli_run_python_stdin_multi_csv_and_policy(tmp_path: Path) -> None:
    csv_a = _make_csv(tmp_path / "orders.csv")
    csv_b = tmp_path / "targets.csv"
    pd.DataFrame({"region": ["North", "South"], "goal": [25.0, 15.0]}).to_csv(csv_b, index=False)

    # Without --allow-local-exec -> POLICY_DENIED (exit code 1)
    denied = subprocess.run(
        [sys.executable, "-m", "src.cli", "run-python", "--data", str(csv_a), "--code", "result = 1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode == 1
    denied_payload = json.loads(denied.stdout)
    assert denied_payload["status"] == "failed"
    assert denied_payload["error_type"] == "POLICY_DENIED"

    # With --allow-local-exec and --code - reading stdin + multi-CSV DATA_FILES
    script = (
        "targets = DATA_FILES['targets']\n"
        "total = float(df['revenue'].sum())\n"
        "goal_sum = float(targets['goal'].sum())\n"
        "result = {'total': total, 'goal_sum': goal_sum}\n"
        "result_df = df.head(2)\n"
    )
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "run-python",
            "--data",
            str(csv_a),
            "--data",
            str(csv_b),
            "--code",
            "-",
            "--allow-local-exec",
            "--max-rows",
            "1",
        ],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert REQUIRED_ENVELOPE_KEYS.issubset(payload.keys())
    assert payload["status"] == "ok"
    assert payload["result"]["value"] == {"total": 100.0, "goal_sum": 40.0}
    assert payload["result"]["result_df"]["truncated"] is True
    assert payload["truncated"] is True
    assert payload["tables"][0]["row_count"] == 2

    # Disallowed import fails with exit code 1 and DISALLOWED_OPERATION
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "run-python",
            "--data",
            str(csv_a),
            "--code",
            "import os\nresult = 1",
            "--allow-local-exec",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    bad_payload = json.loads(bad.stdout)
    assert bad_payload["status"] == "failed"
    assert bad_payload["error_type"] == "DISALLOWED_OPERATION"


def test_mcp_run_python_code_tool_envelope(tmp_path: Path) -> None:
    csv_p = _make_csv(tmp_path / "orders.csv")
    engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
    deps = PipelineDeps(engine=engine, generate_fn=lambda state: "result = 1\n")
    server = create_mcp_server(deps, allowed_data_root=tmp_path)

    res = asyncio.run(
        server.call_tool(
            "run_python_code",
            {"code": "result = float(df['revenue'].mean())\n", "dataset_path": str(csv_p)},
        )
    )
    assert not res.is_error
    payload = res.structured_content or json.loads(res.content[0].text)
    assert REQUIRED_ENVELOPE_KEYS.issubset(payload.keys())
    assert payload["status"] == "ok"
    assert payload["result"] == 25.0
