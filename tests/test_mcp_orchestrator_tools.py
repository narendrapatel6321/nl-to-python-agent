"""Tests for Repo 2 zero-LLM MCP mode, separate RO/RW roots, multi-file inputs, and strict backend selection."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import ValidationError

import src.mcp_server as mcp_server
from backends.docker_backend import DockerBackend
from backends.local_proc import LocalProcBackend
from core.config import Settings, load_settings
from core.contracts import ExecutionLimits
from core.engine import SandboxEngine
from src.mcp_server import create_mcp_server
from src.nodes import PipelineDeps


def _call_tool_payload(server: Any, tool_name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    try:
        res = asyncio.run(server.call_tool(tool_name, arguments))
    except Exception as exc:
        return True, {"raw_error": str(exc)}
    if res.is_error:
        text = res.content[0].text if res.content else ""
        return True, {"raw_error": text}
    payload = res.structured_content or json.loads(res.content[0].text)
    return False, payload


def _make_csv(path: Path, rows: dict[str, list[Any]] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = rows or {"id": [1, 2, 3], "region": ["North", "South", "East"], "revenue": [10.0, 20.0, 30.0]}
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _make_parquet(path: Path, rows: dict[str, list[Any]] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = rows or {"id": [1, 2], "target": [15.0, 25.0]}
    pd.DataFrame(data).to_parquet(path, index=False)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_no_llm_mode_skips_env_and_hides_query_python_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "LLM_API_KEY=secret-from-dotenv\nLLM_API_KEY_2=secret-2-from-dotenv\nLLM_API_KEYS=pool-secret\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY_2", raising=False)
    monkeypatch.delenv("LLM_API_KEYS", raising=False)
    monkeypatch.delenv("MCP_DISABLE_LLM", raising=False)

    settings_no_env = load_settings(load_env_file=False)
    assert settings_no_env.llm_api_key.get_secret_value() == ""
    assert settings_no_env.llm_api_key_2.get_secret_value() == ""
    assert settings_no_env.llm_api_keys.get_secret_value() == ""
    assert settings_no_env.resolved_api_keys() == []

    # Even if env vars are present in process env, --no-llm server hides query_python_agent and blanks secrets.
    monkeypatch.setenv("LLM_API_KEY", "process-env-secret")
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )
    tool_names = {t.name for t in asyncio.run(server.list_tools())}
    assert "inspect_dataset" in tool_names
    assert "run_python_code" in tool_names
    assert "query_python_agent" not in tool_names

    # Env var MCP_DISABLE_LLM=true also activates zero-LLM mode.
    monkeypatch.setenv("MCP_DISABLE_LLM", "true")
    server_env = create_mcp_server(allowed_data_root=data_root, allowed_output_root=output_root)
    tool_names_env = {t.name for t in asyncio.run(server_env.list_tools())}
    assert "inspect_dataset" in tool_names_env
    assert "run_python_code" in tool_names_env
    assert "query_python_agent" not in tool_names_env

    # Default mode keeps query_python_agent registered for backwards compatibility.
    monkeypatch.delenv("MCP_DISABLE_LLM", raising=False)
    server_default = create_mcp_server(allowed_data_root=data_root, allowed_output_root=output_root)
    tool_names_default = {t.name for t in asyncio.run(server_default.list_tools())}
    assert "query_python_agent" in tool_names_default

    # CLI --no-llm flag is accepted by src.mcp_server.main and passes disable_llm=True.
    fake_server = patch.object(mcp_server, "create_mcp_server")
    with fake_server as mock_create:
        mock_create.return_value.run.return_value = None
        mcp_server.main(["--no-llm"])
        assert mock_create.call_args.kwargs.get("disable_llm") is True
        mock_create.return_value.run.assert_called_once_with(transport="stdio")


@pytest.mark.parametrize("bad_backend", ["dockr", "", "Docker", " local", "local "])
def test_sandbox_backend_strict_fail_closed(
    bad_backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    csv_p = _make_csv(data_root / "orders.csv")

    with pytest.raises(ValidationError):
        Settings(sandbox_backend=bad_backend, _env_file=None)  # type: ignore[arg-type]

    monkeypatch.setenv("SANDBOX_BACKEND", bad_backend)
    with pytest.raises(ValidationError):
        load_settings(load_env_file=False)

    # create_mcp_server must fail closed instead of falling back to LocalProcBackend.
    with pytest.raises(ValidationError):
        create_mcp_server(
            allowed_data_root=data_root,
            allowed_output_root=output_root,
            disable_llm=True,
        )

    # Also verify runtime change before run_python_code fails closed with INFRA_SANDBOX_ERROR.
    monkeypatch.setenv("SANDBOX_BACKEND", "local")
    monkeypatch.setenv("TRUST_GENERATED_CODE", "true")
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )
    monkeypatch.setenv("SANDBOX_BACKEND", bad_backend)
    is_err, payload = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p)},
    )
    assert not is_err
    assert payload["status"] == "error"
    assert payload["error_type"] == "INFRA_SANDBOX_ERROR"


def test_dataset_paths_multi_file_and_case_insensitive_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()

    a_csv = _make_csv(data_root / "a.csv", {"id": [1, 2], "val": [10, 20]})
    b_pq = _make_parquet(data_root / "b.parquet", {"id": [1, 2], "mult": [3, 4]})
    sales_upper = _make_csv(data_root / "dir1" / "Sales.csv", {"x": [1]})
    sales_lower = _make_parquet(data_root / "dir2" / "sales.parquet", {"x": [2]})

    monkeypatch.setenv("TRUST_GENERATED_CODE", "true")
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )

    code = (
        "other = DATA_FILES['b']\n"
        "merged = df.merge(other, on='id')\n"
        "result = int((merged['val'] * merged['mult']).sum())\n"
    )
    is_err, payload = _call_tool_payload(
        server,
        "run_python_code",
        {"code": code, "dataset_paths": [str(a_csv), str(b_pq)]},
    )
    assert not is_err
    assert payload["status"] == "ok"
    assert payload["result"] == 110

    # Case-insensitive stem collision must fail with DUPLICATE_DATA_STEM.
    is_err_col, payload_col = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_paths": [str(sales_upper), str(sales_lower)]},
    )
    assert not is_err_col
    assert payload_col["status"] in {"error", "failed"}
    assert payload_col["error_type"] == "DUPLICATE_DATA_STEM"


def test_output_dir_separate_root_and_rejects_inputs_or_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    csv_p = _make_csv(data_root / "orders.csv")

    monkeypatch.setenv("TRUST_GENERATED_CODE", "true")
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )

    # 1. output_dir inside data_root must be rejected.
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(data_root / "bad_out")},
    )
    assert is_err

    # 2. output_dir outside output_root must be rejected.
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(tmp_path / "other")},
    )
    assert is_err

    # 3. Pre-existing symlink target dir must be rejected.
    real_dir = output_root / "real_target"
    real_dir.mkdir()
    sym_dir = output_root / "sym_out"
    sym_dir.symlink_to(real_dir)
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(sym_dir)},
    )
    assert is_err

    # 4. Symlink parent component beneath output_root must be rejected.
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(sym_dir / "child")},
    )
    assert is_err

    # 5. Pre-existing non-empty target dir must be rejected.
    non_empty = output_root / "existing_non_empty"
    non_empty.mkdir()
    (non_empty / "stale.txt").write_text("keep", encoding="utf-8")
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(non_empty)},
    )
    assert is_err

    # 6. Symlink inside data_root (even pointing inside data_root) must be rejected.
    sym_input = data_root / "sym_orders.csv"
    sym_input.symlink_to(csv_p)
    is_err, _ = _call_tool_payload(
        server,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(sym_input)},
    )
    assert is_err

    # 7. output_dir rejected when MCP_ALLOWED_OUTPUT_ROOT is not configured.
    monkeypatch.delenv("MCP_ALLOWED_OUTPUT_ROOT", raising=False)
    server_no_out = create_mcp_server(allowed_data_root=data_root, disable_llm=True)
    is_err, _ = _call_tool_payload(
        server_no_out,
        "run_python_code",
        {"code": "result = 1\n", "dataset_path": str(csv_p), "output_dir": str(output_root / "fresh")},
    )
    assert is_err

    # 8. Destination copy refuses overwrite (O_EXCL | O_NOFOLLOW) and symlink destination.
    src_file = tmp_path / "src.bin"
    src_file.write_bytes(b"new-content")
    dst_existing = output_root / "existing.bin"
    dst_existing.write_bytes(b"old-content")
    with pytest.raises(FileExistsError):
        mcp_server._copy_file_exclusive_nofollow(src_file, dst_existing, kind="file")
    assert dst_existing.read_bytes() == b"old-content"

    dst_sym = output_root / "link.bin"
    dst_sym.symlink_to(tmp_path / "target_does_not_exist.bin")
    with pytest.raises((FileExistsError, OSError, ValueError)):
        mcp_server._copy_file_exclusive_nofollow(src_file, dst_sym, kind="file")


def test_output_dir_persists_chart_and_parquet_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    csv_p = _make_csv(data_root / "orders.csv")
    run_out = output_root / "run_001"

    monkeypatch.setenv("TRUST_GENERATED_CODE", "true")
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )

    code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.bar(df['region'], df['revenue'])\n"
        "SAVE_CHART('chart.png', fig)\n"
        "plt.close(fig)\n"
        "result_df = df.head(2)\n"
        "result = float(df['revenue'].sum())\n"
    )
    is_err, payload = _call_tool_payload(
        server,
        "run_python_code",
        {"code": code, "dataset_path": str(csv_p), "output_dir": str(run_out)},
    )
    assert not is_err
    assert payload["status"] == "ok"
    assert payload["result"]["value"] == 60.0

    chart_path = run_out / "chart.png"
    parquet_path = run_out / "result_df.parquet"
    assert chart_path.is_file()
    assert parquet_path.is_file()

    by_name = {Path(a["path"]).name: a for a in payload["artifacts"]}
    assert "chart.png" in by_name
    assert "result_df.parquet" in by_name
    for fname, expected_path, expected_kind in [
        ("chart.png", chart_path, "chart"),
        ("result_df.parquet", parquet_path, "parquet"),
    ]:
        entry = by_name[fname]
        assert set(entry.keys()) == {"path", "kind", "size_bytes", "sha256"}
        assert Path(entry["path"]).resolve() == expected_path.resolve()
        assert entry["kind"] == expected_kind
        assert entry["size_bytes"] == expected_path.stat().st_size
        assert entry["sha256"] == _sha256(expected_path)

    # Omitting output_dir preserves artifacts=[].
    is_err_no_out, payload_no_out = _call_tool_payload(
        server,
        "run_python_code",
        {"code": code, "dataset_path": str(csv_p)},
    )
    assert not is_err_no_out
    assert payload_no_out["status"] == "ok"
    assert payload_no_out["artifacts"] == []


def test_docker_image_digest_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = "a" * 64
    pinned_image = f"ghcr.io/example/nl-to-python-agent-sandbox:1.0@sha256:{digest}"

    settings = Settings(
        sandbox_backend="docker",
        sandbox_docker_image=pinned_image,
        _env_file=None,
    )
    assert settings.sandbox_backend == "docker"
    assert settings.sandbox_docker_image == pinned_image

    backend = DockerBackend(image=settings.sandbox_docker_image)
    assert backend.image == pinned_image

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    cmd = backend.build_create_cmd(
        job_id="job-1",
        in_dir=in_dir,
        out_dir=out_dir,
        limits=ExecutionLimits(),
        command=["python3", "-c", "pass"],
    )
    assert pinned_image in cmd
    assert f"{in_dir.resolve()}:/input:ro" in cmd
    assert f"{out_dir.resolve()}:/output:rw" in cmd

    # Verify create_mcp_server wires DockerBackend with exact pinned image (no downgrade to local_proc).
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    csv_p = _make_csv(data_root / "orders.csv")
    monkeypatch.setenv("SANDBOX_BACKEND", "docker")
    monkeypatch.setenv("SANDBOX_DOCKER_IMAGE", pinned_image)
    server = create_mcp_server(
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )
    with patch("backends.docker_backend.DockerBackend.docker_available", return_value=False) as mock_avail:
        is_err, payload = _call_tool_payload(
            server,
            "run_python_code",
            {"code": "result = 1\n", "dataset_path": str(csv_p)},
        )
    assert mock_avail.called
    assert not is_err
    assert payload["status"] == "failed"
    assert payload["error_type"] == "POLICY_DENIED"


def test_stdout_redirect_and_mpl_agg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "inputs"
    output_root = tmp_path / "outputs"
    data_root.mkdir()
    output_root.mkdir()
    csv_p = _make_csv(data_root / "orders.csv")

    monkeypatch.setenv("MPLBACKEND", "TkAgg")
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    engine = SandboxEngine(LocalProcBackend(), tmp_path / "ws", trust_generated_code=True)
    deps = PipelineDeps(engine=engine, generate_fn=lambda state: "result = 1\n")
    server = create_mcp_server(
        deps,
        allowed_data_root=data_root,
        allowed_output_root=output_root,
        disable_llm=True,
    )

    assert os.environ.get("MPLBACKEND") == "Agg"
    mpl_cfg = os.environ.get("MPLCONFIGDIR")
    assert mpl_cfg and Path(mpl_cfg).is_dir()

    orig_profile = mcp_server.profile_dataset

    def _noisy_profile(*args: Any, **kwargs: Any) -> Any:
        print("STRAY_PRINT_FROM_TOOL_BODY")
        return orig_profile(*args, **kwargs)

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with (
        patch.object(mcp_server, "profile_dataset", side_effect=_noisy_profile),
        contextlib.redirect_stdout(out_buf),
        contextlib.redirect_stderr(err_buf),
    ):
        is_err, payload = _call_tool_payload(
            server,
            "inspect_dataset",
            {"dataset_path": str(csv_p)},
        )

    assert not is_err
    assert payload["status"] == "ok"
    assert "STRAY_PRINT_FROM_TOOL_BODY" not in out_buf.getvalue()
    assert "STRAY_PRINT_FROM_TOOL_BODY" in err_buf.getvalue()
