"""Shared subprocess runner script executed inside sandbox backends."""

from __future__ import annotations

RUNNER_TEMPLATE = '''"""Isolated job runner executed inside a sandboxed process or container."""
from __future__ import annotations

import builtins
import datetime as dt
import decimal
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

_ALLOWED_IMPORTS = frozenset({"pandas", "numpy", "scipy", "math", "statistics", "matplotlib"})
_ALLOWED_CHART_EXTS = frozenset({".png", ".jpg", ".jpeg", ".svg"})
_BLOCKED_BUILTINS = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "type",
        "dir",
        "super",
        "object",
        "memoryview",
        "bytearray",
        "format",
        "__import__",
    }
)
_BLOCKED_SYMBOLS = frozenset(
    {
        "eval",
        "exec",
        "query",
        "read_pickle",
        "to_pickle",
        "read_csv",
        "read_table",
        "read_clipboard",
        "read_parquet",
        "read_json",
        "read_excel",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "to_csv",
        "to_clipboard",
        "to_latex",
        "to_markdown",
        "to_parquet",
        "to_json",
        "to_excel",
        "to_sql",
        "imread",
        "imsave",
        "loadmat",
        "savemat",
        "mmread",
        "mmwrite",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "memmap",
        "fromfile",
        "tofile",
        "DataSource",
        "ctypeslib",
    }
)


class _DisallowedRuntimeOp(PermissionError):
    """Raised when restricted generated code attempts a blocked import or file write."""


def _parse_args(argv: list[str]) -> tuple[Path, Path, Path, bool, int, dict[str, Path]]:
    positional: list[str] = []
    restrict_runtime = True
    max_artifacts = 20
    extra_inputs: dict[str, Path] = {}
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--unrestricted":
            restrict_runtime = False
        elif arg == "--max-artifacts" and i + 1 < len(argv):
            max_artifacts = max(1, int(argv[i + 1]))
            i += 1
        elif arg == "--extra-inputs" and i + 1 < len(argv):
            raw_map = json.loads(argv[i + 1])
            if isinstance(raw_map, dict):
                extra_inputs = {str(k): Path(str(v)) for k, v in raw_map.items()}
            i += 1
        else:
            positional.append(arg)
        i += 1
    return Path(positional[0]), Path(positional[1]), Path(positional[2]), restrict_runtime, max_artifacts, extra_inputs


def _load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\\t")
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported input format: {suffix}")


def _json_safe(value: object, depth: int = 0) -> object:
    if depth > 8:
        return "<max_depth>"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None
        try:
            fval = float(value)
            if math.isfinite(fval):
                return fval
        except (OverflowError, ValueError):
            pass
        return str(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return value[:4000]
    if isinstance(value, pd.DataFrame):
        head = value.head(50)
        return {
            "columns": [str(c) for c in value.columns],
            "rows": [
                {str(k): _json_safe(v, depth + 1) for k, v in rec.items()}
                for rec in head.to_dict(orient="records")
            ],
            "row_count": int(len(value)),
            "column_count": int(len(value.columns)),
            "truncated": bool(len(value) > 50),
        }
    if isinstance(value, pd.Series):
        return {
            "name": None if value.name is None else str(value.name),
            "length": int(len(value)),
            "values": [_json_safe(v, depth + 1) for v in value.head(200).tolist()],
            "truncated": bool(len(value) > 200),
        }
    if isinstance(value, np.ndarray):
        if value.size > 200:
            return [_json_safe(v, depth + 1) for v in list(value.flat[:200])]
        return _json_safe(value.tolist(), depth + 1)
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 200:
                break
            out[str(k)] = _json_safe(v, depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)[:200]
        return [_json_safe(v, depth + 1) for v in seq]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)[:4000]


def _resolve_chart_target(fname: object, output_dir: Path) -> Path:
    if not isinstance(fname, (str, os.PathLike)):
        raise _DisallowedRuntimeOp("DISALLOWED_OPERATION: savefig target must be a safe path or file-like buffer")
    raw = str(fname).strip()
    normalized = raw.replace("\\\\", "/")
    if not raw or ".." in normalized.split("/"):
        raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: savefig path '{raw}' is outside OUTPUT_DIR")
    root = output_dir.resolve()
    raw_path = Path(raw)
    candidate = raw_path.resolve() if raw_path.is_absolute() else (output_dir / normalized).resolve()
    if not candidate.is_relative_to(root):
        raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: savefig path '{raw}' escapes OUTPUT_DIR")
    if candidate.suffix.lower() not in _ALLOWED_CHART_EXTS:
        raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: savefig extension '{candidate.suffix}' is not allowed")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


_SAVEFIG_GUARD_STATE = {"installed": False}


def _install_savefig_guard(output_dir: Path, max_artifacts: int) -> None:
    if _SAVEFIG_GUARD_STATE["installed"]:
        return
    try:
        import matplotlib.figure as _mpl_figure
        import matplotlib.pyplot as _mpl_pyplot
    except Exception:
        return
    _SAVEFIG_GUARD_STATE["installed"] = True

    saved_count = [0]
    _orig_fig_savefig = _mpl_figure.Figure.savefig
    _orig_plt_savefig = _mpl_pyplot.savefig

    def _check_and_resolve(fname: object) -> object:
        # Preserve in-memory buffers such as io.BytesIO.
        if hasattr(fname, "write") and callable(fname.write):
            return fname
        target = _resolve_chart_target(fname, output_dir)
        if not target.exists() and saved_count[0] >= max_artifacts:
            raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: chart artifact limit ({max_artifacts}) exceeded")
        if not target.exists():
            saved_count[0] += 1
        return target

    def _safe_fig_savefig(self: object, fname: object, *args: object, **kwargs: object) -> object:
        safe_target = _check_and_resolve(fname)
        return _orig_fig_savefig(self, safe_target, *args, **kwargs)

    def _safe_plt_savefig(fname: object, *args: object, **kwargs: object) -> object:
        safe_target = _check_and_resolve(fname)
        return _orig_plt_savefig(safe_target, *args, **kwargs)

    _mpl_figure.Figure.savefig = _safe_fig_savefig  # type: ignore[assignment]
    _mpl_pyplot.savefig = _safe_plt_savefig  # type: ignore[assignment]


def _make_restricted_builtins(output_dir: Path, max_artifacts: int) -> dict[str, object]:
    safe_builtins = {
        name: getattr(builtins, name)
        for name in dir(builtins)
        if name not in _BLOCKED_BUILTINS
    }
    _real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals_dict: object = None,
        locals_dict: object = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if level != 0:
            raise _DisallowedRuntimeOp("DISALLOWED_OPERATION: Relative imports are disallowed")
        top = name.split(".", 1)[0]
        if top not in _ALLOWED_IMPORTS:
            raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Import '{name}' is not in the allowlist")
        for sym in fromlist or ():
            if sym in _BLOCKED_BUILTINS or sym in _BLOCKED_SYMBOLS:
                raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Blocked symbol import '{name}.{sym}'")
        mod = _real_import(name, globals_dict, locals_dict, fromlist, level)
        if top == "matplotlib":
            _install_savefig_guard(output_dir, max_artifacts)
        return mod

    safe_builtins["__import__"] = _guarded_import
    return safe_builtins


def _main() -> None:
    input_path, output_path, code_path, restrict_runtime, max_artifacts, extra_inputs = _parse_args(sys.argv)
    output_dir = output_path.parent
    code = code_path.read_text(encoding="utf-8")

    def _save_chart(name: str, fig: object = None) -> str:
        import matplotlib.pyplot as plt

        if restrict_runtime:
            _install_savefig_guard(output_dir, max_artifacts)
        target = _resolve_chart_target(name, output_dir)
        active = fig if fig is not None else plt.gcf()
        active.savefig(target)
        return str(target)

    namespace: dict[str, object] = {
        "__name__": "__main__",
        "INPUT_PATH": str(input_path),
        "OUTPUT_PATH": str(output_path),
        "OUTPUT_DIR": str(output_dir),
        "SAVE_CHART": _save_chart,
        "DATA_FILES": {},
    }
    if restrict_runtime:
        namespace["__builtins__"] = _make_restricted_builtins(output_dir, max_artifacts)

    if input_path.exists():
        namespace["df"] = _load_table(input_path)
    if extra_inputs:
        loaded: dict[str, object] = {}
        for name, extra_path in extra_inputs.items():
            if extra_path.exists():
                loaded[name] = _load_table(extra_path)
        namespace["DATA_FILES"] = loaded

    try:
        exec(compile(code, "<generated_code>", "exec"), namespace)
    except _DisallowedRuntimeOp as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)
    except SyntaxError:
        traceback.print_exc()
        sys.exit(2)
    except Exception:
        traceback.print_exc()
        sys.exit(1)

    if not os.path.lexists(output_path) and "result_df" in namespace:
        res = namespace["result_df"]
        if isinstance(res, pd.DataFrame):
            res.to_parquet(output_path, index=False)

    result_json_path = output_dir / "result.json"
    if not os.path.lexists(result_json_path) and "result" in namespace:
        payload = {"value": _json_safe(namespace["result"])}
        result_json_path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    _main()
'''
