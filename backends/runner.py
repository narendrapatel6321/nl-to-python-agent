"""Shared subprocess runner script executed inside sandbox backends."""

from __future__ import annotations

import json

from core.ast_guard import (
    ALLOWED_CHART_EXTENSIONS,
    ALLOWED_TOP_LEVEL_IMPORTS,
    BLOCKED_ATTR_NAMES,
    BLOCKED_CALL_NAMES,
    BLOCKED_IMPORT_PREFIXES,
)

_TEMPLATE_BODY = '''"""Isolated job runner executed inside a sandboxed process or container."""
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

_ALLOWED_IMPORTS = frozenset(__ALLOWED_IMPORTS_JSON__)
_ALLOWED_CHART_EXTS = frozenset(__ALLOWED_CHART_EXTS_JSON__)
_BLOCKED_IMPORT_PREFIXES = frozenset(__BLOCKED_IMPORT_PREFIXES_JSON__)
_BLOCKED_BUILTINS = frozenset(__BLOCKED_BUILTINS_JSON__)
_BLOCKED_SYMBOLS = frozenset(__BLOCKED_SYMBOLS_JSON__)


class _DisallowedRuntimeOp(PermissionError):
    """Raised when restricted generated code attempts a blocked import or file write."""


def _apply_posix_rlimits(fsize_limit: int | None) -> None:
    if os.name == "nt":
        return
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if fsize_limit is not None and fsize_limit > 0:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_limit, fsize_limit))
    except (OSError, ValueError):
        pass


def _parse_args(argv: list[str]) -> tuple[Path, Path, Path, bool, int, int | None, dict[str, Path]]:
    positional: list[str] = []
    restrict_runtime = True
    max_artifacts = 20
    fsize_limit: int | None = None
    extra_inputs: dict[str, Path] = {}
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--unrestricted":
            restrict_runtime = False
        elif arg == "--max-artifacts" and i + 1 < len(argv):
            max_artifacts = max(1, int(argv[i + 1]))
            i += 1
        elif arg == "--fsize-limit" and i + 1 < len(argv):
            fsize_limit = max(1, int(argv[i + 1]))
            i += 1
        elif arg == "--extra-inputs" and i + 1 < len(argv):
            raw_map = json.loads(argv[i + 1])
            if isinstance(raw_map, dict):
                extra_inputs = {str(k): Path(str(v)) for k, v in raw_map.items()}
            i += 1
        else:
            positional.append(arg)
        i += 1
    if len(positional) < 3:
        raise ValueError("Expected positional args: input_path output_path code_path")
    return Path(positional[0]), Path(positional[1]), Path(positional[2]), restrict_runtime, max_artifacts, fsize_limit, extra_inputs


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


def _json_safe(value: object, depth: int = 0) -> tuple[object, bool]:
    if depth > 8:
        return "<max_depth>", True
    if value is None or isinstance(value, bool):
        return value, False
    if value is pd.NaT:
        return None, False
    if isinstance(value, np.bool_):
        return bool(value), False
    if isinstance(value, (int, np.integer)):
        try:
            return int(value), False
        except (OverflowError, ValueError):
            return str(value)[:4000], True
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return (fval, False) if math.isfinite(fval) else (None, False)
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None, False
        try:
            fval = float(value)
            if math.isfinite(fval):
                return fval, False
        except (OverflowError, ValueError):
            pass
        return str(value), False
    try:
        if not isinstance(value, (pd.DataFrame, pd.Series, np.ndarray, list, tuple, dict, set, frozenset)):
            if pd.isna(value):
                return None, False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date, dt.time)):
        return value.isoformat(), False
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>", False
    if isinstance(value, Path):
        return str(value), False
    if isinstance(value, str):
        return (value[:4000], True) if len(value) > 4000 else (value, False)
    if isinstance(value, pd.DataFrame):
        truncated = len(value) > 50 or len(value.columns) > 200
        head = value.iloc[:50, :200]
        rows: list[dict[str, object]] = []
        for r_idx in range(len(head)):
            row_dict: dict[str, object] = {}
            for c_idx, col_name in enumerate(head.columns):
                key = str(col_name)
                if key in row_dict:
                    key = f"{key}_{c_idx}"
                sv, st = _json_safe(head.iloc[r_idx, c_idx], depth + 1)
                row_dict[key] = sv
                truncated = truncated or st
            rows.append(row_dict)
        return {
            "columns": [str(c) for c in head.columns],
            "rows": rows,
            "row_count": int(len(value)),
            "column_count": int(len(value.columns)),
            "truncated": truncated,
        }, truncated
    if isinstance(value, pd.Series):
        truncated = len(value) > 200
        vals: list[object] = []
        for v in value.iloc[:200].tolist():
            sv, st = _json_safe(v, depth + 1)
            vals.append(sv)
            truncated = truncated or st
        return {
            "name": None if value.name is None else str(value.name),
            "length": int(len(value)),
            "values": vals,
            "truncated": truncated,
        }, truncated
    if isinstance(value, np.ndarray):
        truncated = value.size > 200
        raw_items = list(value.flat[:200]) if truncated else value.tolist()
        conv, nested = _json_safe(raw_items, depth + 1)
        return conv, truncated or nested
    if isinstance(value, dict):
        truncated = len(value) > 200
        out: dict[str, object] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 200:
                break
            sv, st = _json_safe(v, depth + 1)
            out[str(k)] = sv
            truncated = truncated or st
        return out, truncated
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        truncated = len(seq) > 200
        out_list: list[object] = []
        for v in seq[:200]:
            sv, st = _json_safe(v, depth + 1)
            out_list.append(sv)
            truncated = truncated or st
        return out_list, truncated
    text = str(value)
    return (text[:4000], True) if len(text) > 4000 else (text, False)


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
    return candidate


_SAVEFIG_GUARD_STATE = {"installed": False}


def _install_savefig_guard(output_dir: Path, max_artifacts: int) -> None:
    if _SAVEFIG_GUARD_STATE["installed"]:
        return
    try:
        import matplotlib.backend_bases as _mpl_bases
        import matplotlib.figure as _mpl_figure
        import matplotlib.pyplot as _mpl_pyplot
    except Exception as exc:
        raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Failed to install matplotlib savefig guard: {exc}") from exc

    saved_count = [0]
    in_safe_savefig = [0]
    _orig_fig_savefig = _mpl_figure.Figure.savefig
    _orig_plt_savefig = _mpl_pyplot.savefig

    def _check_and_resolve(fname: object) -> tuple[object, bool]:
        if hasattr(fname, "write") and callable(fname.write):
            return fname, False
        target = _resolve_chart_target(fname, output_dir)
        is_new = not target.exists()
        if is_new and saved_count[0] >= max_artifacts:
            raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: chart artifact limit ({max_artifacts}) exceeded")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target, is_new

    def _safe_fig_savefig(self: object, fname: object, *args: object, **kwargs: object) -> object:
        safe_target, is_new = _check_and_resolve(fname)
        in_safe_savefig[0] += 1
        try:
            res = _orig_fig_savefig(self, safe_target, *args, **kwargs)
        finally:
            in_safe_savefig[0] -= 1
        if is_new:
            saved_count[0] += 1
        return res

    def _safe_plt_savefig(fname: object, *args: object, **kwargs: object) -> object:
        safe_target, is_new = _check_and_resolve(fname)
        in_safe_savefig[0] += 1
        try:
            res = _orig_plt_savefig(safe_target, *args, **kwargs)
        finally:
            in_safe_savefig[0] -= 1
        if is_new:
            saved_count[0] += 1
        return res

    _orig_print_figure = _mpl_bases.FigureCanvasBase.print_figure

    def _guarded_print_figure(self: object, *args: object, **kwargs: object) -> object:
        if in_safe_savefig[0] <= 0:
            raise _DisallowedRuntimeOp("DISALLOWED_OPERATION: Direct canvas print_* file output is disallowed")
        return _orig_print_figure(self, *args, **kwargs)

    def _make_guarded_print_method(orig_fn: object) -> object:
        def _wrapped(self: object, *args: object, **kwargs: object) -> object:
            if in_safe_savefig[0] <= 0:
                raise _DisallowedRuntimeOp("DISALLOWED_OPERATION: Direct canvas print_* file output is disallowed")
            return orig_fn(self, *args, **kwargs)  # type: ignore[misc]
        return _wrapped

    _mpl_figure.Figure.savefig = _safe_fig_savefig  # type: ignore[assignment]
    _mpl_pyplot.savefig = _safe_plt_savefig  # type: ignore[assignment]
    _mpl_bases.FigureCanvasBase.print_figure = _guarded_print_figure  # type: ignore[assignment]
    for _name in dir(_mpl_bases.FigureCanvasBase):
        if _name.startswith("print_") and _name != "print_figure":
            _orig_attr = getattr(_mpl_bases.FigureCanvasBase, _name, None)
            if callable(_orig_attr):
                setattr(_mpl_bases.FigureCanvasBase, _name, _make_guarded_print_method(_orig_attr))
    _SAVEFIG_GUARD_STATE["installed"] = True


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
        for prefix in _BLOCKED_IMPORT_PREFIXES:
            if name == prefix or name.startswith(f"{prefix}."):
                raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Import '{name}' is blocked by security policy")
        top = name.split(".", 1)[0]
        if top not in _ALLOWED_IMPORTS:
            raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Import '{name}' is not in the allowlist")
        for sym in fromlist or ():
            if sym == "*":
                raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Wildcard import from '{name}' is disallowed")
            if sym in _BLOCKED_BUILTINS or sym in _BLOCKED_SYMBOLS:
                raise _DisallowedRuntimeOp(f"DISALLOWED_OPERATION: Blocked symbol import '{name}.{sym}'")
        mod = _real_import(name, globals_dict, locals_dict, fromlist, level)
        if top == "matplotlib":
            _install_savefig_guard(output_dir, max_artifacts)
        return mod

    safe_builtins["__import__"] = _guarded_import
    return safe_builtins


def _main() -> None:
    input_path, output_path, code_path, restrict_runtime, max_artifacts, fsize_limit, extra_inputs = _parse_args(sys.argv)
    if restrict_runtime:
        _apply_posix_rlimits(fsize_limit)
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

    try:
        if not os.path.lexists(output_path) and "result_df" in namespace:
            res = namespace["result_df"]
            if isinstance(res, pd.DataFrame):
                res.to_parquet(output_path, index=False)

        result_json_path = output_dir / "result.json"
        if not os.path.lexists(result_json_path) and "result" in namespace:
            safe_val, truncated = _json_safe(namespace["result"])
            payload = {"value": safe_val, "truncated": truncated}
            result_json_path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    _main()
'''


def _build_runner_template() -> str:
    return (
        _TEMPLATE_BODY
        .replace("__ALLOWED_IMPORTS_JSON__", json.dumps(sorted(ALLOWED_TOP_LEVEL_IMPORTS)))
        .replace("__ALLOWED_CHART_EXTS_JSON__", json.dumps(sorted(ALLOWED_CHART_EXTENSIONS)))
        .replace("__BLOCKED_IMPORT_PREFIXES_JSON__", json.dumps(sorted(BLOCKED_IMPORT_PREFIXES)))
        .replace("__BLOCKED_BUILTINS_JSON__", json.dumps(sorted(BLOCKED_CALL_NAMES)))
        .replace("__BLOCKED_SYMBOLS_JSON__", json.dumps(sorted(BLOCKED_ATTR_NAMES)))
    )


RUNNER_TEMPLATE: str = _build_runner_template()
