"""Shared subprocess runner script executed inside sandbox backends."""

from __future__ import annotations

RUNNER_TEMPLATE = '''"""Isolated job runner executed inside a sandboxed process or container."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import pandas as pd

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
code_path = Path(sys.argv[3])

code = code_path.read_text(encoding="utf-8")

namespace: dict[str, object] = {
    "__name__": "__main__",
    "INPUT_PATH": str(input_path),
    "OUTPUT_PATH": str(output_path),
    "OUTPUT_DIR": str(output_path.parent),
}

if input_path.exists():
    namespace["df"] = pd.read_parquet(input_path)

try:
    exec(compile(code, "<generated_code>", "exec"), namespace)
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
'''
