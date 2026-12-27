"""Unit tests for core.ast_guard import allowlist and dangerous-operation blocking."""

from __future__ import annotations

import pytest

from core.ast_guard import (
    ALLOWED_TOP_LEVEL_IMPORTS,
    DisallowedOperationError,
    assert_code_safe,
    check_code,
)


class TestAllowedImportsAndCode:
    @pytest.mark.parametrize(
        "code",
        [
            "import pandas as pd",
            "import numpy as np",
            "import scipy\nfrom scipy import stats\nfrom scipy.stats import ttest_ind",
            "import math\nx = math.sqrt(9)",
            "import statistics\nm = statistics.mean([1, 2, 3])",
            "import matplotlib\nimport matplotlib.pyplot as plt",
            "from pandas.api.types import is_numeric_dtype",
            "import numpy.linalg as la",
            "import datetime\nimport re",
            "from sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import mean_squared_error",
            "import statsmodels.api as sm",
        ],
    )
    def test_allowlisted_imports_pass(self, code: str) -> None:
        res = check_code(code)
        assert res.allowed is True
        assert res.violations == []
        assert res.syntax_error is False
        assert assert_code_safe(code).allowed is True

    def test_allowlist_contains_expected_packages(self) -> None:
        assert ALLOWED_TOP_LEVEL_IMPORTS == {
            "pandas",
            "numpy",
            "scipy",
            "math",
            "statistics",
            "matplotlib",
            "datetime",
            "re",
            "sklearn",
            "statsmodels",
        }

    def test_realistic_analytics_snippet_allowed(self) -> None:
        snippet = """
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

df = df.dropna(subset=["revenue"])
df["log_rev"] = np.log1p(df["revenue"])
t_stat, p_val = stats.ttest_1samp(df["log_rev"], 0.0)
fig, ax = plt.subplots()
ax.hist(df["log_rev"])
"""
        res = check_code(snippet)
        assert res.allowed is True
        assert set(res.imports_seen) >= {"pandas", "numpy", "scipy", "matplotlib.pyplot"}


class TestBlockedImports:
    @pytest.mark.parametrize(
        "module",
        [
            "os",
            "sys",
            "subprocess",
            "socket",
            "pathlib",
            "shutil",
            "urllib.request",
            "http.client",
            "requests",
            "pickle",
            "importlib",
            "ctypes",
            "json",
            "sqlite3",
        ],
    )
    def test_non_allowlisted_import_blocked(self, module: str) -> None:
        res = check_code(f"import {module}")
        assert res.allowed is False
        assert res.syntax_error is False
        assert any(v.kind == "import" for v in res.violations)
        with pytest.raises(DisallowedOperationError, match="DISALLOWED_OPERATION"):
            assert_code_safe(f"import {module}")

    @pytest.mark.parametrize(
        "code",
        [
            "from os import path",
            "from sys import exit",
            "from subprocess import Popen",
            "from socket import socket",
            "from pathlib import Path",
            "from . import helper",
            "from ..core import contracts",
            "from pandas import eval",
            "from sklearn.datasets import fetch_openml",
            "from sklearn.externals import joblib",
            "from statsmodels.datasets import get_rdataset",
        ],
    )
    def test_from_and_relative_imports_blocked(self, code: str) -> None:
        res = check_code(code)
        assert res.allowed is False
        assert any(v.kind == "import" for v in res.violations)


class TestBlockedCallsAndAttributes:
    @pytest.mark.parametrize(
        "code",
        [
            "open('/etc/passwd')",
            "eval('1 + 1')",
            "exec('x = 1')",
            "__import__('os')",
            "compile('1', '<x>', 'eval')",
            "type('X', (), {})",
            "fn = open\nfn('/etc/passwd')",
            "runner = eval\nrunner('1+1')",
            "imp = __import__\nimp('subprocess')",
            "pd.eval('1 + 1')",
            "df.eval('a + b')",
            "df.query('a > 1')",
            "pd.read_pickle('evil.pkl')",
            "df.to_pickle('out.pkl')",
            "pd.read_csv('/etc/passwd')",
            "df.to_csv('/tmp/out.csv')",
            "np.load('evil.npy', allow_pickle=True)",
            "plt.savefig('/tmp/plot.png')",
            "plt.savefig('../escape.png')",
            "plt.savefig('evil.exe')",
            "fn = plt.savefig",
            "x = '{0.__class__.__mro__}'.format(df)",
            "x = ('{' + '0.__class__}').format(df)",
            "x = '{a}'.format_map({'a': 1})",
            "pd.read_table('/etc/passwd')",
            "pd.read_clipboard()",
            "df.to_clipboard()",
            "df.to_latex('/tmp/out.tex')",
            "df.to_markdown('/tmp/out.md')",
            "plt.imread('/etc/passwd')",
            "np.DataSource('/tmp')",
            "np.ctypeslib.load_library('libc', '.')",
            "dir(df)",
            "memoryview(b'abc')",
            "x = ().__class__.__base__.__subclasses__()",
            "g = (x for x in [1])\nf = g.gi_frame.f_globals",
            "import pandas as pd\npd.__builtins__",
            "try:\n    1/0\nexcept Exception as e:\n    t = e.__traceback__.tb_frame",
            "from pandas import *",
            "from numpy import *",
            "import matplotlib\nmatplotlib.os.listdir('.')",
            "import statistics\nstatistics.sys.modules",
            "df.to_string(buf='/tmp/out.txt')",
            "import numpy as np\nnp.array([1]).dump('/tmp/x.pkl')",
            "fig.canvas.print_png('/tmp/evil.png')",
            "f = '{0}'.format\nf(df)",
            "'{0.gi_frame.f_globals}'.format(gen)",
            "plt.savefig(**{'fname': '/tmp/evil.png'})",
        ],
    )
    def test_dangerous_calls_names_and_attrs_blocked(self, code: str) -> None:
        res = check_code(code)
        assert res.allowed is False
        assert len(res.violations) >= 1
        with pytest.raises(DisallowedOperationError):
            assert_code_safe(code)

    def test_local_assignment_with_blocked_name_allowed(self) -> None:
        res = check_code("open = False\ninput = 1\nresult_df = df.copy()\n")
        assert res.allowed is True
        assert res.violations == []

    def test_safe_relative_savefig_and_simple_format_allowed(self) -> None:
        code = (
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([1, 2], [3, 4])\n"
            "label = 'total={:.2f}'.format(12.345)\n"
            "plt.savefig('chart.png')\n"
            "fig.savefig('plots/summary.svg')\n"
        )
        res = check_code(code)
        assert res.allowed is True
        assert res.violations == []


class TestSyntaxErrorHandling:
    def test_syntax_error_reported_separately(self) -> None:
        res = check_code("def broken(:\n    pass")
        assert res.allowed is False
        assert res.syntax_error is True
        assert res.violations[0].kind == "syntax"
        with pytest.raises(SyntaxError):
            assert_code_safe("def broken(:\n    pass")
