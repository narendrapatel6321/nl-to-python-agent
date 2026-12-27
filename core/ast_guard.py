"""AST static safety guard enforcing an import allowlist and blocking dangerous ops."""

from __future__ import annotations

import ast
import posixpath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ALLOWED_CHART_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".svg"})

ALLOWED_TOP_LEVEL_IMPORTS: frozenset[str] = frozenset(
    {
        "pandas",
        "numpy",
        "scipy",
        "math",
        "statistics",
        "matplotlib",
    }
)

BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "__import__",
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
        "__builtins__",
    }
)

BLOCKED_ATTR_NAMES: frozenset[str] = frozenset(
    {
        # Reflection, frame inspection, and code execution
        "__import__",
        "__builtins__",
        "__class__",
        "__dict__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__code__",
        "__closure__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "__loader__",
        "__spec__",
        "__init__",
        "__new__",
        "__traceback__",
        "__self__",
        "__func__",
        "__wrapped__",
        "__kwdefaults__",
        "__defaults__",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_back",
        "tb_frame",
        "tb_next",
        "Formatter",
        "format_map",
        "eval",
        "exec",
        "query",
        "system",
        "popen",
        # Filesystem I/O and deserialization via allowlisted libraries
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
        "read_feather",
        "read_hdf",
        "read_fwf",
        "read_html",
        "read_xml",
        "read_orc",
        "read_stata",
        "read_sas",
        "read_spss",
        "to_csv",
        "to_clipboard",
        "to_latex",
        "to_markdown",
        "to_parquet",
        "to_json",
        "to_excel",
        "to_sql",
        "to_feather",
        "to_hdf",
        "to_html",
        "to_xml",
        "to_orc",
        "to_stata",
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

ViolationKind = Literal["import", "call", "name", "attribute", "syntax"]


class GuardViolation(BaseModel):
    """Single static-analysis violation detected by the AST guard."""

    model_config = ConfigDict(frozen=True)

    kind: ViolationKind
    symbol: str
    message: str
    lineno: int | None = None
    col_offset: int | None = None


class GuardResult(BaseModel):
    """Aggregate result returned by check_code()."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    violations: list[GuardViolation] = Field(default_factory=list)
    syntax_error: bool = False
    imports_seen: list[str] = Field(default_factory=list)


class DisallowedOperationError(ValueError):
    """Raised when generated code violates the AST safety allowlist."""

    def __init__(self, violations: list[GuardViolation]) -> None:
        self.violations = violations
        summary = "; ".join(v.message for v in violations)
        super().__init__(f"DISALLOWED_OPERATION: {summary}")


class _ASTGuardVisitor(ast.NodeVisitor):
    def __init__(self, allowed_imports: frozenset[str]) -> None:
        self._allowed_imports = allowed_imports
        self.violations: list[GuardViolation] = []
        self.imports_seen: list[str] = []
        self._allowed_savefig_nodes: set[int] = set()

    def _add(
        self,
        kind: ViolationKind,
        symbol: str,
        message: str,
        node: ast.AST,
    ) -> None:
        self.violations.append(
            GuardViolation(
                kind=kind,
                symbol=symbol,
                message=message,
                lineno=getattr(node, "lineno", None),
                col_offset=getattr(node, "col_offset", None),
            )
        )

    def _check_import_root(self, full_name: str, node: ast.AST) -> None:
        self.imports_seen.append(full_name)
        top_level = full_name.split(".", 1)[0]
        if top_level in self._allowed_imports:
            return
        self._add(
            "import",
            full_name,
            f"Import '{full_name}' is not in the allowlist ({', '.join(sorted(self._allowed_imports))})",
            node,
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_import_root(alias.name, node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            module_desc = node.module or "."
            self._add(
                "import",
                "." * node.level + (node.module or ""),
                f"Relative import '{'.' * node.level}{module_desc}' is disallowed",
                node,
            )
            return

        if not node.module:
            self._add("import", "", "Empty import module is disallowed", node)
            return

        self._check_import_root(node.module, node)

        for alias in node.names:
            if alias.name in BLOCKED_CALL_NAMES or alias.name in BLOCKED_ATTR_NAMES:
                self._add(
                    "import",
                    f"{node.module}.{alias.name}",
                    f"Blocked symbol import '{node.module}.{alias.name}' is disallowed",
                    node,
                )
        self.generic_visit(node)

    def _validate_savefig_call(self, node: ast.Call) -> None:
        target_node: ast.AST | None = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg == "fname":
                target_node = kw.value
                break
        if isinstance(target_node, ast.Constant) and isinstance(target_node.value, str):
            raw_path = target_node.value.strip()
            normalized = raw_path.replace("\\", "/")
            if (
                not raw_path
                or normalized.startswith("/")
                or (len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha())
                or ".." in normalized.split("/")
            ):
                self._add(
                    "call",
                    "savefig",
                    f"Disallowed savefig path '{raw_path}' (must be a safe relative path inside OUTPUT_DIR)",
                    node,
                )
                return
            _, ext = posixpath.splitext(normalized.lower())
            if ext not in ALLOWED_CHART_EXTENSIONS:
                self._add(
                    "call",
                    "savefig",
                    f"Disallowed savefig extension '{ext or '(none)'}' (allowed: {', '.join(sorted(ALLOWED_CHART_EXTENSIONS))})",
                    node,
                )

    def _validate_format_call(self, node: ast.Call) -> None:
        assert isinstance(node.func, ast.Attribute)
        target = node.func.value
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            if "__" in target.value or "._" in target.value:
                self._add(
                    "call",
                    "format",
                    "Disallowed attribute traversal inside str.format()",
                    node,
                )
        else:
            self._add(
                "call",
                "format",
                "Disallowed dynamic str.format() call (use literal format string or f-string)",
                node,
            )

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
            self._add(
                "call",
                node.func.id,
                f"Disallowed call to '{node.func.id}()'",
                node,
            )
        elif isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in BLOCKED_ATTR_NAMES:
                self._add(
                    "call",
                    attr,
                    f"Disallowed call to attribute '.{attr}()'",
                    node,
                )
            elif attr == "format":
                self._validate_format_call(node)
            elif attr == "savefig":
                self._allowed_savefig_nodes.add(id(node.func))
                self._validate_savefig_call(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        # Only flag loads so harmless local targets like `open = False` or `input = 1` pass.
        if node.id in BLOCKED_CALL_NAMES and isinstance(node.ctx, ast.Load):
            already_recorded = any(
                v.kind == "call"
                and v.symbol == node.id
                and v.lineno == getattr(node, "lineno", None)
                and v.col_offset == getattr(node, "col_offset", None)
                for v in self.violations
            )
            if not already_recorded:
                self._add(
                    "name",
                    node.id,
                    f"Disallowed reference to '{node.id}'",
                    node,
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "savefig":
            if id(node) not in self._allowed_savefig_nodes:
                self._add(
                    "attribute",
                    node.attr,
                    "Disallowed reference to '.savefig' (only direct safe calls are permitted)",
                    node,
                )
            self.generic_visit(node)
            return
        if node.attr in BLOCKED_ATTR_NAMES:
            already_recorded = any(
                v.kind == "call"
                and v.symbol == node.attr
                and v.lineno == getattr(node, "lineno", None)
                and v.col_offset == getattr(node, "col_offset", None)
                for v in self.violations
            )
            if not already_recorded:
                self._add(
                    "attribute",
                    node.attr,
                    f"Disallowed attribute access '.{node.attr}'",
                    node,
                )
        self.generic_visit(node)


def check_code(
    code: str,
    *,
    extra_allowed_imports: frozenset[str] = frozenset(),
) -> GuardResult:
    """Parse and validate Python source code against the AST import/op policy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        violation = GuardViolation(
            kind="syntax",
            symbol=type(exc).__name__,
            message=f"{type(exc).__name__}: {exc.msg}",
            lineno=exc.lineno,
            col_offset=exc.offset,
        )
        return GuardResult(
            allowed=False,
            violations=[violation],
            syntax_error=True,
        )

    allowed_imports = ALLOWED_TOP_LEVEL_IMPORTS | extra_allowed_imports
    visitor = _ASTGuardVisitor(allowed_imports)
    visitor.visit(tree)

    return GuardResult(
        allowed=len(visitor.violations) == 0,
        violations=visitor.violations,
        syntax_error=False,
        imports_seen=visitor.imports_seen,
    )


def assert_code_safe(
    code: str,
    *,
    extra_allowed_imports: frozenset[str] = frozenset(),
) -> GuardResult:
    """Validate code and raise SyntaxError or DisallowedOperationError on failure."""
    result = check_code(code, extra_allowed_imports=extra_allowed_imports)
    if result.syntax_error:
        msg = result.violations[0].message if result.violations else "SyntaxError"
        raise SyntaxError(msg)
    if not result.allowed:
        raise DisallowedOperationError(result.violations)
    return result
