"""Neutral host-side filesystem, hashing, cleanup, and DuckDB dtype helpers."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
from pathlib import Path

PARQUET_MAGIC = b"PAR1"
_HASH_CHUNK_BYTES = 1024 * 1024

_DTYPE_FAMILIES: dict[str, frozenset[str]] = {
    "INT": frozenset(
        {
            "INT",
            "INTEGER",
            "INT1",
            "INT2",
            "INT4",
            "INT8",
            "INT16",
            "INT32",
            "INT64",
            "INT128",
            "TINYINT",
            "SMALLINT",
            "BIGINT",
            "HUGEINT",
            "SIGNED",
        }
    ),
    "UINT": frozenset(
        {
            "UINT8",
            "UINT16",
            "UINT32",
            "UINT64",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "UHUGEINT",
        }
    ),
    "FLOAT": frozenset({"FLOAT", "FLOAT4", "FLOAT8", "DOUBLE", "REAL", "DECIMAL", "NUMERIC"}),
    "DOUBLE": frozenset({"DOUBLE", "FLOAT8"}),
    "VARCHAR": frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR"}),
    "STRING": frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR"}),
    "BOOL": frozenset({"BOOL", "BOOLEAN"}),
    "BOOLEAN": frozenset({"BOOL", "BOOLEAN"}),
    "DATE": frozenset({"DATE"}),
    "TIMESTAMP": frozenset(
        {
            "TIMESTAMP",
            "TIMESTAMP_S",
            "TIMESTAMP_MS",
            "TIMESTAMP_NS",
            "TIMESTAMPTZ",
            "TIMESTAMP WITH TIME ZONE",
            "DATETIME",
        }
    ),
}
_TYPE_PARAM_RE = re.compile(r"\(.*\)$")


def open_regular_file_nofollow(path: Path) -> int:
    """Open an existing regular file with O_NOFOLLOW; reject symlinks and special files.

    Note: O_NOFOLLOW is unavailable on Windows and guards only the final path component on POSIX.
    """
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing to open symlink: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {path}")
        return fd
    except Exception:
        os.close(fd)
        raise


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a regular file opened with O_NOFOLLOW."""
    fd = open_regular_file_nofollow(path)
    hasher = hashlib.sha256()
    with os.fdopen(fd, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def make_writable_tree(root: Path) -> None:
    """Restore read/write/exec permissions recursively so cleanup can delete read-only trees."""
    if not os.path.lexists(root):
        return
    if os.path.islink(root):
        return
    try:
        current = os.lstat(root).st_mode
        if stat.S_ISDIR(current):
            os.chmod(root, stat.S_IMODE(current) | stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        make_writable_tree(Path(entry.path))
                    else:
                        try:
                            est = entry.stat(follow_symlinks=False)
                            if stat.S_ISREG(est.st_mode):
                                os.chmod(entry.path, stat.S_IMODE(est.st_mode) | stat.S_IWUSR)
                        except OSError:
                            pass
        elif stat.S_ISREG(current):
            os.chmod(root, stat.S_IMODE(current) | stat.S_IWUSR)
    except OSError:
        pass


def _normalize_dtype(raw: str) -> str:
    cleaned = " ".join(raw.strip().upper().split())
    return _TYPE_PARAM_RE.sub("", cleaned).strip()


def dtype_matches(expected: str, actual: str | None) -> bool:
    """Return True if `actual` DuckDB/SQL dtype exactly matches `expected` or its type family."""
    if actual is None:
        return False
    exp = _normalize_dtype(expected)
    act = _normalize_dtype(actual)
    if not exp or not act:
        return False
    if exp == act:
        return True
    family = _DTYPE_FAMILIES.get(exp)
    if family is not None:
        return act in family
    return False
