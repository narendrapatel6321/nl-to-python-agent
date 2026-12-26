"""Sandbox execution backends and host-side output verification helpers."""

from backends.docker_backend import DockerBackend
from backends.local_proc import (
    LocalProcBackend,
    OutputInspection,
    inspect_output_parquet,
    kill_process_tree,
)
from core.fs_utils import sha256_file

__all__ = [
    "DockerBackend",
    "LocalProcBackend",
    "OutputInspection",
    "inspect_output_parquet",
    "kill_process_tree",
    "sha256_file",
]
