"""Sandbox execution backends and host-side output verification helpers."""

from backends.docker_backend import DockerBackend
from backends.e2b_stub import E2BBackendStub
from backends.local_proc import (
    LocalProcBackend,
    OutputInspection,
    inspect_output_parquet,
    kill_process_tree,
    sha256_file,
)

__all__ = [
    "DockerBackend",
    "E2BBackendStub",
    "LocalProcBackend",
    "OutputInspection",
    "inspect_output_parquet",
    "kill_process_tree",
    "sha256_file",
]
