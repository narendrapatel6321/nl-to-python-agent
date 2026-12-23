"""E2B microVM backend stub conforming to the SandboxBackend protocol."""

from __future__ import annotations

import threading
from pathlib import Path

from core.contracts import ExecutionLimits, RawOutcome, SandboxCapabilities


class E2BBackendStub:
    """Placeholder implementation matching SandboxBackend; raises NotImplementedError."""

    @property
    def name(self) -> str:
        return "e2b_stub"

    def probe(self) -> SandboxCapabilities:
        raise NotImplementedError(
            "E2BBackendStub is not implemented in this phase; use DockerBackend or LocalProcBackend."
        )

    def execute(
        self,
        code: str,
        input_parquet_path: Path,
        job_dir: Path,
        limits: ExecutionLimits,
        *,
        cancel_event: threading.Event | None = None,
    ) -> RawOutcome:
        raise NotImplementedError(
            "E2BBackendStub is not implemented in this phase; use DockerBackend or LocalProcBackend."
        )
