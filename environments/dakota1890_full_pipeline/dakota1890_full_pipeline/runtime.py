"""Zero-I/O in-process local runtime backend for non-code-executing Dakota 1890 tasks."""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import ClassVar

from verifiers.v1.configs.runtime import CustomRuntimeConfig
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.backends.subprocess import SubprocessProcess, signal_process
from verifiers.v1.runtimes.base import ProgramResult, RuntimeBackend, RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime
import signal


class DakotaInProcessRuntimeConfig(CustomRuntimeConfig):
    """Config for `DakotaInProcessBackend` (`type = "custom"`)."""


class DakotaInProcessBackend(RuntimeBackend):
    """Lightweight host-local runtime with O(1) in-memory start/teardown.

    `DakotaInProcessHarness` runs pure async HTTP/MCP chat loops in-process without
    staging prompt files or spawning per-rollout Python interpreters, so `start()` and
    `teardown()` allocate zero filesystem directories under normal execution.
    """

    config_class = DakotaInProcessRuntimeConfig
    is_local: ClassVar[bool] = True

    def __init__(
        self, config: DakotaInProcessRuntimeConfig, name: str | None = None
    ) -> None:
        super().__init__(name)
        self.config = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self.workdir: Path | None = None
        self._children: list[asyncio.subprocess.Process] = []
        self._mem_files: dict[str, bytes] = {}

    def _ensure_workdir(self) -> Path:
        if self.workdir is None:
            self.workdir = Path(tempfile.mkdtemp(prefix=f"{self.name}-"))
        return self.workdir

    async def start(self) -> None:
        self.info.id = f"inproc:{self.name}"

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        if argv == ["true"]:
            return ProgramResult(exit_code=0, stdout="", stderr="")
        cwd = self._ensure_workdir()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            env=runtime.process_env(env),
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout, stderr = await proc.communicate()
        return ProgramResult(
            exit_code=proc.returncode or 0,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        cwd = self._ensure_workdir()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            env=runtime.process_env(env),
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._children = [p for p in self._children if p.returncode is None]
        self._children.append(proc)
        return SubprocessProcess(proc)

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        self._mem_files[path] = bytes(data)

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        data = self._mem_files.get(path, b"")
        return data if max_bytes is None else data[:max_bytes]

    async def teardown(self) -> None:
        self._mem_files.clear()
        for proc in self._children:
            signal_process(proc, signal.SIGTERM)
        self._children = []
        if self.workdir is not None:
            workdir, self.workdir = self.workdir, None
            await asyncio.to_thread(shutil.rmtree, workdir, True)

    def cleanup(self) -> None:
        self._mem_files.clear()
        for proc in self._children:
            signal_process(proc, signal.SIGTERM)
        self._children = []
        if self.workdir is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None
