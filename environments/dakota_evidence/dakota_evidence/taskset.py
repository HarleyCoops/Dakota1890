"""Riggs archive: sequential, order-counterbalanced evidence tasks."""
from typing import Literal
import verifiers.v1 as vf
from . import core


class Observation(vf.TaskData):
    key: str
    sense: Literal[0, 1]
    order: Literal[0, 1]


class Visit(vf.State):
    key: str = ''
    order: Literal[0, 1] | None = None
    stage: str = 'start'


class Archive(vf.Toolset[vf.ToolsetConfig, Visit]):
    def _act(self, name, value):
        s = self.state
        s.stage, result = core.step(s.key, s.order, s.stage, name, value)
        return result

    @vf.tool
    def search_entries(self, word: str) -> dict:
        """Search the exact Dakota word once. Returns two headwords with part of speech (pos) and reference (ref)."""
        return self._act('search_entries', word)

    @vf.tool
    def read_entry(self, ref: str) -> dict:
        """Read one entry once by its returned ref (A or B). Returns gloss and scan page."""
        return self._act('read_entry', ref)


class Evidence(vf.Task[Observation, Visit, vf.TaskConfig]):
    @classmethod
    def toolsets(cls, config: vf.TaskConfig) -> list[vf.Toolset]:
        return [Archive(vf.ToolsetConfig())]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        trace.state.key = self.data.key
        trace.state.order = self.data.order
        trace.state.stage = 'start'

    @vf.reward
    async def grounded(self, trace: vf.Trace) -> float:
        if (trace.state.key != self.data.key or trace.state.order != self.data.order
                or trace.errors or trace.is_truncated or trace.is_dropped
                or (trace.is_completed and not trace.ok)):
            return 0.0
        return core.grade(self.data.key, self.data.sense, trace.state.stage, trace.last_reply)

    async def validate(self, runtime: vf.Runtime, trace: vf.Trace) -> bool:
        """Check schema and direct tool path using the requested label, without a model."""
        from mcp.server.mcpserver import MCPServer
        archive, = self.toolsets(self.config)
        server = MCPServer('dakota_evidence')
        archive.register(server)
        required = {t.name: t.input_schema['required'] for t in await server.list_tools()}
        if required != {'search_entries': ['word'], 'read_entry': ['ref']}:
            return False
        archive.state.key = trace.state.key
        archive.state.order = trace.state.order
        rows = archive.search_entries(self.data.key)['entries']
        matches = [row for row in rows if f'“{row["pos"]}”' in self.data.prompt]
        if len(rows) != 2 or len(matches) != 1:
            return False
        opened = archive.read_entry(matches[0]['ref'])
        trace.state = archive.state
        trace.root_reply = f"{opened['gloss']} (scan page {opened['scan']})"
        await self.score(trace)
        return trace.reward == 1.0


class Config(vf.TasksetConfig):
    pass


class DakotaTaskset(vf.Taskset[Evidence, Config]):
    def load(self) -> list[Evidence]:
        return [Evidence(Observation(id=f'riggs-{idx:02}', key=k, sense=s, order=o,
                                     prompt=core.question(k, s)), self.config.task)
                for idx, (k, s, o) in enumerate(core.cases())]
