import unittest
from importlib.util import find_spec


class TestScoring(unittest.IsolatedAsyncioTestCase):
    async def test_policies(self):
        self.assertIsNotNone(find_spec('dakota_evidence.taskset'), 'missing verifiers wrapper')
        import verifiers.v1 as vf
        from dakota_evidence import DakotaTaskset
        from dakota_evidence.taskset import Config, Visit
        tasks = DakotaTaskset(Config()).load()
        self.assertEqual(len(tasks), 24)
        self.assertEqual(len({t.data.id for t in tasks}), 24)
        self.assertEqual(len({t.data.prompt for t in tasks}), 12)
        for i in range(0, len(tasks), 2):
            self.assertEqual(tasks[i].data.prompt, tasks[i+1].data.prompt)
            self.assertNotEqual(tasks[i].data.order, tasks[i+1].data.order)
        for policy, total in [('first', 12), ('match', 24), ('error', 0), ('repeated', 0)]:
            count = 0
            for task in tasks:
                trace = vf.Trace(task=vf.TraceTask.from_task(task), state=Visit(), agent=vf.AgentInfo(
                    name='check', config=vf.AgentConfig(runtime=vf.SubprocessConfig()), trainable=False))
                await task.setup(trace, None)
                tools, = task.toolsets(task.config)
                tools.state.key, tools.state.order = trace.state.key, trace.state.order
                rows = tools.search_entries(trace.state.key)['entries']
                match = next(r for r in rows if '“' + r['pos'] + '”' in task.data.prompt)
                row = tools.read_entry('A' if policy == 'first' else match['ref'])
                if policy == 'repeated':
                    self.assertIn('error', tools.read_entry(match['ref']))
                if policy == 'error':
                    trace.record_error(RuntimeError('interrupted'))
                trace.state = tools.state
                trace.root_reply = f"{row['gloss']} (scan page {row['scan']})"
                await task.score(trace)
                count += trace.reward
            self.assertEqual(count, total)
