"""Optional execution-aware H4 for the pinned ALFWorld single-action task."""
from copy import copy
from types import SimpleNamespace

from adapter import ComponentTask
from policy import Harness
from switches import Audit
from src.server.harness.session import FourHookSession
from src.server.tasks.alfworld import ALFWorld


class ExecutionHarness(Harness):
    """Read the last executed action only. All observations still come from the public session."""
    def record(self, action):
        a = self._audit
        if getattr(a, 'pending', None) is not None:
            raise RuntimeError('unconsumed execution')
        a.pending = (self._turn, action)

    def _observe_new_tools(self, history):
        tools = [m for m in history if m.get('role') == 'tool']
        fresh = tools[self._seen_tool_count:]
        a = self._audit
        pending = getattr(a, 'pending', None)
        self._observed_this_turn = False
        if not fresh and pending is None:
            return []
        if len(fresh) != 1 or pending is None or pending[0] != self._turn:
            raise RuntimeError('step and tool observation out of sync')
        obs = fresh[0]
        step, executed = pending
        text = obs.get('content') or ''
        a.pending = None
        self._seen_tool_count = len(tools)
        a.log('monitor', linked=True, read_action=executed, tool_id=obs.get('tool_call_id'),
              executed_turn=step, raw_action=self._pending_raw)
        result = self.runtime.post_step_monitor(
            raw_output=self._pending_raw or executed,
            final_action=executed,
            observation=text.split('AVAILABLE ACTIONS:', 1)[0].strip(),
            admissible=self._admissible([obs]))
        self._observed_this_turn = True
        prompt = result.get('recovery_prompt')
        if prompt:
            show = 'L' in a.enabled
            a.log('L', candidate=prompt, reason=result['audit_reason'],
                  disposition='selected' if show else 'disabled')
            if show:
                return [('L', prompt)]
        return []


class Executions:
    def __init__(self, wrapper, harness):
        self.reset_env = wrapper.reset_env
        self.step = wrapper.step_env
        self.harness = harness

    def step_env(self, env, action):
        output = self.step(env, action)
        self.harness.record(action)
        return output


class CorrectedTask(ComponentTask):
    def alfworld_run(self, session, env):
        if not set(self.keys).intersection('ENALU'):
            return super().alfworld_run(session, env)
        audit = Audit(self.keys)
        h = ExecutionHarness(audit)
        switches = SimpleNamespace(h2_enabled=True, h3_enabled='T' in self.keys,
                                   h4_enabled=True, h5_enabled=True)
        wrapped = FourHookSession(session, h, self.base_tools, self.max_step, switches)
        wrapped.h2_prevalidated_actions = 'V' in self.keys
        # Do not modify the shared task or its environment, even during the call.
        local = copy(self)
        local.env = Executions(self.env, h)
        score, data, status = ALFWorld.alfworld_run(local, wrapped, env)
        data['harness_trace'] = wrapped.trace
        expected = [(v['round'], v['action']) for v in data['log']]
        consumed = [(e['executed_turn'], e['read_action']) for e in audit.records
                    if e['component'] == 'monitor']
        pending = getattr(audit, 'pending', None)
        if pending is not None and pending[0] != h._turn:
            raise RuntimeError('unconsumed nonterminal action')
        if consumed + ([pending] if pending else []) != expected:
            raise RuntimeError('execution audit does not match environment log')
        for item in data['log']:
            audit.turn = item['round']
            audit.log('env', output=item['output'], executed=item['action'])
        data['component_trace'] = sorted(audit.records, key=lambda e: e['turn'])
        return score, data, status


def make_task(params, keys, version='corrected'):
    cls = {'corrected': CorrectedTask, 'official': ComponentTask}[version]
    return cls(keys, **params)
