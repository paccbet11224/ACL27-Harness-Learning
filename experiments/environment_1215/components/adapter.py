"""The unmodified task still runs the environment, history and scoring."""
from types import SimpleNamespace
from src.server.harness.session import FourHookSession
from src.server.tasks.alfworld import ALFWorld

from policy import Harness
from switches import Audit, validate


def bridge(session, tools, limit, keys):
    audit = Audit(keys)
    if not keys:
        return session, audit
    h4 = bool(audit.enabled.intersection('ENALU'))
    switches = SimpleNamespace(
        h2_enabled=h4 or bool(audit.enabled.intersection('RV')),
        h3_enabled='T' in keys, h4_enabled=h4, h5_enabled=h4)
    wrapped = FourHookSession(session, Harness(audit), tools, limit, switches)
    wrapped.h2_prevalidated_actions = 'V' in keys
    return wrapped, audit


class ComponentTask(ALFWorld):
    def __init__(self, keys, **kwargs):
        validate(keys)
        # Suppress the task's automatic second wrapper. Attach exactly one per episode.
        super().__init__(**(kwargs | dict(enabled=False, h2=False, h3=False, h4=False, h5=False)))
        self.keys = keys

    def alfworld_run(self, session, env):
        wrapped, audit = bridge(session, self.base_tools, self.max_step, self.keys)
        score, data, status = super().alfworld_run(wrapped, env)
        if self.keys:
            data['harness_trace'] = wrapped.trace
        for item in data['log']:
            audit.turn = item['round']
            audit.log('env', output=item['output'], executed=item['action'])
        data['component_trace'] = sorted(audit.records, key=lambda e: e['turn'])
        return score, data, status


def make_task(params, keys):
    return ComponentTask(keys, **params)
