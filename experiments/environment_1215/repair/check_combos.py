"""Check every legal combination on one fixed action script.
Pilot executes all 8 configurations live. Default runs live once, then uses
a checked transition cache for that exact action prefix only.

No model calls. First try a text command, then use tool calls for remaining
actions. On a rejected first command, retry it as a tool call. The policy
must never receive the future commands or reference outcomes.
"""
import argparse
from copy import deepcopy
from types import SimpleNamespace as NS
import json
import time
from corrected import make_task
from branches import call
from replay import Session, params, load, MODELS
from switches import ALL

row = load(MODELS[1], 0, '1111')
expected = [t['env'] for t in row['turns']]
commands = [item['action'] for item in expected]


class Script(Session):
    def __init__(self, tools):
        super().__init__(tools)
        self.requests = []

    def sync_action(self):
        self.requests.append(deepcopy(self.history))
        i = sum(m['role'] == 'tool' for m in self.history)
        self.turns += 1
        if self.turns > 6:
            raise AssertionError(f'unexpected retry after {i} actions')
        msg = (dict(role='assistant', content=commands[0]) if self.turns == 1
               else call(commands[i], str(self.turns)))
        self.inject(msg)
        return NS(messages=[msg])


def sample(keys, task, env):
    s = Script(task.tools)
    reward, data, status = task.alfworld_run(s, env)
    assert data['init_prompt'] == row['init'], (keys, 'reset')
    assert reward == 1 and str(status) == row['status'], (keys,status)
    assert s.turns == 6 - int('R' in keys), (keys,s.turns)
    assert ('Always call' in s.tools[0]['function']['description']) == ('T' in keys)
    assert [x['action'] for x in data['log']] == commands
    assert [x['observation'] for x in data['log']] == [x['observation'] for x in expected]
    records = data['component_trace']
    assert sum(e['component']=='R' and e['rescued'] for e in records) == int('R' in keys)
    visible = [e for e in records if e['component']=='merge' and e['visible']]
    assert all(e['source'] in keys for e in visible)
    expected_hints = 'EANA'  # Repair restores first search hint even after text rescue.
    assert [e['source'] for e in visible] == [k for k in expected_hints if k in keys], keys
    assert not any(e['component']=='F' and e['phase']=='apply' for e in records)
    for req_index, req in enumerate(s.requests,1):
        delivered = [e['visible'] for e in visible if e['turn'] <= req_index]
        actual = [m['content'] for m in req if m['role']=='user' and m['content'].startswith('Hint:')]
        assert actual == delivered, (keys,req_index,delivered,actual)
    return dict(keys=keys, turns=s.turns, steps=len(data['log']),
                hints=[e['source'] for e in visible], status=str(status))


class Transitions:
    """Memoize only the exact game and prefix already observed in this invocation."""
    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.cache = {}
        self.env = None
        self.prefix = ()

    def reset_env(self, env):
        self.prefix = ()
        if self.env is None:
            self.env = env
            self.cache[()] = deepcopy(self.wrapper.reset_env(env))
        assert env is self.env
        return deepcopy(self.cache[()])

    def step_env(self, env, action):
        assert env is self.env and action == commands[len(self.prefix)]
        self.prefix += (action,)
        if self.prefix not in self.cache:
            self.cache[self.prefix] = deepcopy(self.wrapper.step_env(env, action))
        return deepcopy(self.cache[self.prefix])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    owner = make_task(params, '')
    env = owner.env.create_env(owner.data_files[0])
    transitions = Transitions(owner.env)
    try:
        passed = rejected = turns = steps = 0
        for mask in range(1 << len(ALL)):
            keys = ''.join(k for i,k in enumerate(ALL) if mask & (1 << i))
            legal = ('B' not in keys or 'V' in keys) and (
                'F' not in keys or ('V' in keys and any(k in keys for k in 'EAUL')))
            try:
                task = make_task(params, keys)
            except ValueError:
                if legal:
                    raise
                rejected += 1
                continue
            assert legal, keys
            if args.pilot and keys not in ('', 'R', 'ENA', 'T', 'V', 'VB', 'TRVBENA', ALL):
                continue
            if not args.pilot:
                task.env = transitions
            result = sample(keys, task, env)
            passed += 1
            steps += result['steps']
            turns += result['turns']
            print(json.dumps(result),flush=True)
        if not args.pilot:
            assert (passed,rejected) == (624,400)
            assert len(transitions.cache) == len(commands) + 1
        print(json.dumps(dict(passed=passed,rejected=rejected,steps=steps,turns=turns,
                              live_games=passed if args.pilot else 1, seconds=round(time.monotonic()-start,2))))
    finally:
        owner.env.close_env(env)


if __name__ == '__main__':
    main()
