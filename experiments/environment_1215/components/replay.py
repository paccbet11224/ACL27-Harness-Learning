"""Run from profile1214, in its CPU venv. Reuse the frozen Session without starting HTTP."""
import argparse
import ast
import gzip
import hashlib
import json
from copy import deepcopy
from functools import wraps
from pathlib import Path
from types import SimpleNamespace as NS

import yaml
from src.server.harness import alfworld as upstream
from src.server.harness.session import FourHookSession
from src.server.tasks.alfworld import ALFWorld

HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'reference'
MODELS = ('Qwen2.5-3B-Instruct', 'Qwen3-8B')
IDS = (0, 10, 25, 57, 71, 92)
manifest = {path: sha for sha, path in (line.split() for line in (REF / 'runs.sha256').read_text().splitlines())}
source = Path('alf.py').read_bytes()
assert hashlib.sha256(source).hexdigest() == 'dae795f62f237ff5a20ec1fc2d529ca1d23b4c3aa9fd9459460224fd297751b8'
node, = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'Session']
exec(compile(ast.Module(body=[node], type_ignores=[]), 'alf.py', 'exec'))
params = yaml.safe_load(Path('configs/tasks/alfworld.yaml').read_text())['default']['parameters']
for key in ('data_path', 'config_path', 'prompts_path'):
    params[key] = params[key].replace('/app/', str(Path.cwd()) + '/')


def load(model, i, arm):
    name = f'runs/{model}/{i}_{arm}.json.gz'
    raw = (REF / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest[name]
    row = json.loads(gzip.decompress(raw))
    assert (row['model'], row['idx'], row['arm']) == (model, i, arm)
    return row


def normal(v):
    if isinstance(v, dict):
        return {str(k): normal(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [normal(x) for x in v]
    if isinstance(v, set):
        return sorted(normal(x) for x in v)
    if hasattr(v, '__dict__'):
        return normal({k: val for k, val in vars(v).items() if k != '_audit'})
    return v


def compare(path, actual, expected):
    if type(actual) is type(expected):
        if isinstance(actual, dict):
            if actual.keys() == expected.keys():
                for key in actual:
                    compare(f'{path}.{key}', actual[key], expected[key])
                return
            actual, expected = sorted(actual), sorted(expected)
        elif isinstance(actual, list):
            for j, (a, b) in enumerate(zip(actual, expected)):
                compare(f'{path}[{j}]', a, b)
            if len(actual) == len(expected):
                return
            actual, expected = len(actual), len(expected)
            path += '.length'
        elif actual == expected:
            return
    raise AssertionError(f'{path} got {repr(actual)[:150]} expected {repr(expected)[:150]}')


class Playback:
    def __init__(self, row):
        self.row = row
        self.n = 0
        self.events = 0
        self.action_count = 0
        self.done = set()

    def check(self, key, actual, expected, turn=None):
        t = self.n if turn is None else turn
        label = f"{model}/{self.row['idx']}/{self.row['arm']} turn={t}"
        compare(label + '.' + key, normal(actual), expected)

    def turn_check(self, key, actual):
        self.check(key, actual, self.row['turns'][self.n-1][key])
        self.done.add((self.n, key))

    def post(self, url, json):
        assert url == 'chat/completions'
        self.n += 1
        if self.n > len(self.row['turns']):
            raise AssertionError(f'{model} extra request at {self.n}')
        self.turn_check('request', json)
        response = deepcopy(self.row['turns'][self.n-1]['response'])
        return NS(status_code=200, json=lambda: response)


def instrument(policy):
    def watch(cls, name):
        original = getattr(cls, name)

        @wraps(original)
        def observed(self, *args, **kwargs):
            j = api.events
            api.events += 1
            event = api.row['events'][j]
            t = api.n + (name in ('h4', 'h5', 'h3'))
            def check(key, val):
                api.check(f'events[{j}].{name}.{key}', val, event[key], t)
            check('method', name)
            check('inputs', [args, kwargs])
            check('before', self)
            result = original(self, *args, **kwargs)
            check('after', self)
            check('result', result)
            return result
        setattr(cls, name, observed)

    for name in ('h2', 'h3', 'h4', 'h5'):
        watch(policy.Harness, name)
    watch(policy.ALFWorldHarnessRuntime, 'pre_validate_action')
    rescue = policy.transform_response
    def transform(*args):
        result = rescue(*args)
        api.turn_check('after_rescue', result)
        return result
    policy.transform_response = transform
    orig = FourHookSession._finish_action
    def finish(self, *args):
        result = orig(self, *args)
        api.turn_check('after_h2', result.messages)
        return result
    FourHookSession._finish_action = finish


def verify(task, row):
    global api
    api = Playback(row)
    session = Session(task.tools)  # noqa: F821 - class loaded from the pinned driver
    out = task.sync_start_sample(row['idx'], session)
    data = out.result
    if not data:
        raise AssertionError(f'failed at {model}/{row["idx"]}/{row["arm"]} turn={api.n}')
    api.check('turns', api.n, len(row['turns']))
    api.check('events', api.events, len(row['events']))
    for item in data['log']:
        t = item['round']
        api.check('env', item, row['turns'][t-1].get('env'), t)
        api.done.add((t, 'env'))
    expected = {(i,k) for i, turn in enumerate(row['turns'], 1) for k in turn if k not in ('response','raw')}
    assert api.done == expected, api.done ^ expected
    for key, val in [('hooks', data['harness_trace']), ('init', data['init_prompt']),
                     ('last_history', session.history), ('status', str(out.status)), ('success', int(data['result']))]:
        api.check(key, val, row[key])
    api.audit = data.get('component_trace', [])
    return dict(model=model, id=row['idx'], arm=row['arm'], turns=api.n, events=api.events,
                actions=len(data['log']), success=int(data['result']))


def main():
    global model
    parser = argparse.ArgumentParser()
    parser.add_argument('--official', action='store_true')
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    if args.official:
        policy = upstream
        tasks = {arm: ALFWorld(**(params | dict.fromkeys(['enabled','h2','h3','h4','h5'], arm=='1111')))
                 for arm in ('0000', '1111')}
    else:
        import policy
        from adapter import make_task
        tasks = {arm: make_task(params, keys) for arm, keys in [('0000',''), ('1111','TRVBENALUF')]}
    instrument(policy)
    # Negative control: perturb a copy of one request, never the frozen data.
    model = MODELS[0]
    control = Playback(load(model, 0, '1111'))
    request = deepcopy(control.row['turns'][2]['request'])
    request['messages'][0]['content'] += ' DIFF'
    control.n = 2
    try:
        control.post('chat/completions', request)
    except AssertionError as exc:
        assert 'turn=3.request.messages[0].content' in str(exc)
    else:
        raise RuntimeError('negative control passed unexpectedly')
    rows = []
    if args.audit:
        args.audit.write_text('')
    for model in MODELS:
        for i in IDS:
            for arm, task in tasks.items():
                row = load(model, i, arm)
                summary = verify(task, row)
                rows.append(summary)
                if args.audit and not args.official:
                    with args.audit.open('a') as stream:
                        print(json.dumps(summary | dict(audit=api.audit), ensure_ascii=False), file=stream)
                print(json.dumps(summary), flush=True)
    totals = {k: sum(r[k] for r in rows) for k in ('turns','events','actions','success')}
    assert len(rows) == 24 and totals['turns'] == 619
    print(json.dumps(dict(passed=len(rows), negative_control=True, **totals)))


if __name__ == '__main__':
    main()
