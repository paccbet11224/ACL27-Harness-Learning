"""Summarize existing Full logs only. No execution of the task, model or harness."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
ref = here.parent / 'reference'
models = ['Qwen2.5-3B-Instruct', 'Qwen3-8B']
ids = [0, 10, 25, 57, 71, 92]
fields = 'turns T R V_nonexact B E N A L U F F_changed R_follow R_missed native_follow native_missed H5'.split()
manifest = {name: checksum for checksum, name in
            (line.split() for line in (ref / 'runs.sha256').read_text().splitlines())}

def count(model, idx):
    path = ref / 'runs' / model / f'{idx}_1111.json.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[str(path.relative_to(ref))]
    with gzip.open(path) as f:
        run = json.load(f)
    assert (run['model'], run['idx'], run['arm']) == (model, idx, '1111')
    c = Counter(turns=len(run['turns']), T=len(run['hooks']['h3']), H5=len(run['hooks']['h5']))
    h4 = [e for e in run['events'] if e['method'] == 'h4']
    assert len(h4) == c['turns'] - 1
    for event in run['events']:
        if event['method'] == 'pre_validate_action':
            res = event['result']
            if res['reason'] == 'h4_forced_action':
                c['F'] += 1
                assert res['raw_action'] in event['inputs'][0][1]  # direct match without force in these logs
                c['F_changed'] += res['action'] != res['raw_action']
            else:
                c['V_nonexact'] += res['reason'] != 'exact_match'
                c['B'] += res['blocked']
    for i, turn in enumerate(run['turns']):
        native = turn['response']['choices'][0]['message'].get('tool_calls')
        rescue = not native and bool(turn['after_rescue'].get('tool_calls'))
        if rescue:
            assert 'env' in turn
            c['R'] += 1
        if i == len(h4):
            break
        event = h4[i]
        state = event['after']
        assert state['_turn'] == i + 1
        if 'env' in turn:
            group = 'R' if rescue else 'native'
            c[group + '_follow'] += 1
            messages = event['inputs'][0][0]
            tool_id = next(m['tool_call_id'] for m in reversed(messages) if m['role'] == 'tool')
            linked = any(call['id'] == tool_id for m in messages for call in m.get('tool_calls') or [])
            assert linked == state['_observed_this_turn']
            c[group + '_missed'] += not linked
        for hint in event['result']:
            assert run['turns'][i+1]['request']['messages'][-1] == {'role':'user', 'content':hint}
            for line in hint.splitlines():
                if line.startswith('Harness:'):
                    c['L'] += 1
                elif line.startswith('['):
                    c['U'] += 1
                else:
                    rt = state['runtime']
                    sg = (rt['task_ctx']['subgoal_chain'] + ['DONE'])[rt['_subgoal_idx']]
                    assert line.startswith('Hint:') and line == rt['_last_step_hint']
                    if sg in ('FIND', 'GOTO_LAMP'):
                        c['E'] += 1
                    elif sg in ('TAKE','CLEAN','HEAT','COOL','GOTO_DEST','PUT','USE_LAMP','EXAMINE') and 'use:' in line:
                        assert rt['_last_specific_action_hint'] in state['_last_admissible']
                        c['A'] += 1
                    else:
                        assert 'use:' not in line and 'use exactly:' not in line
                        c['N'] += 1
    return c

with (here / 'coverage.csv').open('w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['model', 'id', *fields])
    for model in models:
        rows = [count(model, i) for i in ids]
        for i, row in zip(ids + ['total'], rows + [sum(rows, Counter())]):
            writer.writerow([model, i, *(row[k] for k in fields)])
