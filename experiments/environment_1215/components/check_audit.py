"""Cross-check the new side-channel against counts inferred in step 5."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
prior = {(r['model'], int(r['id'])): r for r in csv.DictReader(
    (here.parent / 'design/coverage.csv').open()) if r['id'] != 'total'}


def verify(stage):
    evidence = here / 'evidence'
    assert (evidence / f'{stage}.jsonl').read_bytes() == (evidence / 'A.jsonl').read_bytes()
    seen = set()
    total = Counter()
    for r in map(json.loads, (evidence / f'{stage}.audit.jsonl').open()):
        k = r['model'], r['id']
        records = r['audit']
        assert sum(e['component'] == 'env' for e in records) == r['actions']
        if r['arm'] == '0000':
            assert all(e['component']=='env' for e in records)
            continue
        assert k not in seen
        seen.add(k)
        c = Counter()
        for e in records:
            name = e['component']
            if name == 'T':
                c['T'] += e['applied']
            if name == 'R':
                c['R'] += e['rescued']
            if name == 'B':
                c['B'] += e['applied']
            if name == 'V':
                c['V_nonexact'] += e['path'] not in ('exact_match','h4_forced_action')
            if name == 'monitor':
                c['R_missed'] += not e['linked']
                c['native_follow'] += e['linked']
            if name in ('E','N','A') and e['disposition'] == 'selected':
                c[name] += 1
            if name == 'merge':
                assert e['visible'] == e['candidate']
                if e['source'] in ('L','U'):
                    c[e['source']] += 1
            if name == 'F' and e['phase'] == 'apply':
                c['F'] += 1
                c['F_changed'] += e['changed_raw']
        fields = ['T','R','V_nonexact','B','R_missed','native_follow']
        if stage >= 'C':
            fields.extend('ENA')
        if stage >= 'D':
            fields.extend(['L','U','F','F_changed'])
        for key in fields:
            assert c[key] == int(prior[k][key]), (stage,k,key,c[key],prior[k][key])
        total.update(c)
    assert seen == prior.keys()
    print(stage, 'matched', len(seen), dict(total))


if __name__ == '__main__':
    for stage in sys.argv[1:]:
        verify(stage)
