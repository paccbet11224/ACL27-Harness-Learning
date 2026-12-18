"""Feed fixed public histories to policy hooks. Does not estimate counterfactual rewards."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from policy import Harness
from switches import Audit, ALL

ref = Path(__file__).resolve().parent.parent / 'reference'
counts = Counter()
for path in sorted((ref/'runs').glob('*/*_1111.json.gz')):
    row = json.load(gzip.open(path))
    events = row['events']
    before = hashlib.sha256(json.dumps(events).encode()).hexdigest()
    for mask in range(1024):
        keys = ''.join(k for i,k in enumerate(ALL) if mask & (1 << i))
        try:
            a = Audit(keys)
        except ValueError:
            continue
        counts['episode_configs'] += 1
        h = Harness(a)
        active = bool(a.enabled.intersection('ENALU'))
        for e in events:
            name = e['method']
            if name == 'pre_validate_action':
                continue  # nested in h2
            if name == 'h3' and 'T' not in keys:
                continue
            if name in ('h4','h5') and not active:
                continue
            if name == 'h2' and not (active or a.enabled.intersection('RV')):
                continue
            args, kw = e['inputs']
            result = getattr(h,name)(*args,**kw)
            counts[name] += 1
            if name == 'h2' and not a.enabled.intersection('RV'):
                assert result == args[0]
            if keys == ALL:
                assert result == e['result']
            if h.runtime.force_next_action:
                assert 'F' in keys and a.source in keys
            else:
                assert a.source is None
        for rec in a.records:
            component = rec['component']
            if component == 'merge':
                assert rec['source'] in keys
            if component == 'F' and (rec['phase'] != 'request' or rec['accepted']):
                assert rec['source'] in keys and 'F' in keys
            if component in ('B','T') and rec['applied']:
                assert component in keys
            if component == 'R' and rec['rescued']:
                assert 'R' in keys
            if component == 'V':
                assert (rec['path'] == 'legacy') == ('V' not in keys)
    assert before == hashlib.sha256(json.dumps(events).encode()).hexdigest()
assert counts['episode_configs'] == 12 * 624
print(json.dumps(counts))
