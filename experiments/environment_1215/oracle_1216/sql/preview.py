"""Availability only. No language model calls, question/answer printing or scores."""
from panel import *
a=make('test')
keys=['title','question','content']
for k in keys:
    dev={r['info'][k] for r in rows(root.parent/'h3/candidates.jsonl')}
    assert not any(t['info'][k] in dev for t in a)
ops=['AVG','SUM','MAX','MIN','COUNT','select']
counts=collections.Counter(q['info']['op'] for q in a)
used=set()
panel=collections.defaultdict(list)
for op in ops:
    for r in a:
        if r['info']['op']!=op:continue
        x={r['info'][k] for k in keys}
        if x&used:continue
        used|=x
        panel[op].append(r)
print('pre-MySQL weights on eligible questions', {k:round(counts[k]/len(a),5) for k in ops})
print('independent sets, aggregate strata first',[(k,len(v)) for k,v in panel.items()])
print('before review, effective n equal draws 16 per op, natural', 16/sum((counts[k]/len(a))**2 for k in ops))
