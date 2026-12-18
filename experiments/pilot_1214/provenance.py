import json,hashlib
from pathlib import Path
from analyze import *
for b,old in [('db',root.parent/'profile_1214/raw/results_dbbench/db_Qwen3-8B.jsonl'),('alf',root.parent/'profile_1214/alfout/alf_Qwen3-8B.jsonl')]:
    if old.exists():
        rows=list(map(json.loads,old.open()))
        before={r['idx' if b=='alf' else 'task_idx'] for r in rows}
        assert not before.intersection(panel(b).idx)
        print(b,'no shared IDs with prior',len(before))
for p in sorted((root/'out').glob('smoke*.jsonl')):
    s=list(map(json.loads,p.open()))
    assert len(s)==2 and len({x['arm'] for x in s})==2 and {x['arm'] for x in s}=={'1111','0000'},p
    prod=list(map(json.loads,p.with_name(p.name[6:]).open()))
    assert all(any(r['goal_hash']==x['goal_hash'] and x['idx']==r['idx'] and x['arm']==r['arm'] for r in prod) for x in s)
s=list((root/'out').glob('smoke*.jsonl'))
print(len(s)*2,'smoke rows excluded');assert len(s)==15
