"""Independent CPU replay using archived model messages and real game resets."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json
import gzip
from pathlib import Path
import sys
import hashlib

import replay
from corrected import make_task

root=Path(__file__).resolve().parent
paths=sorted((root/'runs').glob(sys.argv[1]+'/*.json.gz'))
if not paths:
    raise RuntimeError('no data')
verified=root/'verified'
verified.mkdir(exist_ok=True)
for p in paths:
    result=verified/(p.parent.name+'-'+p.name+'.txt')
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    if result.exists() and result.read_text().split()[0]==sha:
        continue
    row=json.load(gzip.open(p))
    replay.model=row['model']
    expected=iter(row['turns'])
    task=make_task(replay.params,row['keys'],row['version'])
    def post(url,json):
        t=next(expected)
        replay.compare('request',json,t['request'])
        return NS(status_code=200,json=lambda:deepcopy(t['response']))
    replay.api=NS(post=post)
    session=replay.Session(task.tools)
    output=task.sync_start_sample(row['idx'],session)
    data=output.result
    assert data and next(expected,None) is None
    replay.compare('execution',data['log'],[t['env'] for t in row['turns'] if 'env' in t])
    replay.compare('events',data['component_trace'],row['events'])
    replay.compare('hooks',data['harness_trace'],row['hooks'])
    replay.compare('history',session.history,row['last_history'])
    assert int(data['result'])==row['success'] and str(output.status)==row['status']
    result.write_text(f"{sha}  runs/{p.parent.name}/{p.name}\n")
    print(p.parent.name,p.name,len(row['turns']),row['success'],flush=True)
