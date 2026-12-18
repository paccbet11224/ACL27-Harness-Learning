import json,glob
from pathlib import Path
import pandas as pd,numpy as np
for prefix in ('','masked_'):
    d=pd.read_csv(prefix+'local_rounds.csv')
    assert len(d)==1200 and d.groupby(['split','model','method']).size().eq(4).all()
    final=d.query('stage==3')
    repeated=sum('repeated' in p for h in final.history for p in json.loads(h))
    print(prefix,'repeats',repeated,'distinct prompts',len(glob.glob(prefix+'proposal_cache/*.json')))
    if prefix:
        assert repeated==0 and (final.episodes==final.probe+28).all()
        assert all(len({p["proposal"] for p in json.loads(h)})==3 for h in final.history)
    print(final.groupby(['model','method']).acc.mean().unstack().round(4))
    print(d.groupby(['method','stage']).acc.mean().unstack().round(4))
    print(final.groupby('method').solver_tokens.mean().round(1))
assert len(pd.read_csv('alf_cells.csv'))==48
assert len(pd.read_csv('audit.csv'))==2280
assert pd.read_csv('alf_cells.csv').n.eq(20).all()
assert all(v['solver']['infra_errors']==0 for k,v in json.load(open('cost.json')).items() if k!='reference')
print('verified')
