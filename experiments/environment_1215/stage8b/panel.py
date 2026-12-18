"""Matched-model diagnostics across all four arms. Resample by table within task type."""
from pathlib import Path
import numpy as np
from collections import Counter
import json,csv,itertools,hashlib
from legacy import pick_stratified_tasks
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'episodes.csv').open()))
models=sorted({t['model'] for t in rows})
arms=['0011','0111','0010','0110']
assert len(models)==2
tasks=dict(pick_stratified_tasks(root/'standard.jsonl'))
data=list(map(json.loads,(root/'standard.jsonl').open()))
def table(i):
    return json.dumps(data[i]['table']['table_info'],sort_keys=True)
assert len(set(map(table,tasks)))==len(tasks)==40
r={(t['model'],int(t['idx']),t['arm']):t for t in rows}
assert len(rows)==len(r)
missing=[key for key in itertools.product(models,tasks,arms) if key not in r]
assert len(missing)<5,missing
ids=[i for i in tasks if all((m,i,a) in r for m in models for a in arms)]
print('arms',arms,'models',models,'missing',missing,'common',len(ids))
def panel(keys,extra):
    mat=np.array([[[int(r[m,i,a]['correct']) if (m,i,a) in r else extra[m,i,a] for a in arms] for m in models] for i in keys])
    wins=mat.sum(0)
    best=wins.max(1).sum()
    shared=wins.sum(0).max()
    print('imputed',list(extra.values()),'wins',wins.tolist(),'best,shared,gap (pp)',np.round(np.array([best,shared,best-shared])*50/len(keys),3))
    return mat
x=panel(ids,{})
for v in itertools.product([0,1],repeat=len(missing)):panel(tasks,dict(zip(missing,v)))
def effects(x):
    a,b=x[:,:,1]-x[:,:,0],x[:,:,3]-x[:,:,2]
    return np.c_[a,a[:,1]-a[:,0],b,b[:,1]-b[:,0],a-b,(a-b)[:,1]-(a-b)[:,0]]
rng=np.random.default_rng(815)
def boot(x,keys):
    d=effects(x)
    sample=np.hstack([rng.choice(ind,(20000,len(ind))) for k in sorted(set(tasks.values())) if (ind:=[n for n,i in enumerate(keys) if tasks[i]==k])])
    ci=np.quantile(d[sample].mean(axis=1),[.025,.975],axis=0)
    print('Rows H5 on, H5 off, on - off. Columns 3B, 4B, 4B - 3B (pp; marginal bootstrap intervals)')
    for i in range(0,9,3):
        print('  ',np.round(np.c_[d.mean(0),ci.T][i:i+3]*100,2).tolist())
boot(x,ids)
for group,select in [('aggregate',lambda k:k.startswith('aggregation')),('writes',lambda k:k in ['UPDATE','INSERT']),('other reads',lambda k:not k.startswith('aggregation') and k not in ['UPDATE','INSERT'])]:
    sub=[j for j,i in enumerate(ids) if select(tasks[i])]
    print(group,len(sub),'net wins, H5=1 then H5=0',effects(x[sub]).sum(0)[[0,1,3,4]])
for m in models:
    print(m)
    for a in arms:
        rr=[r[m,i,a] for i in ids]
        print(a,'wins, turns, prompt, completion, no_tool, sql_failed, limit',*[sum(int(t[col]) for t in rr) for col in ['correct','turns','prompt','completion','no_tool','sql_failed']],sum(t['status']!='completed' for t in rr))
    lost=[i for i in ids if r[m,i,'0011']['correct']=='1' and r[m,i,'0111']['correct']=='0']
    gains=[i for i in ids if r[m,i,'0011']['correct']=='0' and r[m,i,'0111']['correct']=='1']
    for a,ch in [('0111',lost),('0011',gains)]:
        print('failures on',a,'in discordant pairs',ch,'limits',[i for i in ch if r[m,i,a]['status']!='completed'])
