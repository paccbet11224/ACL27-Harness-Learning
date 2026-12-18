from inspect_extended import inspect
from analysis import *
import copy,gzip
def identical(ins):
    for (m,i,k),item in ins.items():
        for l in plus:
            if (m,i,l) not in ins or l==k:continue
            if k.startswith('R') or l.startswith('R'):
                if sorted([k,l])==['111','R1111']:assert item==ins[m,i,l]
                continue
            x,y=[copy.deepcopy(t) for t in [item,ins[m,i,l]]]
            for j in range(3):
                if k[j]==l[j]:continue
                if not j:assert x.pop('tools')!=y.pop('tools')
                else:assert x['messages'][j-1].pop('content')!=y['messages'][j-1].pop('content')
            assert x==y,(m,i,k,l)
def one(rep):
    trial='confirm'+str(rep);folder=root/'runs/msq4cuda'/trial
    task=[json.loads(l)['entry'] for l in (root/'confirm.jsonl').read_text().splitlines()]
    plan=json.loads((root/'choices.json').read_text())['eight']
    expected=set(itertools.product(models,range(96),plus))
    for m,p in zip(models,plan['individual']):
        if p==plan['shared']:continue
        expected.update(itertools.product([m],range(96,480),[p,plan['shared']]))
    rows=[];ins={}
    for p in sorted(folder.glob('*/*.json.gz')):
        rec,inp=inspect(p,task)
        rows.append(rec)
        ins[rec['model'],rec['idx'],rec['mask']]=inp
    assert len(rows)==len(ins)==len(expected)==5376 and expected==set(ins)
    identical(ins)
    f=pd.DataFrame(rows)
    assert (f.rechecked==f.submitted).all() and not ((f.y==1)&(f.submitted==0)).any()
    print(trial,len(rows),'verified',int(f.submitted.sum()),'submissions',int(f.overflow.sum()),'context errors',int(f.limit.sum()),'turn limit')
    f.to_csv(root/(trial+'_all.csv'),index=False)
    f[f.idx<96].to_csv(root/(trial+'.csv'),index=False)
if __name__=='__main__':
    for rep in [1,2,3]:one(rep)
