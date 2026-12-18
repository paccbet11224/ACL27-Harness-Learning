"""Old complete factorial. Keep protocol, families and item sets separate."""
from design import *
import pandas as pd,numpy as np
from itertools import product
rows=[];effects=[];splits=[]
for b,folder in [('alf','alfout'),('db','raw/results_dbbench')]:
    root=P.parent/'profile_1214'/folder
    for f in sorted(root.glob('*.jsonl')):
        for r in map(json.loads,f.open()):
            rows.append(dict(bench=b,model=r['model'],idx=r.get('idx',r.get('task_idx')),kind=r.get('kind',r.get('task_type')),arm=r['arm'][-4:],success=int(r.get('correct',r.get('success'))),errors=r.get('api_errors',0)))
df=pd.DataFrame(rows)
assert not df.duplicated(['bench','model','idx','arm']).any()
df.to_csv('historic.csv',index=False)
for b,g in df.groupby('bench'):
    ms=sorted(g.model.unique())
    ar=sorted(g.arm.unique())
    items=g[['idx','kind']].drop_duplicates().sort_values('idx').reset_index(drop=True)
    table=g.pivot(index=['model','arm'],columns='idx',values='success').loc[list(product(ms,ar)),items.idx]
    assert not table.isna().values.any() and len(ar)==16
    x=table.values.reshape(len(ms),16,-1)*100.
    for j in range(4):
        d=x[:,[k for k,a in enumerate(ar) if a[j]=='1']]-x[:,[k for k,a in enumerate(ar) if a[j]=='0']]
        for m,y in zip(ms,d):
            effects.append(dict(bench=b,model=m,component='H'+str(j+2),mean=y.mean(),min_bg=y.mean(1).min(),max_bg=y.mean(1).max(),error_rows=int(g[g.model==m].errors.gt(0).sum())))
    rng=np.random.default_rng(1215)
    def value(dev,test):
        own=dev.max(1,keepdims=True)==dev
        pooled=dev.mean(0)
        pool=pooled.max()==pooled
        return (test*own).sum(1)/own.sum(1),test[:,pool].mean(1)
    for seed in range(500):
        order=[rng.permutation(a) for a in items.groupby('kind').indices.values()]
        ii=np.concatenate([a[:len(a)//2] for a in order])
        jj=np.setdiff1d(np.arange(len(items)),ii)
        if b=='alf':
            idx=rng.permutation(len(items))
            ii,jj=idx[:10],idx[10:]
        for i,t in [(ii,jj),(jj,ii)]:
            own,pool=value(x[:,:,i].mean(2),x[:,:,t].mean(2))
            splits.append(dict(bench=b,seed=seed,n=len(i),own=own.mean(),pool=pool.mean(),delta=(own-pool).mean()))
    print(b,x.shape,'oracle gap',x.mean(2).max(1).mean()-x.mean((0,2)).max())
e=pd.DataFrame(effects)
print(e.groupby(['bench','component'])['mean'].agg(['mean','min','max']))
print(pd.DataFrame(splits).groupby('bench').mean())
e.to_csv('historic_effects.csv',index=False)
pd.DataFrame(splits).to_csv('historic_splits.csv',index=False)
