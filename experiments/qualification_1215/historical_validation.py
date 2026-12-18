"""Independent directional check using the existing ALF/DB full factorial panels.
Treatment on minus treatment off averaged over all matched backgrounds.
"""
from design import *
import pandas as pd,numpy as np
from itertools import product
df=pd.read_csv('historic.csv',dtype={'arm':str})
rr=[]
for b,g in df.groupby('bench'):
    ms=sorted(g.model.unique())
    ar=sorted(g.arm.unique())
    items=g[['idx','kind']].drop_duplicates().sort_values('idx').reset_index(drop=True)
    table=g.pivot(index=['model','arm'],columns='idx',values='success').loc[list(product(ms,ar)),items.idx]
    x=table.values.reshape(len(ms),16,-1)*100.
    rng=np.random.default_rng(1215)
    splits=[]
    for seed in range(500):
        order=[rng.permutation(a) for a in items.groupby('kind').indices.values()]
        ii=np.concatenate([a[:len(a)//2] for a in order])
        jj=np.setdiff1d(np.arange(len(items)),ii)
        if b=='alf':
            idx=rng.permutation(len(items))
            ii,jj=idx[:10],idx[10:]
        splits.extend([(ii,jj),(jj,ii)])
    for j in range(4):
        d=(x[:,[k for k,a in enumerate(ar) if a[j]=='1']]-x[:,[k for k,a in enumerate(ar) if a[j]=='0']]).mean(1)
        dev=d[:,np.array([s[0] for s in splits])].mean(2)
        test=d[:,np.array([s[1] for s in splits])].mean(2)
        i=np.arange(len(splits))
        hi=dev.argmax(0);lo=dev.argmin(0)
        pos=test[hi,i];neg=test[lo,i]
        rev=(dev[hi,i]>0)&(dev[lo,i]<0)
        success=rev&(pos>0)&(neg<0)
        rr.append(dict(bench=b,component='H'+str(j+2),dev_contrast=(dev.max(0)-dev.min(0)).mean(),heldout_contrast=(pos-neg).mean(),reversal_dev=rev.mean(),reversal_both=success.mean(),conditional=success.sum()/rev.sum() if rev.any() else None))
v=pd.DataFrame(rr)
print(v.round(3).to_string(index=False));v.to_csv('historic_reversals.csv',index=False)
