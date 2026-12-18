"""Sensitivity to the trial number and exact diagonal treatment in simultaneous bands."""
from prepare import get,weights,root
from evaluate import scoring,bootstrap,gap
import numpy as np,pandas as pd
def chosen(ds,vs):
    eq=np.isclose(ds,ds.max(-1,keepdims=True),atol=1e-10,rtol=0)
    return ((eq*vs).sum(-1)/eq.sum(-1)).mean()
def gain(ds,vs):
    return chosen(ds,vs)-chosen(ds.mean(0,keepdims=True),vs)
def optimists(ds,vs):
    return chosen(ds,vs)-vs.mean(0).max()
def refined(s,b):
    # e = sample minus population. For any assignment of models to systems a
    # and shared h, |mean_m e(m,a_m)-e(m,h)| is at most this maximum.
    e=b-s
    up=e.mean(1).max(1)-e.min(2).mean(1)
    down=e.max(2).mean(1)-e.mean(1).min(1)
    simultaneous=np.quantile(np.maximum(up,down),.95)
    cell=np.quantile(np.ptp(e,axis=2).max(1),.95)
    d=s[:,:,None]-s[:,None,:]
    width=cell*(1-np.eye(s.shape[1]))
    f=lambda t:t.max(1).mean(0).min()
    assert abs(f(d)-gap(s))<1e-10
    print('Gap, exact self comparator bands, policy bands (pp)',np.round(100*np.array([gap(s),f(d-width),f(d+width),max(0,gap(s)-simultaneous),gap(s)+simultaneous]),3))
if __name__=='__main__':
    rows=[]
    for part in ['dev','confirm',None]:
        m,h,t,a=get('main',part)
        raw=a['y']
        z=scoring(np.nanmean(raw,axis=3),weights(t))
        print(part,'missing',np.isnan(raw).sum())
        refined(z,scoring(np.nanmean(raw,axis=3),bootstrap(t,20000)))
        for fill in ([0,1] if np.isnan(raw).any() else [0]):
            runs=np.nan_to_num(raw,nan=fill)
            for i in range(3):
                train=scoring(np.delete(runs,i,axis=3).mean(-1),weights(t))
                test=scoring(runs[:,:,:,i],weights(t))
                rows.append(dict(part=part or 'all',fill=fill,held=i+1,train=gap(train),test=gain(train,test),vs_strong=optimists(train,test)))
    f=pd.DataFrame(rows)
    f[['train','test','vs_strong']]*=100
    print(f.round(4).to_string(index=False))
    print(f.groupby(['part','fill'])[['train','test','vs_strong']].mean().round(4))
    f.to_csv(root/'fixed.csv',index=False)
