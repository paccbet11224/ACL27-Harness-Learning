"""Fixed rules; no test data. One target profile (48 rows), source outcomes only."""
from features import out, names, short, arms
import pandas as pd
import numpy as np
from itertools import combinations
import hashlib
def load():
    d=pd.read_csv(out/'features.csv',dtype={'mask':str})
    cols=['y','turns','tokens','valid','repeat','recovery']
    x=d.set_index(['model','mask','idx']).loc[pd.MultiIndex.from_product([names,arms,range(48)]),cols].to_numpy().reshape(4,8,48,6)
    assert np.isfinite(x[...,:5]).all()
    x[...,1:3]=np.log1p(x[...,1:3])
    return np.ascontiguousarray(x)
def avg(x):
    n=np.isfinite(x).sum(-1)
    return np.nansum(x,axis=-1)/np.where(n>0,n,np.nan)
def distances(p):
    # one input per model for each implicit probe. Explicit features are per-episode macro means.
    implicit=np.abs(p[:,None,:,:3]-p[None,:,:,:3]).mean(2)
    ex=avg(p[:,:,3:].transpose(0,2,1))
    return np.concatenate([implicit,np.abs(ex[:,None]-ex[None])],-1)
def normalized(d,nsource):
    if nsource<2:return np.zeros(d.shape[:2])
    scale=avg(d[np.triu_indices(nsource,1)].T)
    z=d/np.where(scale>1e-12,scale,np.nan)
    return avg(np.stack([avg(z[...,:3]),avg(z[...,3:])],-1))
def weights(d):
    if len(d)==1:return np.ones(1)
    d=np.array(d)
    assert np.isfinite(d).all()
    z=(d<1e-10).astype(float) if min(d)<1e-10 else d**-2
    return z/z.sum()
def choose(scores):
    return int(np.argmax(np.round(scores,12)))
def predict(hist,prof,tgt):
    # hist [source,arm,question], prof [source,question,feature], tgt [question,feature].
    assert tgt.shape==(48,6)
    rel=hist.mean(-1)-hist.mean((1,2))[:,None]
    n=len(hist)
    delta=distances(np.concatenate([prof,tgt[None]]))
    d=normalized(delta,n)[-1,:n]
    acc=np.abs(prof[:,:,0].mean(-1)-tgt[:,0].mean())
    w=weights(d)
    eq=np.ones(n)/n
    near=np.isclose(d,d.min(),rtol=0,atol=1e-12)
    wd={'global':eq,'accuracy':.75*weights(acc)+.25*eq,'profile':.75*w+.25*eq,
        'nearest':near/near.sum(),'raw':w,'no_recovery':.75*weights(normalized(delta[:,:,:5],n)[-1,:n])+.25*eq}
    return {method:(v@rel,v) for method,v in wd.items()},d
def folds():
    for j in range(4):
        yield 'main',j,[i for i in range(4) if i!=j]
        yield 'family',j,[i for i in range(4) if (i==3)!=(j==3)]
        if j!=0:yield 'no3B',j,[i for i in range(1,4) if i!=j]
def run(x,target,j,p,hist):
    return predict(x[hist,:,:,0],x[hist,p],target[j,p])
if __name__=='__main__':
    x=load()
    records=[]
    pairs=[]
    for p,probe in enumerate(arms):
        sd=normalized(distances(x[:,p]),4)
        for i,j in combinations(range(4),2):
            pairs.append(dict(probe=probe,i=i,j=j,distance=sd[i,j]))
        for split,j,hist in folds():
            z,dist=run(x,x,j,p,hist)
            # Poison all non-observed target cells and assert prediction invariance.
            q=x.copy();q[j]=np.nan;q[j,p]=x[j,p]
            alt,ad=run(q,q,j,p,hist)
            assert j not in hist and np.array_equal(dist,ad)
            for key,(score,w) in z.items():
                assert np.allclose(w.sum(),1.) and np.min(w)>=0
                assert np.array_equal(score,alt[key][0])
                records.append(dict(split=split,target=short[j],probe=probe,method=key,choice=arms[choose(score)],
                    ties=int((np.round(score,12)==np.round(score.max(),12)).sum()),
                    **dict(zip(arms,score)),**{'w_'+short[i]:v for i,v in zip(hist,w)},**{'d_'+short[i]:v for i,v in zip(hist,dist)}))
    t=pd.DataFrame(records)
    print('invariance checks passed',len(t))
    print(t.query("split=='main' and probe=='111'")[['target','method','choice','ties']+['w_'+s for s in short]].round(3).to_string(index=False))
    print(t.query("split=='main' and method=='profile'").pivot(index='probe',columns='target',values='choice').to_string())
    t.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'pair_distances.csv',index=False)
    files=['PLAN.md','features.py','predict.py','features.csv','predictions.csv','pair_distances.csv']
    (out/'predictions.sha256').write_text(''.join(hashlib.sha256((out/v).read_bytes()).hexdigest()+'  '+v+'\n' for v in files))
