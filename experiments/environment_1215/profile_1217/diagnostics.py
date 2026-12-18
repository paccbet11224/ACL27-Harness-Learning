"""Post-hoc failure checks only. No changes to the locked recommendations."""
from features import *
from predict import load, predict,choose
from score import get_test, rho, Bweights
from itertools import combinations
from fractions import Fraction as F
def possible(values,c):
    # w0,w1,1-w0-w1 >= 0. Intersection of an ordered simplex with seven closed half planes.
    poly=[(F(0),F(0)),(F(1),F(0)),(F(0),F(1))]
    for rival in range(8):
        if c==rival:continue
        v=values[:,c]-values[:,rival]
        def advantage(z):
            a,b=z
            return a*int(v[0])+b*int(v[1])+(1-a-b)*int(v[2])
        nxt=[]
        for x,y in zip(poly,poly[1:]+poly[:1]):
            u,w=advantage(x),advantage(y)
            if u>=0:nxt.append(x)
            if u*w<0:nxt.append(tuple(i+(j-i)*u/(u-w) for i,j in zip(x,y)))
        poly=nxt
    return bool(poly)
def verify(dev,test):
    cap=pd.read_csv(out/'capacity.csv',dtype={'arm':str})
    counts=(dev.sum(-1)).astype(int)
    hist=pd.read_csv(src/'dev_matrix.csv',index_col=0)
    assert np.allclose(counts/48*100,hist.loc[names,arms].values)
    for j in range(4):
        allowed=[possible(np.delete(counts,j,axis=0),c) for c in range(8)]
        assert np.array_equal(allowed,cap[cap.target==short[j]].set_index('arm').loc[arms].attainable)
        print('Exact rational check',short[j],'winner',arms[test[j].argmax()],'attainable',np.array(arms)[allowed],'best reachable',round(test[j,allowed].max()*100,3))
def stability(x,t):
    rng=np.random.default_rng(1712)
    pred=pd.read_csv(out/'predictions.csv',dtype={'probe':str,'choice':str})
    fixed=pred.query("split=='main' and method=='profile' and probe=='111'").set_index('target').loc[short]
    w=fixed[['w_'+j for j in short]].fillna(0).values
    base=np.array([arms.index(p) for p in fixed.choice])
    initial=x[:,:,:,0].mean(-1)
    assert np.array_equal(base,(w@initial).round(12).argmax(-1))
    print('within-model rank reliability dev vs test', [round(rho(v,s),3) for v,s in zip(initial,t)])
    draws=2000
    ids=(np.arange(6)[:,None]*8+rng.integers(0,8,(draws,6,8))).reshape(draws,48)
    rec=np.zeros((draws,4,4),int)
    for u,k in enumerate(ids):
        data=x[:,:,k,:]
        for j in range(4):
            h=[v for v in range(4) if v!=j]
            p,_=predict(data[h,:,:,0],data[h,5],data[j,5])
            rec[u,0,j]=choose(p['profile'][0])
            rec[u,1,j]=choose(p['global'][0])
            rec[u,2,j]=choose(w[j]@data[:,:,:,0].mean(-1))
            rec[u,3,j]=choose(p['profile'][1]@initial[h])
    logs=[]
    for num,m in enumerate(['both','global','source_scores_only','profile_weights_only']):
        for j in range(4):
            z=rec[:,num,j]
            logs.append(dict(varied=m,target=short[j],fraction_unchanged=(z==(choose(np.delete(initial,j,axis=0).mean(0)) if m=='global' else base[j])).mean(),**dict(zip(arms,np.bincount(z,minlength=8)/draws))))
    stats=pd.DataFrame(logs)
    print(stats[['varied','target','fraction_unchanged']].to_string(index=False))
    stats.to_csv(out/'stability.csv',index=False)
    delta=(t[np.arange(4),rec[:,0]]-t[np.arange(4),rec[:,1]]).mean(1)
    print('development-only re-draw, fixed evaluation. Mean delta, percentiles, fraction strictly ahead of global',delta.mean()*100,np.quantile(delta,[.025,.975])*100,(delta>1e-10).mean())
def random_exact(raw):
    # Exact expectation over 8^6 possible stratified samples with uniform tie-breaking.
    data=pd.read_csv(src/'dev.csv',dtype={'mask':str}).set_index(['model','mask','idx']).loc[pd.MultiIndex.from_product([names,arms,range(48)])]
    arr=data[['y','turns','prompt','completion']].values.reshape(4,8,48,4)
    probs=np.zeros((4,8))
    cum=0
    for chunk in range(0,8**6,4096):
        ids=np.arange(6)*8+np.array(np.unravel_index(np.arange(chunk,chunk+4096),[8]*6)).T
        v=arr[:,:,ids,0].sum(-1)
        ties=v==v.max(1,keepdims=True)
        probs+=(ties/ties.sum(1,keepdims=True)).sum(-1)
        cum+=len(ids)
    probs/=cum
    assert np.allclose(probs.sum(1),1)
    tab=pd.read_csv(out/'per_model.csv',dtype={'probe':str,'choice':str})
    win=tab.query("split=='main' and method=='profile' and probe=='111'").set_index('target').loc[short]
    policy=np.eye(8)[[arms.index(c) for c in win.choice]]
    gain=np.einsum('rijk,ij->k',raw,policy-probs)/12
    lo,hi=np.quantile(Bweights()@gain,[.025,.975])
    print('exact stratified draws, random test%, gain pp, CI',cum,100*(raw.mean((0,3))*probs).sum()/4,100*gain.mean(),100*lo,100*hi)
    c=np.array([arr[:,5,:,1:].sum(1),arr[:,:,:,1:].sum((1,2))/8])
    print('expected profile, random per model calls prompt completion',c.mean(1))
    pd.DataFrame(probs,index=short,columns=arms).to_csv(out/'random_exact.csv')
if __name__=='__main__':
    raw=get_test()
    x=load();t=raw.mean((0,3))
    verify(x[:,:,:,0],t)
    random_exact(raw)
    stability(x,t)
