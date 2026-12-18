"""Small-panel audits, exhaustive contrasts and grouped same-mixture cross-validation."""
import numpy as np,pandas as pd,itertools,sys
from pathlib import Path
base=Path(__file__).resolve().parent
core=['000','100','001','101','011','111']
plus=core+['R1110','R1111']
panels=[]
edges=[]
def draw(dev,test):
    eq=np.isclose(dev,dev.max(-1,keepdims=True),atol=1e-10,rtol=0)
    return ((eq*test).sum(-1)/eq.sum(-1)).mean(-1)
def choose(dev,test):
    return draw(dev,test)-draw(dev.mean(-2,keepdims=True),test)
def audit(data,name,masks,metric):
    mat=data[data['mask'].isin(masks)].pivot(index=['model','mask'],columns='idx',values=metric).sort_index()
    ms=list(data.model.unique());n=len(ms);k=len(masks)
    assert not mat.isna().any().any()
    x=mat.loc[pd.MultiIndex.from_product([ms,masks])].values.reshape(n,k,-1).astype(float)
    l=x.shape[-1]
    s=x.mean(2)
    types=mat.columns.values//8
    out=[]
    for j in np.unique(types):
        test=types==j
        diff=choose(x[:,:,~test].mean(2),x[:,:,test].mean(2))
        out.extend([diff]*sum(test))
    loo=np.mean(out)
    valid=np.nan
    if min(np.bincount(types))>=2:
        rng=np.random.default_rng(1216);deltas=[]
        for _ in range(20):
            ids=np.arange(l)[None,:]
            test=np.zeros((250,l))
            for j in np.unique(types):
                g=np.flatnonzero(types==j)
                take=max(1,len(g)//4)
                order=np.argsort(rng.random((250,len(g))),axis=1)[:,:take]
                test[np.arange(250)[:,None],g[order]]=1
            dev=1-test;dev/=dev.sum(1,keepdims=True);test/=test.sum(1,keepdims=True)
            deltas.extend(choose(np.einsum('mhi,ri->rmh',x,dev),np.einsum('mhi,ri->rmh',x,test)))
        valid=np.mean(deltas)
    single=s.mean(0).max();oracle=s.max(1).mean()
    dst=dict(panel=name,metric=metric,models=n,arms=k,n=l,shared=100*single,personal=100*oracle,gap=100*(oracle-single),cross_type=100*loo,within_type=100*valid,winners=' '.join(np.array(masks)[np.isclose(s.mean(0),single)]))
    panels.append(dst)
    if metric=='y' and name=='all' and masks==plus:
        tab=pd.DataFrame(100*s,columns=masks,index=ms)
        print(tab.round(2).to_string())
        tab.to_csv(base/(sys.argv[1]+'_matrix.csv'))
    if metric=='y' and masks==plus:
        for a,b in itertools.combinations(core,2):
            if sum(j!=z for j,z in zip(a,b))!=1:continue
            lo,hi=sorted([a,b]);p,q=map(masks.index,[lo,hi])
            for i,j in itertools.combinations(range(n),2):
                i,j=sorted([i,j],key=lambda t:s[t,q]-s[t,p],reverse=True)
                pos,neg=s[i,q]-s[i,p],s[j,q]-s[j,p]
                regret=max(s[i].max()-s[i,q],s[j].max()-s[j,p])
                edges.append(dict(panel=name,lo=lo,hi=hi,first=ms[i],second=ms[j],first_delta=100*pos,second_delta=100*neg,opposite=pos>1e-8 and neg< -1e-8,large=pos>=.05-1e-8 and neg<=-.05+1e-8,worst_regret=regret*100))
if __name__=='__main__':
    v=pd.read_csv(base/'dev.csv',dtype={'mask':str})
    qual=pd.read_csv(base.parent/'sql/quality.csv')
    a=v[~v.model.str.startswith('Llama-3.2')]
    if sys.argv[1]=='pilot':
        assert set(v.idx)==set(range(0,48,8))
    else:assert set(v.idx)==set(range(48))
    for name,d in [('all',v),('qualified',a),('qwen',v[v.model.str.startswith('Qwen')]),('unflagged',a[a.idx.isin(qual[qual.review.isna()].i)])]:
        if d.model.nunique()<2:continue
        for masks in [core,plus]:
            audit(d,name,masks,'y')
            if masks==core:audit(d,name,masks,'normalized')
    tab=pd.DataFrame(panels)
    print(tab.round(3).to_string(index=False))
    tab.to_csv(base/(sys.argv[1]+'_summary.csv'),index=False)
    e=pd.DataFrame(edges)
    print(e.groupby('panel').agg({'opposite':['sum','size'],'large':'sum'}))
    e.to_csv(base/(sys.argv[1]+'_edges.csv'),index=False)
