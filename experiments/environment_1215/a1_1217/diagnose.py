"""A1 sensitivity only; never use test labels for the rule."""
from select_pairs import *
def decomp():
    data=pd.read_csv(HERE/'pairs.csv',dtype={'a':str,'b':str})
    diff=data.test_a-data.test_b
    p_win=np.where(diff>0,data.p_a,1-data.p_a)
    data['winner_share']=np.where(diff.abs()<1e-12,.5,p_win)
    data['loss']=np.maximum(data.test_a,data.test_b)-data.picked_acc
    data['win_decisive']=np.where(diff.abs()<1e-12,np.nan,p_win-data.tie/2)
    data['lose_decisive']=np.where(diff.abs()<1e-12,np.nan,1-p_win-data.tie/2)
    data['tie_unique']=np.where(diff.abs()<1e-12,np.nan,data.tie)
    cols=['split','tie','winner_share','win_decisive','lose_decisive','tie_unique','loss']
    print('Test ties, pairs per method',np.sum(diff.abs()<1e-12)/4)
    tab=pd.concat({k:v.groupby('method')[cols].mean()*100 for k,v in [('all',data),('strong',data[data.strong==1])]})
    print(tab.round(4).to_string())
    tab.to_csv(HERE/'diagnosis.csv')
    g=data[data.method=='transfer'].copy().sort_values('diff_vs_random_pp')
    q=g.diff_vs_random_pp.to_numpy()
    print('vs random, favorable neutral unfavorable',sum(q>1e-9),sum(abs(q)<=1e-9),sum(q< -1e-9))
    print('contribution (pp): positive sum, negative sum, worst two, other 110 (all denominator 112)',sum(q[q>0])/112,sum(q[q<0])/112,q[:2].sum()/112,q[2:].sum()/112)
    print(g.iloc[[0,1,-1]].to_string(index=False))
    P=g.groupby('model').apply(lambda d: pd.Series({'win':sum(d.diff_vs_random_pp>1e-9),'loss':sum(d.diff_vs_random_pp< -1e-9),'mean_pp':d.diff_vs_random_pp.mean(),'least':d.diff_vs_random_pp.min(),'most':d.diff_vs_random_pp.max()}),include_groups=False)
    print(P)
    x=matrix('dev.csv',48)
    for row in g.iloc[[0,1,-1]].itertuples():
        i=MODELS.index(row.model);a=ARMS.index(row.a);b=ARMS.index(row.b)
        print('target full dev',row.model,row.a,row.b,x[i,a].sum(),x[i,b].sum(),'vs selected mean target diff per 6 questions',round(6*row.margin,4))
def by_draw(D,held,idx,method):
    # Resample all six strata synchronously with replacement, then re-select tasks and score
    # under fixed held-out outcomes. Per-draw exact mean over score ties.
    x=D.reshape(4,8,48)[:,:,idx].transpose(2,0,1,3,4)
    left,right=np.array(PAIRS).T
    diff=x[:,:,left]-x[:,:,right]
    if method=='transfer':
        k=np.abs(diff)
        v=k.sum(1,keepdims=True,dtype=np.int16)-k
    elif method=='variance':
        y=x.sum(2,dtype=np.int16)
        v=-abs(12-y.sum(1,keepdims=True)+y)[:,:,None]
    elif method=='random':
        v=np.zeros((1,1,1,1,8))
    else:
        s=diff.sum((3,4));p=(np.sign(s.sum(1,keepdims=True)-s)+1)*.5
    if method!='history':
        allowed=v==v.max(-1,keepdims=True)
        den=allowed.sum(-1)
        down=((diff==-1)&allowed).sum(-1)/den
        up=((diff==1)&allowed).sum(-1)/den
        z=np.ones((*diff.shape[:3],1))
        for t in range(6):
            nz=np.zeros((*diff.shape[:3],z.shape[-1]+2))
            nz[...,:-2]+=z*down[...,t,None]
            nz[...,1:-1]+=z*(1-up[...,t,None]-down[...,t,None])
            nz[...,2:]+=z*up[...,t,None]
            z=nz
        p=z[...,7:].sum(-1)+.5*z[...,6]
    return (p*held[:,left]+(1-p)*held[:,right]).mean((1,2))*100
def sensitivity():
    from evaluate import load
    _,raw=load()
    held=raw.mean((0,3))
    D=matrix('dev.csv',48).astype(np.int8)
    idx=np.arange(6)[None,:,None]*8+np.random.default_rng(121702).integers(0,8,size=(2000,6,8))
    ref=pd.read_csv(HERE/'summary.csv').query("scope=='all'").set_index('method')
    z={}
    for k in METHODS:
        q=by_draw(D,held,np.arange(48).reshape(1,6,8),k)[0]
        assert np.isclose(q,ref.loc[k,'acc'],atol=1e-10,rtol=0)
        z[k]=np.concatenate([by_draw(D,held,w,k) for w in np.split(idx,40)])
    df=pd.DataFrame(z);df.to_csv(HERE/'dev_resample.csv',index=False)
    for k in METHODS[1:]:
        diff=df.transfer-df[k]
        print('development redraw vs',k,'mean, central 95% range, fraction positive',diff.mean(),np.quantile(diff,[.025,.975]),(diff>1e-10).mean())
if __name__=='__main__':
    decomp()
    sensitivity()
