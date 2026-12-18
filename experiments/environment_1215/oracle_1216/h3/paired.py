"""Estimate frozen, actual model-specific policy gain on a larger independent sample."""
from analysis import *
from validation import choices
def estimate(z,w,boot_w):
    # vectorized per-page score difference by model. One zero row is exact.
    gain=z.mean(0)
    g=gain@w
    u=boot_w@gain
    lo,hi=np.quantile(u,[.025,.975])
    # Stratified, studentized normal approximation for a fixed contrast.
    groups=np.r_[np.arange(96)//16,np.arange(384)//64]
    var=sum((w[groups==j]**2).sum()*gain[groups==j].var(ddof=1) for j in range(6))
    return dict(pp=100*g,lo=100*lo,hi=100*hi,se=100*var**.5,h95=100*.75*np.sqrt(2*np.sum(w*w)*np.log(40)),**{m:100*(x@w) for m,x in zip(models,z)})
def load_effects(df,k,h):
    small=df[df.idx<96]
    x=matrix(small,n=96)
    u=x[np.arange(4),k]-x[:,h]
    assert (u[0]==0).all()
    assert len(df)==96*32+384*6
    y=df.pivot(index=['model','mask'],columns='idx',values='y')
    a=np.zeros((4,480))
    for i,(m,j) in enumerate(zip(models,k)):
        if j==h:continue
        a[i]=y.loc[(m,plus[j])].values-y.loc[(m,plus[h])].values
    assert np.isfinite(a).all() and np.array_equal(u,a[:,:96])
    return a
def main():
    k,h=choices(json.loads((root/'choices.json').read_text())['eight'])
    z=np.array([load_effects(pd.read_csv(root/f'confirm{r}_all.csv',dtype={'mask':str}),k,h) for r in [1,2,3]])
    groups=np.r_[np.arange(96)//16,np.arange(384)//64]
    assert z.shape==(3,4,480)
    assert (z[:,0]==0).all()
    out=[]
    for w,tag in [(np.ones(6)/6,'balanced'),(natural,'weighted')]:
        weights=wts(groups,w); draws=boot(groups,w)
        for rep,l in [('main',z.mean(0))]+[(str(i+1),u) for i,u in enumerate(z)]:
            res=estimate(l,weights,draws)
            out.append(dict(distribution=tag,replicate=rep,**res))
    t=pd.DataFrame(out);t.to_csv(root/'paired.csv',index=False)
    print(t.round(3).to_string(index=False))
    g=z.mean(0)
    print('n=96 vs n=384',np.round(np.array([g[:,:96].mean(),g[:,96:].mean()])*100,3))
    tab=pd.DataFrame(100*np.array([g[:,groups==j].mean(1) for j in range(6)]),columns=models,index=ops)
    tab['all']=tab.mean(1)
    print(tab.round(3).to_string())
    tab.to_csv(root/'paired_by_type.csv')
    print('leave one model',100*np.array([np.delete(g,i,0).mean() for i in range(4)]))
    print('leave one op',100*np.array([g[:,groups!=i].mean() for i in range(6)]))
    print('leave one page range',100*np.array([np.delete(g,i,1).mean() for i in range(480)]).min(),100*np.array([np.delete(g,i,1).mean() for i in range(480)]).max())
    print('wins / ties / losses by page',[(g.mean(0)>1e-10).sum(),(abs(g.mean(0))<1e-10).sum(),(g.mean(0)<-1e-10).sum()])
if __name__=='__main__': main()
