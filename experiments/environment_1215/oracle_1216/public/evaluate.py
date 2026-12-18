"""Fixed-panel paired inference. All matrices expressed on [0,1]."""
import numpy as np, pandas as pd, itertools, json
from prepare import root,get,policy,weights
from scipy.stats import norm
rng=np.random.default_rng(1216)
def vec(s,ids):return s[...,np.arange(len(ids)),ids].mean(-1)
def residuals(s,ids):return vec(s,ids)[...,None]-s.mean(-2)
def gap(s):return s.max(-1).mean(-1)-s.mean(-2).max(-1)
def bootstrap(t,n):
    out=np.zeros((n,len(t)))
    for b,d in t.groupby('benchmark'):
        codes,labels=pd.factorize(d.group)
        k=len(labels)
        z=rng.multinomial(k,np.full(k,1/k),size=n)[:,codes]
        out[:,d.index]=z/z.sum(axis=1,keepdims=True)/t.benchmark.nunique()
    return out
def scoring(x,w):
    return (w@x.reshape(-1,x.shape[-1]).T).reshape((*w.shape[:-1],*x.shape[:-1]))
def bands(s,boot,ids):
    # max over pairwise absolute errors equals range over the arm errors for each model
    err=boot-s
    width=np.quantile(np.ptp(err,axis=-1).max(-1),.95)
    diff=s[:,:,None]-s[:,None,:]
    def bound(offset):
        return np.maximum(0,(diff+offset).max(1)).mean(0).min()
    r=residuals(s,ids)
    lower=r.min()-np.quantile((residuals(boot,ids)-r).max(-1),.95)
    return bound(-width),bound(width),lower
def holm(p):
    o=np.argsort(p)
    a=np.ones(len(p))
    a[o]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[o]*np.arange(len(p),0,-1)))
    return a
def reversal(m,h,s,boot,ids):
    rows=[]
    for i,j in itertools.combinations(range(len(m)),2):
        a,b=ids[i],ids[j]
        row=dict(model_a=m[i],model_b=m[j],a=h[a],b=h[b])
        ps=[]
        for k,g,l,tag in [(i,a,b,'A'),(j,b,a,'B')]:
            d=s[k,g]-s[k,l]
            p=(1+np.sum(boot[:,k,g]-boot[:,k,l]-d>=d-1e-12))/(len(boot)+1)
            ps.append(p)
            row[tag+'_own_pp']=round(d*100,4)
        row['joint_p']=max(ps)
        rows.append(row)
    df=pd.DataFrame(rows)
    df['holm']=holm(df.joint_p)
    return df
def evalpart(x,t,m,h,plan,tag,do_boot=False):
    ids=[h.index(z) for z in plan['individual']]
    common=h.index(plan['shared'])
    s=scoring(x,weights(t))
    base=s[:,common].mean()
    chosen=vec(s,ids)
    best=s.mean(0).max()
    row=dict(tag=tag,n=len(t),selected=chosen,common=base,delta=chosen-base,best_fixed=best,
             best_id=h[s.mean(0).argmax()],vs_best=chosen-best,oracle=s.max(1).mean(),gap=gap(s))
    if do_boot:
        boot=scoring(x,bootstrap(t,10000))
        lo,hi=np.quantile(residuals(boot,ids)[:,common],[.025,.975])
        row['lo'],row['hi']=lo,hi
        row['gap_lo'],row['gap_hi'],row['vs_best_lcb']=bands(s,boot,ids)
        if tag=='main-confirm':
            df=reversal(m,h,s,boot,ids)
            df.to_csv(root/'reversal.csv',index=False)
            print(df.to_string(index=False))
            tr=s[:,ids]
            pd.DataFrame(tr*100,index=m,columns=m).to_csv(root/'transfer.csv')
            print('paired dev selection vs shared on confirm per model',((np.diag(tr)-s[:,common])*100).round(3))
            print('LOMO fixed policy pp', [round(np.delete(np.diag(tr)-s[:,common],i).mean()*100,2) for i in range(len(m))])
            for b,d in t.groupby('benchmark'):
                v=x[:,:,d.index].mean(2)
                print(b,'top',h[v.mean(0).argmax()])
            pd.DataFrame(s*100,index=m,columns=h).to_csv(root/'confirm.csv')
    return row
def splits(x,t):
    rows=[]
    for frac in [.25,.5,.75]:
        train=np.zeros((1000,len(t)))
        test=np.zeros_like(train)
        for b,d in t.groupby('benchmark'):
            ci,lab=pd.factorize(d.group)
            g=rng.random((len(train),len(lab))).argsort(1)[:,:int(len(lab)*frac)]
            sel=np.zeros((len(train),len(lab)))
            sel[np.arange(len(sel))[:,None],g]=1
            for w,z in [(train,sel[:,ci]),(test,1-sel[:,ci])]:
                w[:,d.index]=z/z.sum(1,keepdims=True)/t.benchmark.nunique()
        dev=scoring(x,train)
        valid=scoring(x,test)
        def picked(d,v):
            eq=np.isclose(d,d.max(-1,keepdims=True),rtol=0,atol=1e-10)
            return ((eq*v).sum(-1)/eq.sum(-1)).mean(-1)
        delta=picked(dev,valid)-picked(dev.mean(1,keepdims=True),valid)
        rows.append([frac,100*gap(dev).mean(),100*delta.mean(),(delta>0).mean()])
    print('dev fraction, dev apparent gap pp, held-out pp, fraction positive',np.round(rows,4))
if __name__=='__main__':
    plans=json.loads((root/'policies.json').read_text())
    rows=[]
    for sub,plan in plans.items():
        for part in ['dev','confirm',None]:
            m,h,t,a=get(sub,part)
            assert plan['models']==m and plan['arms']==h
            raw=a['y']
            x=np.nanmean(raw,axis=3)
            if part=='dev':assert plan==policy(scoring(x,weights(t)),h,m)
            tag=sub+'-'+str(part or 'all')
            rows.append(evalpart(x,t,m,h,plan,tag,part=='confirm' or (not part and sub=='main')))
            if sub!='main': continue
            if not part:splits(x,t)
            if part=='confirm':
                ids=[h.index(z) for z in plan['individual']]
                common=h.index(plan['shared'])
                for k in ['calls','tokens','cost_usd','agent_s','output_tokens']:
                    v=a[k]
                    r=np.nanmean(v,axis=-1)
                    z=scoring(r,weights(t))
                    print('meter',k,'missing attempts',np.isnan(v).sum(),'policy vs shared',vec(z,ids),z[:,common].mean())
            if part!='dev':
                for b,d in t.groupby('benchmark'):
                    rows.append(evalpart(x[:,:,d.index],d.reset_index(drop=True),m,h,plan,tag+'-'+b))
                for i in range(3):
                    v=raw[:,:,:,i]
                    for fill in ([0,1] if np.isnan(v).any() else [0]):
                        rows.append(evalpart(np.nan_to_num(v,nan=fill),t,m,h,plan,f'{tag}-try{i+1}-fill{fill}'))
    d=pd.DataFrame(rows)
    for c in set(d)-{'n','tag','best_id'}:d[c]*=100
    d.round(5).to_csv(root/'results.csv',index=False)
    print(d.round(3).to_string(index=False))
