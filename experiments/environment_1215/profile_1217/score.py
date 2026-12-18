"""Score frozen predictions; no test outcomes fed to the recommender."""
from features import *
from predict import load,folds
from itertools import combinations, permutations
from scipy.stats import rankdata
from scipy.optimize import linprog
def get_test():
    for l in (out/'predictions.sha256').read_text().splitlines():
        expected,f=l.split()
        assert hashlib.sha256((out/f).read_bytes()).hexdigest()==expected
    dev,confirm=[[json.loads(v)['info'] for v in (src/f).read_text().splitlines()] for f in ('dev.jsonl','confirm.jsonl')]
    for key in ['title','content','question','table']:
        a={u[key] for u in dev};b={u[key] for u in confirm[:96]}
        print(key,'dev',len(a),'test',len(b),'overlap',len(a&b))
        assert not a&b
    assert [r['op'] for r in confirm[:96]]==np.repeat(types,16).tolist()
    mats=[]
    for i in range(1,4):
        f=f'confirm{i}_all.csv'
        check(f)
        d=pd.read_csv(src/f,dtype={'mask':str})
        df=d[d.idx<96]
        assert len(df)==3072
        m=df.set_index(['model','mask','idx']).loc[pd.MultiIndex.from_product([names,arms,range(96)]),'y'].to_numpy().reshape(4,8,96)
        mats.append(m)
    data=np.array(mats)
    check('holdout_matrix.csv')
    assert np.allclose(data.mean((0,3))*100,pd.read_csv(src/'holdout_matrix.csv',index_col=0).loc[names,arms].values)
    return data
def Bweights(n=20000):
    return np.random.default_rng(1217).multinomial(16,[1/16]*16,size=(n,6)).reshape(n,96)/96
def rho(x,y):
    a=rankdata(np.round(x,11));b=rankdata(np.round(y,11))
    return np.corrcoef(a,b)[0,1] if np.ptp(a) and np.ptp(b) else np.nan
def selections():
    v=pd.read_csv(out/'predictions.csv',dtype={'probe':str,'choice':str})
    d={}
    for (s,p,m),t in v.groupby(['split','probe','method']):
        inds=[i for i in range(4) if short[i] in set(t.target)]
        t=t.set_index('target').loc[[short[i] for i in inds]]
        a=np.round(t[arms].values,12)
        assert np.array_equal(np.array(arms)[a.argmax(1)],t.choice)
        d[s,p,m]=a
    return d
def random_baseline(dev):
    # independent comparison only, not a source of information to the profile methods
    rng=np.random.default_rng(1217)
    ids=np.arange(6)*8+rng.integers(8,size=(5000,6))
    a=dev[:,:,ids].sum(-1)
    ties=a==a.max(1,keepdims=True)
    return (ties/ties.sum(1,keepdims=True)).mean(-1)
def evaluate(dev,raw):
    test=raw.mean((0,3))
    pred=selections()
    boot=Bweights()
    rnd=random_baseline(dev)
    reports=[]; details=[]; contrasts=[]
    for split in ['main','no3B','family']:
        ix=[j for s,j,h in folds() if s==split]
        x=raw[:,ix];s=test[ix]
        for p,probe in enumerate(arms):
            methods={m:z for (ss,pp,m),z in pred.items() if ss==split and pp==probe}
            prob={m:np.eye(8)[z.argmax(1)] for m,z in methods.items()}
            for m,z in methods.items():
                a=z==z.max(1,keepdims=True)
                prob[m+'_tie']=a/a.sum(1,keepdims=True)
            prob.update(stay=np.eye(8)[[p]*len(ix)],random=rnd[ix],oracle=np.eye(8)[s.argmax(1)])
            reward={m:np.einsum('rijk,ij->rik',x,q) for m,q in prob.items()}
            for m,q in prob.items():
                r=reward[m]
                acc=r.mean((0,2))
                diff=r-reward['global']
                lo,hi=np.quantile(boot@diff.mean((0,1)),[.025,.975])
                scores=methods.get(m)
                corr=lambda ix2:np.array([rho(a[ix2],b[ix2]) for a,b in zip(scores,s)]) if scores is not None else np.full(len(ix),np.nan)
                rr=corr(np.arange(8))
                unseen=corr(np.arange(8)!=p)
                oracle=s.max(1)
                reports.append(dict(split=split,probe=probe,method=m,acc=100*acc.mean(),gain=100*diff.mean(),lo=100*lo,hi=100*hi,
                   gap=100*(oracle-acc).mean(),rank=rr.mean(),rank7=unseen.mean(),near2=int((oracle-acc<=.02000001).sum()),
                   **{f'gain_r{k+1}':100*f for k,f in enumerate(diff.mean((1,2)))}))
                for b,j in enumerate(ix):
                    details.append(dict(split=split,probe=probe,method=m,target=short[j],choice=arms[q[b].argmax()] if q[b].max()>.999999 else 'mixture',acc=100*acc[b],gain=100*diff[:,b].mean(),oracle=arms[s[b].argmax()],gap=100*(oracle[b]-acc[b]),rank=rr[b],rank7=unseen[b]))
                if m in ['accuracy','stay','random','global','global_tie','nearest']:
                    z=reward['profile']-r
                    a,b=np.quantile(boot@z.mean((0,1)),[.025,.975])
                    contrasts.append(dict(split=split,probe=probe,vs=m,gain=100*z.mean(),lo=100*a,hi=100*b))
    u=pd.DataFrame(reports);t=pd.DataFrame(details)
    u.to_csv(out/'metrics.csv',index=False);t.to_csv(out/'per_model.csv',index=False)
    c=pd.DataFrame(contrasts);c.to_csv(out/'contrasts.csv',index=False)
    print('main 111')
    print(u.query('split=="main" and probe=="111"').round(3).to_string(index=False))
    print(t.query('split=="main" and probe=="111" and method in ["global","profile","accuracy","random","stay"]').round(3).to_string(index=False))
    print(c.query('split=="main" and probe=="111"').round(3).to_string(index=False))
    print('each probe')
    print(u.query('split=="main" and method=="profile"').round(3).to_string(index=False))
    print('all probes')
    print(u.query('method in ["global","accuracy","profile","no_recovery","raw","nearest","random","stay"]').groupby(['split','method'])[['acc','gain','gap','rank','rank7']].mean().round(3))
    print('special')
    print(u.query('split!="main" and method in ["profile","global","accuracy"] and probe=="111"').round(3).to_string(index=False))
def association(test):
    tab=pd.read_csv(out/'pair_distances.csv',dtype={'probe':str})
    scores=[];vec=[]
    pref=np.array([[rho(a,b) for b in test] for a in test])
    pairs=list(combinations(range(4),2))
    for p in arms:
        f=tab[tab.probe==p]
        assert list(zip(f.i,f.j))==pairs
        d=-f.distance.values
        y=np.array([pref[i,j] for i,j in pairs])
        r=rho(d,y)
        perms=[rho(d,[pref[pm[i],pm[j]] for i,j in pairs]) for pm in permutations(range(4))]
        scores.append(dict(probe=p,association=r,p_perm=sum(v>=r-1e-10 for v in perms)/24))
        for (i,j),z,b in zip(pairs,d,y):
            vec.append(dict(probe=p,model_a=short[i],model_b=short[j],distance=-z,rank_corr=b))
    pd.DataFrame(scores).to_csv(out/'association.csv',index=False)
    pd.DataFrame(vec).to_csv(out/'pairs.csv',index=False)
    print(pd.DataFrame(scores).round(3).to_string(index=False))
    print(pd.DataFrame(vec).query('probe=="111"').round(3).to_string(index=False))
def capacity(dev,test):
    # Can candidate c even tie for best under some nonnegative source weights w?
    rows=[]
    for j in range(4):
        h=[k for k in range(4) if k!=j]
        scores=dev[h].sum(-1)
        for i in range(8):
            # maximize margin relative to the strongest other alternative
            M=np.delete(scores.T-scores[:,i],i,axis=0)
            bounds=[(0,1)]*3+[(None,None)]
            res=linprog([0,0,0,-1],A_ub=np.c_[M,np.ones(7)],b_ub=np.zeros(7),A_eq=[[1,1,1,0]],b_eq=[1],bounds=bounds)
            assert res.success
            rows.append(dict(target=short[j],arm=arms[i],attainable=res.x[-1]>=-1e-9,margin=res.x[-1],test=100*test[j,i]))
    v=pd.DataFrame(rows);v.to_csv(out/'capacity.csv',index=False)
    print(v.pivot(index='target',columns='arm',values='margin').round(3).to_string())
    print('optimistic attainable mean',v[v.attainable].groupby('target').test.max().mean())
if __name__=='__main__':
    raw=get_test()
    x=load()[:,:,:,0]
    evaluate(x,raw)
    association(raw.mean((0,3)))
    capacity(x,raw.mean((0,3)))
