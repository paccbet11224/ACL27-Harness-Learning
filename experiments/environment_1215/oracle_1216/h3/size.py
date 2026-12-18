"""Planning for a fixed selected policy. No test performance used."""
from analysis import *
def power(df):
    x=matrix(df)
    k,h=order(x.mean(2))
    delta=x[np.arange(4),k].mean(0)[None,:]-x.mean(0)
    assert abs(delta[h].mean()-gap(x.mean(2)))<1e-10
    assert x.shape==(4,8,48)
    if len(set(k))==1:
        print('Assigned same arm to every model. No policy contrast to test.')
        return
    dev=delta.reshape(8,6,8)
    # disjoint pages. Simulate one run per page with pilot residuals.
    g=np.random.default_rng(1216)
    rows=[]
    for effect in [.01,.02,.05]:
        for R in [8,12,16,24,32,48,64,80,96,112,128,144,160,192,256,320,384,512,640,768,1024,1536]:
            counts=power0=bonf=0
            for _ in range(10):
                w=g.multinomial(R,np.ones(8)/8,size=(1000,6))
                vals=np.einsum('nji,kji->nkj',w,dev)/R
                ex2=np.einsum('nji,kji->nkj',w,dev**2)/R
                se=np.sqrt(np.maximum((ex2-vals**2).sum(2)/(R-1),0))/6
                z=(vals-dev.mean(2)).mean(2)+effect
                power0+=np.sum((z[:,h]>norm.ppf(.975)*se[:,h])&(se[:,h]>0))
                bonf+=np.sum(((z>norm.ppf(1-.05/8)*se)&(se>0)).all(1))
                counts+=len(z)
            rows.append(dict(effect=effect,n=R*6,paired=power0/counts,against_eight=bonf/counts,slots_8_estimated_hours_per_run=R*6*32*df.elapsed.mean()/8/3600))
    q=pd.DataFrame(rows)
    q.to_csv(root/'power.csv',index=False)
    print(q[q.n.isin([48,96,192,384,768,1536])].round(3).to_string(index=False))
    for metric in ['paired','against_eight']:
        print(metric,'first grid point with >=80% power',q[q[metric]>=.8].groupby('effect').n.min().to_dict())
    # McNemar directional IUT planning: Bonferroni for 42 pairs, 80% both via 90% per end
    print('two directions, user-threshold scenarios. Normal approximation per arm, agreement leads to zero differences.')
    for d in [.05,.1]:
        for discordance in [.15,.30,.50]:
            n=((norm.ppf(1-.05/42)*np.sqrt(discordance)+norm.ppf(.9)*np.sqrt(discordance-d*d))/d)**2
            print('difference',d,'discordance',discordance,'groups',int(np.ceil(n)))
if __name__=='__main__':power(pd.read_csv(root/'dev.csv',dtype={'mask':str}))
