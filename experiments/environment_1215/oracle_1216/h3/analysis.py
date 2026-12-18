"""Oracle response surfaces and resampling utilities. Labels in proportions."""
import numpy as np,pandas as pd,sys,itertools,json
from pathlib import Path
from scipy.stats import binomtest,norm
from screen import plus,core,choose
root=Path(__file__).resolve().parent
models=['Qwen2.5-3B-Instruct','Qwen3-4B','Qwen3-8B','Hermes-3-Llama-3.1-8B']
ops=['AVG','SUM','MAX','MIN','COUNT','select']
natural=np.array([183,193,391,383,986,7944])/10080
assert np.isclose(natural.sum(),1)
def matrix(df,n=48,masks=plus,y='y'):
    d=df.pivot(index=['model','mask'],columns='idx',values=y)
    x=d.loc[pd.MultiIndex.from_product([models,masks]),range(n)].values.reshape(len(models),len(masks),n).astype(float)
    assert np.isfinite(x).all()
    return x
def gap(s):return s.max(-1).mean(-1)-s.mean(-2).max(-1)
def order(s):
    return np.round(s,10).argmax(1),np.round(s.mean(0),10).argmax()
def pol(s,k):return s[...,np.arange(len(k)),k].mean(-1)
def diff(s,k):return pol(s,k)[...,None]-s.mean(-2)
def score(x,w):
    return (w@x.reshape(-1,x.shape[-1]).T).reshape((*w.shape[:-1],*x.shape[:-1]))
def compare(s,b,k,h):
    r=diff(s,k);u=diff(b,k)
    ci=np.quantile(u[:,h],[.025,.975])
    e=b-s
    width=np.quantile(np.ptp(e,axis=2).max(1),.95)*(1-np.eye(s.shape[1]))
    contrasts=s[:,:,None]-s[:,None,:]
    f=lambda v:v.max(1).mean(0).min()
    assert abs(f(contrasts)-gap(s))<1e-10
    joint=np.quantile(np.maximum(e.mean(1).max(1)-e.min(2).mean(1),e.max(2).mean(1)-e.mean(1).min(1)),.95)
    return dict(best_single=s.mean(0).max(),best_per_model=s.max(1).mean(),gap=gap(s),gap_low=f(contrasts-width),gap_high=f(contrasts+width),joint_low=max(0,gap(s)-joint),joint_high=min(1,gap(s)+joint),personal=pol(s,k),fixed_shared=s[:,h].mean(),delta=r[h],low=ci[0],high=ci[1],over_strong=r.min(),strong_lcb=r.min()-np.quantile((u-r).max(-1),.95))
def wts(types,dist):
    return np.array([dist[i]/sum(types==i) for i in types])
def boot(types,dist,n=20000):
    g=np.random.default_rng(1216)
    draws=np.zeros((n,len(types)))
    for i,p in enumerate(dist):
        a=types==i
        draws[:,a]=g.multinomial(a.sum(),np.ones(a.sum())/a.sum(),n)*p/a.sum()
    assert np.allclose(draws.sum(1),1)
    return draws
def holm(p):
    order=np.argsort(p)
    out=np.ones(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return out
def reversal(x,masks=plus):
    edges=[]
    for a,b in itertools.combinations(range(6),2):
        if sum(f!=g for f,g in zip(masks[a],masks[b]))!=1:continue
        if masks[b]<masks[a]:a,b=b,a
        for i,j in itertools.permutations(range(len(x)),2):
            edges.append([a,b,i,j])
    return edges
def screen_edges(x):
    s=x.mean(2)
    rows=[]
    for a,b,i,j in reversal(x):
        row=dict(lo=plus[a],hi=plus[b],favours_on=models[i],favours_off=models[j])
        for key,m,f,g in [('on',i,b,a),('off',j,a,b)]:
            d=x[m,f]-x[m,g]
            nz=sum(d!=0);win=sum(d>0)
            row[key+'_wins']=win;row[key+'_loss']=nz-win
            row[key+'_pp']=d.mean()*100
            row[key+'_regret']=(s[m].max()-s[m,f])*100
            row[key+'_p']=binomtest(win,nz,p=.5,alternative='greater').pvalue if nz else 1.
        row['p']=max(row['on_p'],row['off_p'])
        rows.append(row)
    t=pd.DataFrame(rows)
    t['holm']=holm(t.p)
    assert len(t)==84
    t.to_csv(root/'dev_contrasts.csv',index=False)
    good=t[(t.on_pp>0)&(t.off_pp>0)]
    print('directional comparisons, opposite, >=5 both, opposite near row optima within 2 pp, Holm',len(t),len(good),sum((good.on_pp>=5)&(good.off_pp>=5)),sum((good.on_regret<=2)&(good.off_regret<=2)),sum(t.holm<.05))
    print(good.sort_values('p').head(3).round(3).to_string(index=False))
def curves(x,masks,groups,tag):
    g=np.random.default_rng(1216)
    scores=[]
    for train_n in range(1,8):
        train=np.zeros((5000,len(groups)))
        for i in range(6):
            a=np.where(groups==i)[0]
            order=np.argsort(g.random((len(train),len(a))),axis=1)[:,:train_n]
            train[np.arange(len(train))[:,None],a[order]]=1
        d=score(x,train/train.sum(1,keepdims=True))
        v=score(x,(1-train)/(1-train).sum(1,keepdims=True))
        out=choose(d,v)
        top=np.isclose(d,d.max(2,keepdims=True),atol=1e-10,rtol=0)
        selected=((top*v).sum(2)/top.sum(2)).mean(1)
        scores.append(dict(panel=tag,n=train_n*6,train_pp=100*gap(d).mean(),valid_pp=100*out.mean(),over_strong_pp=100*(selected-v.mean(1).max(1)).mean(),positive=(out>1e-9).mean()))
    return scores
def dev(df):
    types=np.arange(48)//8
    table=[];checks=[];policies={}
    for masks,tag in [(plus,'eight'),(core,'six')]:
        x=matrix(df,masks=masks)
        s=x.mean(2)
        k,h=order(s)
        policies[tag]=dict(models=models,arms=masks,individual=[masks[a] for a in k],shared=masks[h])
        print(tag,policies[tag]['individual'],masks[h])
        sets=[('one_model',models,np.arange(4),0),('one_title',list(range(48)),np.arange(48),2),('one_type',ops,types,2)]
        for cat,lab,ids,axis in sets:
            for i,item in enumerate(lab):
                keep=np.where(ids!=i)[0]
                v=np.take(x,keep,axis=axis)
                a=v.mean(2)
                checks.append(dict(panel=tag,omit=cat,name=item,gap=100*gap(a),personal=100*a.max(1).mean(),shared=100*a.mean(0).max(),shared_id=masks[order(a)[1]]))
        table.extend(curves(x,masks,types,tag))
        if tag=='eight':
            pd.DataFrame(s[:,k]*100,index=models,columns=models).to_csv(root/'dev_transfer.csv')
            screen_edges(x)
            s6=x.reshape(4,8,6,8).mean(-1).transpose(2,0,1)
            print('per type gap',np.round(100*gap(s6),2),'mean',round(100*gap(s6).mean(),2))
            print('weighted by test eligible counts',np.round(100*gap(score(x,wts(types,natural))),2))
            print('development bands',compare(s,score(x,boot(types,np.ones(6)/6)),k,h))
    f=pd.DataFrame(table);f.to_csv(root/'dev_curve.csv',index=False);print(f.round(3).to_string(index=False))
    v=pd.DataFrame(checks);v.to_csv(root/'dev_leaveout.csv',index=False);print(v.groupby(['panel','omit']).gap.agg(['min','max']))
    (root/'choices.json').write_text(json.dumps(policies,indent=2))
if __name__=='__main__':
    dev(pd.read_csv(root/'dev.csv',dtype={'mask':str}))
