"""Budget, ordering and unseen-item sensitivity. Each control receives the same dev labels."""
from replay import *
from concurrent.futures import ProcessPoolExecutor
def eval_model(args):
    task,ms,x,cost,base,splits,i=args
    db=task=='DB'
    b=8 if db else 5
    origcov='structured_m1' if db else 'lw_shrink'
    tr=orig.get_train_indices(ms,i,'LOFO_strict')
    prior=cap.estimate_priors(x[tr],cost[tr],origcov)
    out=[]
    for sid,(dev,test) in enumerate(splits):
        y=x[i];tok=cost[i]
        score=y[:,test].mean(1)-base[i,test].mean()
        row=dict(task=task,domain='DB' if db else 'CMU',model=ms[i],split=sid)
        legacy=cap.run_structured_cap(prior,y,tok,dev,budget=b,policy='cost_kg',mode='two_stage')
        row['stored_order']=score[legacy['arm']]
        row['actual_budget']=len(legacy['probe_arms'])
        row['first_id']=dev[0]
        # No historical scores on held-out items in this protocol
        mp=cap.estimate_priors(x[tr][:,:,dev],cost[tr][:,:,dev],origcov)
        mx=cap.estimate_priors(x[tr][:,:,dev],cost[tr][:,:,dev],'independent')
        v=y[:,dev];t=tok[:,dev]
        p=mp['mu'];rank=np.argsort(-p)
        row['pop']=score[p.argmax()]
        rng=np.random.default_rng(271828+sid)
        vals=[]
        for rep in range(12):
            order=rng.permutation(len(dev)) if db else np.array(list(permutations(range(3)))[rep%6])
            val={}
            for name,pr,pol in [('cap',mp,'cost_kg'),('random',mp,'random'),('independent',mx,'cost_kg')]:
                if not db and rep>=6 and name!='random':
                    val[name]=vals[rep-6][name]
                    continue
                r=cap.run_structured_cap(pr,v,t,order,budget=b,policy=pol,mode='two_stage',rng=rng)
                probes=r['probe_arms'][:]
                if len(probes)==b:best=r['arm']
                else:
                    assert len(probes)==b-1
                    probes.append(next(a for a in np.argsort(-r['mu_post']) if probes.count(a)<len(order)))
                    obs=[]
                    for j,a in enumerate(probes):
                        q=order[probes[:j].count(a)]
                        obs.append((a,q,v[a,q]))
                    best=cap.gp_posterior_sequential(pr['mu'],pr['Sigma'],pr['Sigma_noise'],obs,pr['task_diff'])[0].argmax()
                val[name]=score[best]
            val['top3']=score[rank[:3][np.argmax(v[rank[:3],order[0]])]]
            val['screen']=score[rank[:b][np.argmax(v[rank[:b],order[0]])]]
            vals.append(val)
        row.update({a:np.mean([r[a] for r in vals]) for a in vals[0]})
        out.append(row)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        df=pd.DataFrame(r for result in pool.map(eval_model,[(*d,i) for d in load() for i in range(len(d[1]))]) for r in result)
    df.to_csv('audit.csv',index=False)
    print(df.groupby('domain').mean(numeric_only=True).round(5).to_string())
    for name,g in df.groupby('domain'):
        h=g.groupby('model').mean(numeric_only=True)
        for method in ('pop','random','screen','top3','independent'):
            z=h.cap-h[method]
            print(name,'cap minus',method,z.mean(),np.quantile(np.random.default_rng(1214).choice(z,(20000,len(z))).mean(1),[.025,.975]))
