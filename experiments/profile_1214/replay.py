"""Strict base-architecture cross-fit. Use unnormalized scores so probes do not require free access to H0."""
from pathlib import Path
from itertools import combinations,permutations
import pandas as pd, numpy as np,json
from raw.engine import validate_m3_m4 as orig
from raw.external_audit import evaluate_upgraded_framework as cap
P=Path('raw')
def load():
    m,ids,types,x,cost=cap.load_dbbench(P/'results_dbbench')
    d=pd.concat(pd.read_json(f,lines=True) for f in (P/'results_dbbench').glob('db_*.jsonl'))
    assert len(d)==12*16*40 and not d.duplicated(['model','task_idx','arm']).any()
    print('DB',len(d), 'errors',d.api_errors.sum(),flush=True)
    yield 'DB',m,x,cost,np.zeros((len(m),40)),cap.make_stratified_splits(types,50,42)
    m,t,g,h,_=orig.load_data(P/'results')
    d=pd.concat(pd.read_json(f,lines=True) for f in (P/'results').glob('runs_*.jsonl'))
    d=d[d.harness.isin(orig.CORE_HARNESSES)]
    d=d.groupby(['task','instance_id']).filter(lambda x:len(x)==len(m)*6)
    assert len(d)==3024 and not d.duplicated(['model','task','harness','instance_id']).any()
    print('CMU',len(d),'episodes with API errors',sum(d.api_errors>0),flush=True)
    d.groupby(['model','task']).agg(errors=('api_errors','sum'),affected=('api_errors',lambda x:(x>0).sum())).to_csv('errors.csv')
    for i,task in enumerate(t):
        part=d[d.task==task].sort_values(['model','harness','instance_id'])
        x=part.progress_score.to_numpy().reshape(len(m),6,6)
        assert np.allclose(x[:,1:]-x[:,0:1],g[:,i].transpose(0,2,1))
        cost=part.prompt_tokens.to_numpy().reshape(len(m),6,6)
        yield task,m,x[:,1:],cost[:,1:],x[:,0],[(np.array(dev),np.setdiff1d(range(6),dev)) for dev in combinations(range(6),3)]
def replay(task,ms,x,cost,base,splits):
    db=task=='DB'
    b=8 if db else 5
    k=x.shape[1]
    for i,m in enumerate(ms):
        train=orig.get_train_indices(ms,i,'LOFO_strict')
        pr=cap.estimate_priors(x[train],cost[train],'structured_m1' if db else 'lw_shrink')
        mu=pr['mu']
        pop=mu.argmax()
        ranking=np.argsort(-mu)
        y=x[i]
        # Reproduce the former historical gain-based ordering for the B=5 screen.
        oldmu=(x[train]-base[train,None,:]).mean(2).mean(0)
        oldrank=np.argsort(-oldmu)
        rng=np.random.default_rng(1214+i)
        for s,(dev,test) in enumerate(splits):
            score=y[:,test].mean(1)-base[i,test].mean()
            sel=y[:,dev].mean(1)
            first=dev[0]
            row=dict(domain='DB' if db else 'CMU',task=task,model=m,family=orig.STRICT_ARCH[m],split=s,pop=score[pop],oracle=score.max(),half=score[ranking[sel[ranking].argmax()]],pop_opt=float(score[pop]>=score.max()-1e-10),half_hit=float(score[ranking[sel[ranking].argmax()]]>=score.max()-1e-10),fullgap=y.mean(1).max()-y[pop].mean(),legacy_screen=score[oldrank[:b][(y[oldrank[:b],first]-base[i,first]).argmax()]])
            # Balance CMU probe order across all first items. DB use a seeded shuffle on each split.
            orders=[rng.permutation(dev)] if db else [np.roll(dev,r) for r in range(3)]
            vals=[]
            for dv in orders:
                ans={}
                for pol,name in [('cost_kg','cap'),('random','randcap')]:
                    res=cap.run_structured_cap(pr,y,cost[i],dv,budget=b,policy=pol,mode='two_stage',rng=rng)
                    probes=list(res['probe_arms'])
                    if not db:ans[name+'_4']=score[res['arm']]
                    # Original code rounds odd budgets down. Spend remaining call on the current front-runner.
                    if len(probes)<b:
                        lead=next(j for j in np.argsort(-res['mu_post']) if probes.count(j)<len(dv))
                        probes.append(lead)
                    obs=[]
                    for j,arm in enumerate(probes):
                        idx=dv[probes[:j].count(arm)]
                        obs.append((arm,idx,y[arm,idx]))
                    assert len(set((a,t) for a,t,_ in obs))==len(obs)==b
                    post,_=cap.gp_posterior_sequential(mu,pr['Sigma'],pr['Sigma_noise'],obs,pr['task_diff'])
                    ans[name]=score[post.argmax()]
                    ans[name+'_tokens']=sum(cost[i,a,t] for a,t,_ in obs)
                    ans[name+'_switch']=float(post.argmax()!=pop)
                ids=ranking[:b]
                ans['screen']=score[ids[y[ids,dv[0]].argmax()]]
                ans['screen_tokens']=cost[i,ids,dv[0]].sum()
                # uniform b-subset, no prior, uniform tie-break (exact expectation conditional on subset)
                subsets=[rng.choice(k,b,replace=False) for _ in range(16)] if db else [np.arange(k)]
                ans['random']=np.mean([score[g][y[g,dv[0]]==y[g,dv[0]].max()].mean() for g in subsets])
                vals.append(ans)
            row.update({a:np.mean([v[a] for v in vals]) for a in vals[0]})
            yield row
def summarize(d):
    for key in ('model','family','task'):
        d.groupby(['domain',key]).mean(numeric_only=True).to_csv('by_'+key+'.csv')
    out={}
    for dom,sub in d.groupby('domain'):
        u=sub.groupby('model').mean(numeric_only=True)
        avg=u.mean().dropna().to_dict()
        avg['recovery']=(avg['cap']-avg['pop'])/(avg['oracle']-avg['pop'])
        rng=np.random.default_rng(1214)
        for cmp in ['pop','randcap','random','screen']:
            diff=(u.cap-u[cmp]).to_numpy()
            avg['cap_minus_'+cmp]=[float(diff.mean()),*np.quantile(rng.choice(diff,(20000,len(diff))).mean(1),[.025,.975]).tolist()]
        out[dom]=avg
        print(dom,avg,flush=True)
    Path('replay.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    rows=[]
    for args in load():
        rows.extend(replay(*args))
        print(args[0],len(rows),flush=True)
    d=pd.DataFrame(rows)
    d.to_csv('splits.csv',index=False)
    summarize(d)
