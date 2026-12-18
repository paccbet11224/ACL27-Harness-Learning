"""Finite offline proxy: four seeds followed by identical greedy single-bit search.
Not the generative RSI experiment. All solver costs include probes. No new solver calls.
"""
from replay import *
def alf():
    rows=pd.concat([pd.read_json(f,lines=True) for f in Path('alfout').glob('alf_*.jsonl')])
    assert len(rows)==960 and not rows.duplicated(['model','arm','idx']).any()
    assert rows.groupby('idx').goal_hash.nunique().max()==1
    assert set(rows.status)<={'SampleStatus.COMPLETED','SampleStatus.AGENT_INVALID_ACTION','SampleStatus.TASK_LIMIT_REACHED'}
    assert set(rows.arm)=={f'C_{i:04b}' for i in range(16)}
    assert rows.groupby(['model','arm']).idx.nunique().eq(20).all() and rows.idx.nunique()==20
    assert rows.groupby('model').size().eq(320).all()
    rows.sort_values(['model','arm','idx'],inplace=True)
    rows.groupby(['model','arm']).agg(n=('success','size'),acc=('success','mean'),turns=('steps','mean'),prompt=('prompt_tokens','mean'),completion=('completion_tokens','mean'),no_calls=('tool_calls',lambda x:(x==0).sum())).to_csv('alf_cells.csv')
    piv=rows.pivot_table(index='model',columns='arm',values='success')
    print(piv.to_string())
    stats=[]
    for name,d in rows.groupby('model'):
        for ix in range(4):
            bit=d.arm.str[ix+2]=='1'
            z=d.groupby(['idx',bit]).success.mean().unstack()
            dif=(z[True]-z[False]).to_numpy()
            lo,hi=np.quantile(np.random.default_rng(1214).choice(dif,(10000,len(dif))).mean(1),[.025,.975])
            stats.append(dict(model=name,layer='H'+str(ix+2),off=z[False].mean(),on=z[True].mean(),effect=dif.mean(),lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv('alf_effects.csv',index=False)
    indices=rows.drop_duplicates('idx').sort_values('idx')
    kinds=indices.kind.values
    rng=np.random.default_rng(1214)
    splits=[]
    for s in range(100):
        # Paired complementary 10/10, stratify all six kinds.
        groups=[rng.permutation(np.flatnonzero(kinds==v)) for v in sorted(set(kinds))]
        odd=rng.permutation([j for j,g in enumerate(groups) if len(g)%2])
        dev=rng.permutation(np.concatenate([g[:len(g)//2+int(j in odd[:len(odd)//2])] for j,g in enumerate(groups)]))
        tst=rng.permutation(np.setdiff1d(range(20),dev))
        assert len(dev)==len(tst)==10
        splits.extend([(dev,tst),(tst,dev)])
    return 'ALF',list(piv.index),rows.success.values.reshape(3,16,20),rows.prompt_tokens.values.reshape(3,16,20),splits

def proxy(domain,models,x,tokens,splits):
    rng=np.random.default_rng(1214)
    for i,m in enumerate(models):
        tr=orig.get_train_indices(models,i,'LOFO_strict')
        pr=cap.estimate_priors(x[tr],tokens[tr],'structured_m1')
        pop=int(pr['mu'].argmax())
        hist=x[tr].mean(2)
        direct=hist.argmax(1)
        y=x[i];tok=tokens[i]
        for s,(dev,test) in enumerate(splits):
            dv=rng.permutation(dev)
            score=y[:,test].mean(1)
            top=np.argsort(-pr['mu'])
            tbest=top[y[:,dv].mean(1)[top].argmax()]
            r=cap.run_structured_cap(pr,y,tok,dv,8,'cost_kg','two_stage',rng=rng)
            assert len(r['probe_arms'])==8
            # First three dev items reserved for probes. Two disjoint batches of 3 for local changes.
            seeds=[('scratch',0,0,0),('full',15,0,0),('pop',pop,0,0),('cap',r['arm'],8,r['probe_tokens'])]
            for j,id_ in enumerate(direct):
                seeds.append(('direct',int(id_),0,0))
            for j,(method,seed,b,ptok) in enumerate(seeds):
                cur=seed
                for stage in range(3):
                    if stage:
                        ids=dv[3*stage:3*stage+3]
                        candidates=[cur]+[cur^bit for bit in (8,4,2,1)]
                        assert len(ids)==3
                        values=y[candidates][:,ids].mean(1)
                        cur=candidates[int(values.argmax())]
                        b+=len(candidates)*len(ids)
                        ptok+=tok[candidates][:,ids].sum()
                    yield dict(domain=domain,model=m,split=s,method=method,stage=stage,initial=seed,arm=cur,acc=score[cur],episodes=b,prompt_tokens=ptok,pop=score[pop],oracle=score.max(),half=score[tbest],switch=float(seed!=pop),pop_full=y[pop].mean(),oracle_full=y.mean(1).max())
def run(datasets):
    frame=pd.DataFrame(v for data in datasets for v in proxy(*data))
    frame.to_csv('proxy_raw.csv.gz',index=False)
    per=frame.groupby(['domain','model','method','stage']).mean(numeric_only=True)
    per.to_csv('proxy_models.csv')
    avg=per.groupby(['domain','method','stage']).mean(numeric_only=True)
    avg.to_csv('proxy.csv')
    print(avg[['acc','episodes','prompt_tokens','oracle','half','switch','pop_full','oracle_full']].round(4).to_string())
if __name__=='__main__':
    name,m,x,t,base,splits=next(load())
    data=[(name,m,x,t,splits)]
    if '--db' not in __import__('sys').argv:data.append(alf())
    run(data)
