from grid_warm import *
from itertools import combinations
_,ms,x,cost,splits=alf()
summary=[]
for i,m in enumerate(ms):
    y=x[i];tr=orig.get_train_indices(ms,i,'LOFO_strict')
    for sid,(dev,test) in enumerate(splits):
        train=x[tr][:,:,dev]
        nt=cost[tr][:,:,dev]
        pr=cap.estimate_priors(train,nt,'structured_m1')
        ind=cap.estimate_priors(train,nt,'independent')
        rank=np.argsort(-pr['mu'],kind='stable')
        scores=y[:,test].mean(1)
        v=y[:,dev]
        r=dict(model=m,split=sid,oracle=scores.max(),pop=scores[rank[0]],half=scores[rank[np.argmax(v[rank].mean(1))]],full=scores[15],fixed1010=scores[10],
               screen=scores[rank[:8][v[rank[:8],0].argmax()]],top3=scores[rank[:3][v[rank[:3],0].argmax()]])
        rng=np.random.default_rng(1214+sid)
        for name,prior,policy,n in [('cap',pr,'cost_kg',1),('random',pr,'random',12),('independent',ind,'cost_kg',1)]:
            picks=[cap.run_structured_cap(prior,v,cost[i][:,dev],np.arange(3),8,policy,'two_stage',rng=rng) for _ in range(n)]
            r[name]=np.mean([scores[a['arm']] for a in picks])
            r[name+'_tokens']=np.mean([a['probe_tokens'] for a in picks])
        summary.append(r)
d=pd.DataFrame(summary)
tie=pd.read_csv('ties.csv')
assert np.allclose(tie.cap,d.cap)
d.to_csv('alf_controls.csv',index=False)
print(d.groupby('model').mean(numeric_only=True).round(5).to_string())
print(d.mean(numeric_only=True))
for i,m in enumerate(ms):
    # Paired stable single-H4 vs all switches diagnostic.
    print(m,'H4 only vs all W/T/L',[(x[i,2]-x[i,15]==v).sum() for v in (1,0,-1)])
print('top shared arm post hoc',x.mean((0,2)).argmax(),x.mean((0,2)).max(),'oracle',x.mean(2).max(1).mean())
