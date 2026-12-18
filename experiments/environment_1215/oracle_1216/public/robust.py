"""Direction sensitivity with project-level swaps, all attempted trials and clean tasks."""
import pandas as pd,numpy as np
from prepare import root,get,weights
from evaluate import holm
m,h,t,v=get('main','confirm')
d=pd.read_csv(root/'trials.csv.gz',low_memory=False)
d['id']=d.model.str.split('/').str[-1]+'@'+d.effort
d=d[d.id.isin(m)&d.task.isin(t.task)].copy()
d['clean']=d.verdict_reason.eq('reward')
d['ok']=d.verdict.eq('pass')
q=d.groupby(['id','harness','task']).agg({'ok':'mean','clean':'min'})
ix=pd.MultiIndex.from_product([m,h,t.task])
allrate=q.ok.reindex(ix).values.reshape(len(m),len(h),len(t))
clean=q.clean.reindex(ix).values.reshape(allrate.shape)
a=np.nanmean(v['y'],axis=-1)
sub=pd.read_csv(root/'selected_reversals.csv')
ci,groups=pd.factorize(t.benchmark+'|'+t.group)
W=weights(t)
out=[]
totals=[]
for r in sub.itertuples():
    i,j=m.index(r.m1),m.index(r.m2)
    f,g=h.index(r.a),h.index(r.b)
    common=clean[i,f]&clean[i,g]&clean[j,f]&clean[j,g]
    wc=np.zeros_like(W)
    if t[common].benchmark.nunique()==2:wc[common]=weights(t[common])
    else:wc[:]=np.nan
    row={'n_both_clean':int(common.sum())}
    for k,u,l,name in [(i,f,g,'first'),(j,g,f,'second')]:
        delta=a[k,u]-a[k,l]
        assert abs(100*delta@W-getattr(r,name))<1e-6
        totals.append(np.bincount(ci,weights=delta*W))
        row[name+'_all_attempts']=100*(allrate[k,u]-allrate[k,l])@W
        row[name+'_both_clean']=100*delta@wc
        for b,s in t.groupby('benchmark'):row[name+'_'+b]=100*delta[s.index].mean()
    out.append(row)
rng=np.random.default_rng(1216)
tally=np.zeros(len(totals))
U=np.array(totals)
for _ in range(100):
    signs=rng.choice([-1,1],(2000,U.shape[1]))
    tally+=np.sum(signs@U.T >= U.sum(1)-1e-12,axis=0)
out=pd.concat([sub,pd.DataFrame(out)],axis=1)
out['swap_joint']=(1+tally.reshape(-1,2).max(1))/200001
out['swap_holm']=holm(out.swap_joint)
out.to_csv(root/'robust.csv',index=False)
print('swap Holm <.05',sum(out.swap_holm<.05))
sel=out[out.holm<.05]
print(sel[['a','b','swap_holm','n_both_clean','first_all_attempts','second_all_attempts','first_both_clean','second_both_clean','first_deep-swe','second_deep-swe','first_terminal-bench-2.1','second_terminal-bench-2.1']].round(3).to_string(index=False))
