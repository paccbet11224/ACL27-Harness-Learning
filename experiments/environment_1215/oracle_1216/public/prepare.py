"""Reproduce upstream and construct paired development and held-out tensors."""
import json,hashlib,itertools
import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def build():
    j=json.loads((root/'index.json').read_text())
    for name in ['trials.csv.gz','cells.csv','README.md']:
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==j['files']['results/'+name]['sha256']
    c=pd.read_csv(root/'cells.csv')
    a=pd.read_csv(root/'trials.csv.gz',low_memory=False)
    assert a.trial_id.nunique()==len(a)
    print(j['release'],len(a),a.verdict.value_counts().to_dict(),a.verdict_reason.value_counts().to_dict())
    a=a[a.verdict!='infra-excluded'].copy()
    a['y']=a.verdict.eq('pass').astype(float)
    keys=['model','effort','harness','benchmark']
    assert a.attempt.isin([1,2,3]).all() and not a.duplicated(keys+['task','attempt']).any()
    per_task=a.groupby(keys+['task']).y.mean()
    check=per_task.groupby(keys).mean()
    rates=c.set_index(keys).rate
    assert set(check.index)==set(rates.index) and len(check)==320
    print('score discrepancy',abs(check-rates).max())
    assert abs(check-rates).max()<.000051
    a['variant']=a.model.str.split('/').str[-1]+'@'+a.effort
    a['group']=a.task.where(a.benchmark!='deep-swe',a.task.str.split('-').str[0])
    names=sorted(a.variant.unique()); arms=sorted(a.harness.unique())
    rows=a[['benchmark','task','group']].drop_duplicates().sort_values(['benchmark','task'])
    rows['part']='confirm'
    for b,v in rows.groupby('benchmark'):
        gs=sorted(v.group.unique(),key=lambda g:sha('oracle1216|'+b+'|'+g))
        rows.loc[(rows.benchmark==b)&rows.group.isin(gs[:len(gs)//2]),'part']='dev'
    assert not rows.task.duplicated().any()
    print(rows.groupby(['benchmark','part']).group.agg(['size','nunique']))
    rows.to_csv(root/'split.csv',index=False)
    arrays={}
    for col in ['y','calls','cost_usd','tokens','agent_s','output_tokens','refill']:
        if col=='refill':a[col]=a[col].eq('yes').astype(float)
        z=a.set_index(['variant','harness','task','attempt'])[col].reindex(pd.MultiIndex.from_product([names,arms,rows.task,[1,2,3]]))
        arrays[col]=z.to_numpy(dtype=float).reshape(len(names),len(arms),len(rows),3)
        print(col,'missing',z.isna().sum())
    assert np.isnan(arrays['y']).sum()==1
    np.savez_compressed(root/'panel.npz',names=names,arms=arms,**arrays)
    print(names)
def subsets(names):
    return dict(main=[s for s in names if not s.startswith('Ripple-') and not s.endswith('@low')],
                low=[s for s in names if not s.startswith('Ripple-') and (not s.endswith('@high') or s.startswith('Qwen'))],
                seven=[s for s in names if not s.startswith('Ripple-')],all=list(names))
def get(subset='main',part=None):
    z=np.load(root/'panel.npz')
    m=subsets(z['names'])[subset]
    idx=[list(z['names']).index(x) for x in m]
    t=pd.read_csv(root/'split.csv')
    if part:t=t[t.part==part]
    return list(m),list(z['arms']),t.reset_index(drop=True),{k:z[k][idx][:,:,t.index] for k in z if k not in ['arms','names']}
def weights(t):
    return (1/t.groupby('benchmark').task.transform('size')/t.benchmark.nunique()).values
def policy(s,h,m):
    winners=np.argmax(s.round(12),1)
    best=int(np.argmax(s.mean(0).round(12)))
    return dict(models=list(m),arms=list(h),individual=[h[i] for i in winners],shared=h[best])
if __name__=='__main__':
    build()
    plans={}
    for sub in ['main','low','seven','all']:
        m,h,t,x=get(sub,'dev')
        s=np.nanmean(x['y'],3)@weights(t)
        plan=plans[sub]=policy(s,h,m)
        print(sub,plan['individual'],plan['shared'],round(100*(s.max(1).mean()-s.mean(0).max()),2))
        if sub=='main':
            pd.DataFrame(s*100,index=m,columns=h).to_csv(root/'dev.csv')
            print(pd.DataFrame(s.mean(0)*100,index=h).sort_values(0,ascending=False).head())
    (root/'policies.json').write_text(json.dumps(plans,indent=2))
