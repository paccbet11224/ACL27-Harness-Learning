"""Independent integer recomputation from every compressed file. No imports from analysis.py."""
import collections,csv,json,gzip,math,statistics,itertools
from pathlib import Path
import numpy as np
from scipy.stats import norm
home=Path(__file__).resolve().parent
plan=json.loads((home/'choices.json').read_text())['eight']
ms=plan['models'];ks=dict(zip(ms,plan['individual']));h=plan['shared'];arms=plan['arms']
t=collections.Counter();fs=collections.Counter();low={}
def recode(p):
    q=json.load(gzip.open(p))
    key=(q['model'],q['idx'],q['mask'])
    assert p.name==str(key[1])+'_'+key[2]+'.json.gz'
    assert q['correct'] in (0,1)
    assert q['status']=='completed' or q['correct']==0
    assert all(a['request']['model']==key[0] and a['request']['temperature']==0 and a['request']['seed']==42 for a in q['calls'])
    assert not any('Sample rows (values are TEXT' in a['request']['messages'][1]['content'] for a in q['calls'])
    return key,int(q['correct'])
for rep in [1,2,3]:
    folder=home/'runs/msq4cuda'/('confirm'+str(rep))
    cells=dict(recode(p) for p in folder.glob('*/*.json.gz'))
    assert len(cells)==5376
    b=0
    for key,v in cells.items():
        m,i,k=key
        if i>=96:assert ks[m]!=h and k in [ks[m],h] and i<480
        t[key]+=v
        if m not in low:low[m]=0
        if ks[m]!=h and k in [ks[m],h]:
            b+=v if k==ks[m] else -v
    print(rep,'delta units',b,'pp',b/1920*100)
    for f in folder.glob('*/*.fault.gz'):
        q=json.load(gzip.open(f))
        key=(f.parent.name,int(f.name.split('_')[0]),f.name.split('_')[1].split('.')[0])
        assert key in cells
        fs[rep,q['message'][:24]]+=1
print('failed requests leading to incomplete attempts, all replaced',fs)
scores={m:{k:sum(t[m,i,k] for i in range(96)) for k in arms} for m in ms}
top=sum(max(x.values()) for x in scores.values())
fixed={k:sum(x[k] for x in scores.values()) for k in arms}
selected=sum(scores[m][ks[m]] for m in ms)
print('maxima',[(m,max(scores[m],key=scores[m].get)) for m in ms])
print('oracle, selected, per shared, denominator',top,selected,fixed,96*3*4)
print('gap',100*(top-max(fixed.values()))/1152)
assert top==797 and selected==777 and max(fixed.values())==730 and fixed[h]==707
def group(i):return i//16 if i<96 else (i-96)//64
d=[sum(t[m,i,ks[m]]-t[m,i,h] for m in ms if ks[m]!=h)/12 for i in range(480)]
assert abs(sum(d)-220/12)<1e-6
print('total +220/5760 paired units. pp',100*statistics.mean(d))
ds=[[d[i] for i in range(480) if group(i)==j] for j in range(6)]
assert all(len(x)==80 for x in ds)
rng=np.random.default_rng(20261216)
boot=np.array([rng.choice(v,size=(30000,80)).mean(1) for v in ds])
for n,weight in [('main',[1]*6),('reference',[183,193,391,383,986,7944]),('numeric_aggregate',[1,1,1,1,0,0]),('count_select',[0,0,0,0,1,1])]:
    w=np.array(weight)/sum(weight)
    a=w@np.array([statistics.mean(x) for x in ds])
    se=math.sqrt(sum(x*x*statistics.variance(v)/80 for x,v in zip(w,ds)))
    print(n,'pp, normal interval, percentile',np.round(100*np.r_[a,a-1.96*se,a+1.96*se,np.quantile(w@boot,[.025,.975])],4))
print('per-type percentiles by row')
print((np.quantile(boot,[.025,.975],axis=1).T*100).round(3))
