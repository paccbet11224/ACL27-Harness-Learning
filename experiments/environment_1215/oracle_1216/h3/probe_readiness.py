"""Offline sensitivity checks, descriptive only. Do not train on the 96 test pages."""
from analysis import matrix, root, models, plus, boot
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
def load(n, name):
    return matrix(pd.read_csv(root/(name+'.csv'),dtype={'mask':str}),n=n)
d=load(48,'dev')
r=np.stack([load(96,'confirm'+str(i)) for i in range(1,4)])
x=r.mean(axis=0)
plan=json.loads((root/'choices.json').read_text())['eight']
k=[plus.index(m) for m in plan['individual']]
h=plus.index(plan['shared'])
assert np.allclose(d.mean(-1).max(1),d[np.arange(4),k].mean(-1))
w=boot(np.arange(96)//16,np.ones(6)/6,n=20000)
print('By model. Stable split means at least one configuration always succeeds and a different one always fails in three repeats on this page.')
def inspect(z, label):
    consistent=(z.min(0)==z.max(0))
    split=(z.min(0).max(1)==1)&(z.max(0).min(1)==0)
    print(label,'min/max acc pct',np.round([100*z.mean((0,3)).min(),100*z.mean((0,3)).max()],1),'3/3 agree pct',round(100*consistent.mean(),2),'stable splits',split.sum(),'all failed', (z.max((0,2))==0).sum(),'all passed',(z.min((0,2))==1).sum(),'of',split.size)
for j,m in enumerate(models):
    inspect(r[:,j:j+1],m)
    print('dev vs test config rank correlation',round(spearmanr(d[j].mean(1),x[j].mean(1)).statistic,3),'test acc by repeat for dev choice',np.round(100*r[:,j,k[j]].mean(1),2))
inspect(r,'all')
inspect(r[:,1:],'other three models')
print('Test top two configs by model, descriptive only')
for m,ss in zip(models,x.mean(2)):
    i,j=np.argsort(-ss)[:2]
    print(m,plus[i],plus[j],np.round(100*np.r_[ss[i],ss[j],ss[i]-ss[j]],2))
print('dev: number of pages with a split out of 48 for each model',np.ptp(d,axis=1).sum(1))
a=x[np.arange(4),k].mean(0)
b=x[:,h].mean(0)
def report(name,g):
    q=w@g
    print(name, 'gain pp, 95% CI, SE, approximate 80% power MDE for this contrast only',np.round(100*np.r_[g.mean(),np.quantile(q,[.025,.975]),q.std(),2.802*q.std()],2))
report('dev-selected vs shared',a-b)
print('mean accuracy using each dev choice minus the next best alternative on the test pages (diagnostic only)')
s=x.mean(2)
print(np.round((s[np.arange(4),k]-np.where(np.eye(8)[k],-1,s).max(axis=1))*100,2))
print('Random, equal numbers from six types, test performance averaged over 5000 draws; break ties uniformly, including n=48. Conditional on these dev data.')
for n in [6,12,24,36,48]:
    rng=np.random.default_rng(1216)
    ids=np.argsort(rng.random((5000,6,8)),axis=2)[:,:,:n//6]+np.arange(6)[None,:,None]*8
    t=d[:,:,ids.reshape(5000,n)].mean(-1)
    winners=t==t.max(1,keepdims=True)
    p=winners/winners.sum(1,keepdims=True)
    v=np.einsum('mkt,mkq->tq',p,x,optimize=True)/4
    print(n,'pages, episodes per target',n*8,'accuracy',round(v.mean()*100,2),'pct tied',round(100*(winners.sum(1)>1).mean(),1))
    print('  Without 3B accuracy',round(100*np.mean((p[1:].mean(2)*s[1:]).sum(1)),2))
    if n<48:report('48 fixed vs random subset expected',a-v.mean(0))
