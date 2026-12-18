"""Resample centered development-group influences at a fixed 2pp alternative.
Planning diagnostic for fixed pilot policies only. Not held-out significance."""
import numpy as np
from prepare import get,weights,root
import json
from scipy.stats import norm
m,h,t,a=get('main','dev')
q=json.loads((root/'policies.json').read_text())['main']
k=[h.index(z) for z in q['individual']]
y=np.nanmean(a['y'],axis=3)
d=(y[np.arange(len(m)),k,:]-y[:,h.index(q['shared']),:]).mean(0)
rng=np.random.default_rng(1216)
samples=[]
for b,w in t.groupby('benchmark'):
    v=d[w.index]
    g=w.assign(value=v-v.mean()).groupby('group').value.agg(['sum','size'])
    samples.append((g['sum']/g['size'].mean()).values)
def se(a):return np.sqrt(sum(z.var(ddof=1)/len(z) for z in a))/len(a)
n=sum(len(x) for x in samples)
print('pilot groups',n,'se',se(samples))
for N in [88,176,264,352,440,528,704,1056]:
    p=0
    for _ in range(100):
        dr=[rng.choice(x,size=(100,N//2)) for x in samples]
        sd=np.sqrt(sum(z.var(1,ddof=1)/z.shape[1] for z in dr))/2
        gain=sum(z.mean(1) for z in dr)/2+.02
        p+=sum(gain>norm.ppf(.975)*sd)
    print(N, p/10000)
