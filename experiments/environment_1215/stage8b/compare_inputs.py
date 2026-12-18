"""Check the pre-treatment experiment design using serialized model requests."""
import gzip,json,collections,sys
from pathlib import Path
from copy import deepcopy
root=Path(__file__).resolve().parent
r={}
for p in (root/'runs').glob('*/*.json.gz'):
    t=json.load(gzip.open(p));m,i,a=t['model'],t['idx'],t['arm']
    v=deepcopy(t['calls'][0]['request'])
    v.pop('model');v.pop('extra_body',None)
    r[m,i,a]=v
    assert [x['role'] for x in v['messages']]==['system','user']
    assert len(t['trace']['h5'])==int(a[3])
for i,a in set((i,a) for m,i,a in r):
    matched=[v for (model,n,b),v in r.items() if n==i and b==a]
    assert all(v==matched[0] for v in matched)
count=collections.Counter()
for m,i in set((m,i) for m,i,a in r):
    for f in '01':
        if (m,i,'001'+f) not in r or (m,i,'011'+f) not in r:continue
        x=deepcopy(r[m,i,'001'+f]);y=deepcopy(r[m,i,'011'+f])
        for k in (0,1):
            assert x['tools'][k]['function'].pop('description')!=y['tools'][k]['function'].pop('description')
        assert x['tools']==y['tools']
        assert x['messages'][0]!=y['messages'][0]
        assert x['messages'][1]!=y['messages'][1]
        assert x['messages'][1]['content'].rsplit('Question:',1)[1]==y['messages'][1]['content'].rsplit('Question:',1)[1]
        assert x['messages'][0]['content'].partition('Some tips that may help for this task:')[2]==y['messages'][0]['content'].partition('Some tips that may help for this task:')[2]
        count['H3']+=1
    for h in '01':
        off='0'+h+'10';on='0'+h+'11'
        if (m,i,off) in r and (m,i,on) in r:
            x=deepcopy(r[m,i,off]);y=deepcopy(r[m,i,on])
            assert y['messages'][0]['content'].startswith(x['messages'][0]['content']+'\n\nSome tips')
            y['messages'][0]=x['messages'][0]
            assert x==y
            count['H5']+=1
print('First request checks passed',count,'across models',sum(1 for i,a in set((i,a) for m,i,a in r) if sum(1 for model,n,b in r if i==n and a==b)>1))
