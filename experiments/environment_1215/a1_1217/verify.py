"""Independent A1 check: enumerate all eligible six-question tuples (no convolution)."""
import csv, itertools, json
from collections import defaultdict
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
src=root.parent/'oracle_1216'/'h3'
def read(f):return list(csv.DictReader(f.open()))
dev={(r['model'],r['mask'],int(r['idx'])):int(r['y']) for r in read(src/'dev.csv')}
hold=defaultdict(int)
for k in range(1,4):
    for r in read(src/f'confirm{k}.csv'):
        hold[r['model'],r['mask']]+=int(r['y'])
meta=[json.loads(s)['info']['op'] for s in (src/'dev.jsonl').read_text().splitlines()]
types=list(dict.fromkeys(meta))
scores=read(root/'pairs.csv')
models=sorted({m for m,_,_ in dev})
arms=sorted({a for _,a,_ in dev})
q={(r['model'],r['a'],r['b'],r['method'],r['task']):list(map(int,r['ids'].split())) for r in read(root/'tickets.csv')}
values=defaultdict(list)
sizes=0
assert len(dev)==1536 and len(scores)==448 and len(q)==2016
for m in models:
    others=[j for j in models if j!=m]
    total={a:sum(dev[j,a,i] for j in others for i in range(48)) for a in arms}
    ranked=sorted(arms,key=total.get,reverse=True)
    assert total[ranked[3]]>total[ranked[4]]
    v={i:-abs(12-sum(dev[j,a,i] for j in others for a in arms)) for i in range(48)}
    for r in scores:
        if r['model']!=m:continue
        a,b,h=r['a'],r['b'],r['method']
        assert float(r['strong'])==int(a in ranked[:4] and b in ranked[:4])
        if h=='history':
            prob=(1+np.sign(total[a]-total[b]))/2
        else:
            elig=[]
            for t in types:
                group=[i for i in range(48) if meta[i]==t]
                gain={i:sum(dev[j,a,i]!=dev[j,b,i] for j in others) if h=='transfer' else (v[i] if h=='variance' else 1) for i in group}
                chosen=[i for i in group if gain[i]==max(gain.values())]
                assert chosen==q[m,a,b,h,t]
                elig.append([dev[m,a,i]-dev[m,b,i] for i in chosen])
            # Every tuple of allowed indices gets equal weight, including ties.
            win=np.zeros(1,dtype=np.int16)
            for group in elig:win=np.add.outer(win,np.asarray(group,dtype=np.int16)).ravel()
            prob=((win>0).mean()+(win==0).mean()/2)
            assert len(win)==int(r['combinations']) and np.isclose((win==0).mean(),float(r['tie']))
            assert np.isclose(np.mean([np.count_nonzero(x)/len(x) for x in elig]),float(r['split']))
            sizes+=len(win)
        assert abs(float(r['p_a'])-prob)<1e-12
        val=(hold[m,a]*prob+hold[m,b]*(1-prob))/288
        assert abs(val-float(r['picked_acc']))<1e-12
        values['all',h].append(val)
        if float(r['strong']):values['strong',h].append(val)
for r in read(root/'summary.csv'):
    if r['scope'] in ['all','strong']:
        k=r['scope'],r['method']
        assert abs(float(r['acc'])-100*np.mean(values[k]))<1e-10
        print(k,len(values[k]),np.mean(values[k])*100)
print('PASS: 448 decisions, 2016 task sets, 28 pairs x 4 models, enumerated question tuples',sizes)
