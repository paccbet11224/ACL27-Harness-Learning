"""Pair-level review of the actual committed answers, SQL and raw generations."""
from inspect_runs import root,load_raw,json,gzip,csv,re,collections
import numpy as np
raw=load_raw()
records=[json.load(gzip.open(p)) for p in sorted((root/'runs').glob('*/*.json.gz'))]
r={(t['model'],t['idx'],t['arm']):t for t in records}
used=[c['response']['id'] for t in records for c in t['calls']]
assert len(used)==len(set(used))==1206 and set(used)<=raw.keys()
other=[x for x in raw if x not in set(used)]
assert len(other)==11 and all(raw[x][1:]==(1024,'length') for x in other)
print('raw total, matched, incomplete',len(raw),len(used),len(other))
models=sorted({m for m,i,a in r})
ds=list(csv.DictReader((root/'changes.csv').open()))
d={(t['model'],int(t['idx']),t['h5']):t for t in ds}
out=[]
for f in '10':
    ids=sorted(i for m,i,g in d if g==f and m==models[0] and (models[1],i,g) in d)
    for col in ('old_change','change'):
        signs={i:tuple(int(d[m,i,f][col]) for m in models) for i in ids}
        print('H5',f,col,collections.Counter(signs.values()),'opposite',[(i,v) for i,v in signs.items() if v[0]*v[1]==-1])
    for m in models:
        pair=[[r[m,i,a] for a in ['001'+f,'011'+f]] for i in ids]
        print('H5',f,m,'total cost by arm; increase, decrease, median change')
        for k in ['turns','prompt','completion']:
            a,b=np.array([[t[k] for t in tw] for tw in pair]).T
            print(k,a.sum(),b.sum(),sum(b>a),sum(b<a),np.median(b-a))
        for a,b in pair:
            if a['correct']==b['correct']:continue
            for t in (a,b):
                sql=[s for s in t['sql'] if not s[1].startswith('select md5(group_concat(rowhash')]
                final=[json.loads(tc['function']['arguments'])['answers'] for tc in t['calls'][-1]['response']['choices'][0]['message'].get('tool_calls',[]) if tc['function']['name']=='commit_final_answer']
                out.append(dict(h5=f,idx=t['idx'],model=m,arm=t['arm'],correct=t['correct'],turns=t['turns'],status=t['status'],prior_sql=sum(s[0]<t['turns'] for s in sql),first_query=sql[0][1] if sql else '',first_result=sql[0][2][:180] if sql else '',submitted=json.dumps(final,ensure_ascii=False)))
with (root/'discordant.csv').open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=out[0]);w.writeheader();w.writerows(out)
