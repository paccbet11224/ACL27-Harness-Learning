from pathlib import Path
from collections import Counter
import json,csv,math
from legacy import pick_stratified_tasks
root=Path(__file__).resolve().parent
hist=root.parents[1]/'profile_1214/raw/results_dbbench'
rows=list(csv.DictReader((root/'episodes.csv').open()))
def pvalue(w,l):
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
def line(m,f,r,ids):
    a,b='001'+f,'011'+f
    x=[r[a,i] for i in ids]
    y=[r[b,i] for i in ids]
    d=[v-u for u,v in zip(x,y)];w=d.count(1);l=d.count(-1)
    return dict(model=m,h5=f,n=len(d),off=sum(x),on=sum(y),help=w,harm=l,delta_pp=round(100*(w-l)/len(d),3),p_exact=round(pvalue(w,l),6))
results=[]
details=[]
for m in sorted({r['model'] for r in rows}):
    now={(r['arm'],int(r['idx'])):int(r['correct']) for r in rows if r['model']==m}
    old={(r['arm'][2:],r['task_idx']):int(r['correct']) for r in map(json.loads,(hist/('db_'+m+'.jsonl')).open())}
    for f in '10':
        a,b='001'+f,'011'+f
        ids=[i for i,k in pick_stratified_tasks(root/'standard.jsonl') if (a,i) in now and (b,i) in now]
        if not ids:continue
        for source,r in [('history',old),('rerun',now)]:
            l=line(m,f,r,ids);results.append(dict(source=source,**l));print(source,*l.values())
        print('score changes',sum(now[h,i]!=old[h,i] for h in [a,b] for i in ids),'of',2*len(ids))
        for i,k in pick_stratified_tasks(root/'standard.jsonl'):
            if i in ids:details.append(dict(model=m,h5=f,idx=i,kind=k,old_off=old[a,i],old_on=old[b,i],off=now[a,i],on=now[b,i],old_change=old[b,i]-old[a,i],change=now[b,i]-now[a,i]))
        print('paired transitions',sorted(Counter((r['old_change'],r['change']) for r in details if r['model']==m and r['h5']==f).items()))
        for g in ('aggregate','other_query','write'):
            sub=[r for r in details if r['model']==m and r['h5']==f and ('aggregate' if r['kind'].startswith('aggregation') else 'write' if r['kind'] in ('UPDATE','INSERT') else 'other_query')==g]
            print(g,len(sub),sum(r['old_change'] for r in sub),sum(r['change'] for r in sub))
for file,records in [('paired.csv',results),('changes.csv',details)]:
    with (root/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
