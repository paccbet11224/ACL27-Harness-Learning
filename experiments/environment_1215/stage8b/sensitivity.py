"""Bounds for incomplete runs, always on the same set of tasks."""
from paired import root,rows,pvalue,pick_stratified_tasks
import itertools
models=sorted(set(r['model'] for r in rows))
all_ids=[i for i,k in pick_stratified_tasks(root/'standard.jsonl')]
for h5 in '10':
    a,b='001'+h5,'011'+h5
    panel={(r['model'],int(r['idx']),r['arm']):int(r['correct']) for r in rows if r['arm'] in (a,b)}
    wanted=all_ids if h5=='1' or any(i not in all_ids[:10] for m,i,k in panel) else all_ids[:10]
    missing=[k for k in itertools.product(models,wanted,[a,b]) if k not in panel]
    if len(missing)>6:continue
    print('H5',h5,'target',len(wanted),'missing',missing)
    metrics=[]
    for values in itertools.product([0,1],repeat=len(missing)):
        scores=panel|dict(zip(missing,values))
        s=[[sum(scores[m,i,k] for i in wanted) for k in [a,b]] for m in models]
        d=[round(100*(u[1]-u[0])/len(wanted),3) for u in s]
        gap=sum(max(v) for v in s)-max(map(sum,zip(*s)))
        print('  if missing',values,'wins',s,'effect pp',d,'two-arm gap pp',round(100*gap/(len(wanted)*len(s)),3))
    common=[i for i in wanted if all((m,i,k) in panel for m in models for k in (a,b))]
    print('complete intersection',len(common))
    for m in models:
        ds=[panel[m,i,b]-panel[m,i,a] for i in common]
        print(m,ds.count(1),ds.count(-1),round(100*sum(ds)/len(ds),2),round(pvalue(ds.count(1),ds.count(-1)),5))
