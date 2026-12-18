"""Fixed decisions on dev followed by independent test. Percentages use 0–100 units."""
from records import *
import numpy as np
from collections import defaultdict
import csv
benches=['alf','db','grid']
def save(name,rows):
    with open(P/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
def write(name,data):
    p=P/(name+'.json')
    txt=json.dumps(data,indent=2)
    if p.exists():assert txt==p.read_text(),f'refusing to replace frozen {name}'
    else:p.write_text(txt)
def loadrows(split):
    rows=list(read(split));D=defaultdict(dict);back=defaultdict(set)
    for r in rows:
        D[r['bench'],r['model'],r['arm']][r['idx']]=r['success']*100.
        back[r['model']].add(r['backend'])
    assert all(len(v)==1 for v in back.values()),back
    return rows,D
def idxs(b,split,n):
    ids=[x['idx'] for x in json.loads((P/(b+'.json')).read_text()) if x['split']==split][:n]
    assert len(ids)==n
    return ids
def scores(D,b,m,a,ids):
    v=D[b,m,a]
    assert set(v)==set(ids),(b,m,a,len(v),len(ids))
    return np.array([v[x] for x in ids])
def screen():
    rows,D=loadrows('dev')
    report=[];active=[];center={}
    for b in benches:
        ids=idxs(b,'dev',20)
        y=np.array([[scores(D,b,m,a,ids).mean() for a in [zero,full]] for m in models])
        lo=int((y>=10).sum(0).max())<2;hi=int((y>90).sum(0).min())>=5
        center[b]=float(abs(y.mean()-50))
        if not lo and not hi:active.append(b)
        for m,(z,f) in zip(models,y):
            rr=[r for r in rows if r['bench']==b and r['model']==m and r['arm'] in (zero,full)]
            report.append(dict(bench=b,model=m,base=z,full=f,mid=int(10<=z<=70),floor=lo,ceiling=hi,parse_pct=100*sum(r['parsed_steps'] for r in rr)/sum(r['steps'] for r in rr),tokens=sum(r['pt']+r['ct'] for r in rr)))
    save('screen',report)
    write('active',active or [min(center,key=center.get)])
def rank(a):return (a[:,None]>a[None,:]).sum(axis=1)+.5*(a[:,None]==a[None,:]).sum(axis=1)
def pick(v):return min(arms,key=lambda a:(-v[a],a.count('1'),a))
def ci(v,draw):
    q=np.quantile(v[draw].mean(1),[.025,.975])
    return dict(delta=float(v.mean()),low=float(q[0]),high=float(q[1]))
def freeze():
    rows,D=loadrows('dev')
    active=json.loads((P/'active.json').read_text());plans={};effects=[];checks=[];interactions=[]
    save('dev_records',rows)
    for b in active:
        ids=idxs(b,'dev',20)
        draw=np.random.default_rng(1215).integers(0,20,(5000,20))
        v={m:{a:scores(D,b,m,a,ids) for a in arms} for m in models}
        z={m:{a:y.mean() for a,y in x.items()} for m,x in v.items()}
        own={m:pick(z[m]) for m in models}
        pooled={a:np.mean([z[m][a] for m in models]) for a in arms}
        shared=pick(pooled)
        gap=np.mean([z[m][own[m]] for m in models])-pooled[shared]
        candidates=[];useful=set();hetero=set()
        for i,nm in enumerate(names):
            d={}
            for bg in (zero,mixed):
                off,on=pair(bg,i)
                d[bg]={m:v[m][on]-v[m][off] for m in models}
                vals={m:x.mean() for m,x in d[bg].items()}
                high=max(vals,key=vals.get);low=min(vals,key=vals.get)
                spread=vals[high]-vals[low]
                if vals[high]>=10:useful.add(nm)
                if spread>=10:hetero.add(nm)
                candidates.append((min(vals[high],-vals[low]),spread,nm,off,on,high,low))
                for m,x in d[bg].items():
                    effects.append(dict(bench=b,model=m,component=nm,bg=bg,off=off,on=on,**ci(x,draw),wins=int((x>0).sum()),losses=int((x<0).sum())))
            for m in models:
                interactions.append(dict(bench=b,component=nm,model=m,**ci(d[mixed][m]-d[zero][m],draw)))
        strength,spread,nm,off,on,high,low=max(candidates)
        expand=len(useful)>=2 and len(hetero)>=3 and gap>=8
        count=(48 if b=='alf' else 100) if expand else 20
        summary=dict(bench=b,shared=shared,pool=pooled[shared],gap=gap,useful=len(useful),hetero=len(hetero),expand=bool(expand),n=count,component=nm,off=off,on=on,positive=high,negative=low,strength=strength,spread=spread)
        checks.append(summary)
        # Same diagnostic arms for all six models, selected without test results.
        panel=sorted(set([zero,full,mixed,off,on,shared,*own.values(),*sorted(arms,key=pooled.get,reverse=True)[:4]]))
        plans[b]={m:dict(arms=panel,n=count,own=own[m],shared=shared) for m in models}
    save('effects',effects);save('interactions',interactions);save('development',checks)
    write('contrast',checks);write('blind',plans)
def evaluate():
    dev,A=loadrows('dev');blind,B=loadrows('blind')
    assert {(x['model'],x['backend']) for x in dev}=={(x['model'],x['backend']) for x in blind}
    save('blind_records',blind)
    plan=json.loads((P/'blind.json').read_text())
    meta=json.loads((P/'contrast.json').read_text())
    details=[];summary=[];cells=[]
    for split,rows in [('dev',dev),('blind',blind)]:
        groups=defaultdict(list)
        for r in rows:groups[r['bench'],r['model'],r['arm']].append(r)
        for (b,m,a),pool in sorted(groups.items()):
            costs={k:sum(x[k] for x in pool)/len(pool) for k in ['steps','pt','ct','failed_steps','caps']+['fire_'+n for n in names]}
            cells.append(dict(split=split,bench=b,model=m,arm=a,n=len(pool),success=100*np.mean([x['success'] for x in pool]),**costs))
    save('cells',cells)
    for row in meta:
        b=row['bench'];n=row['n'];ids=idxs(b,'blind',n)
        iid=idxs(b,'dev',20);diff=[];rhos=[];trial={};selected=[];common=[]
        draw=np.random.default_rng(1216).integers(0,n,(20000,n))
        for m in models:
            t=plan[b][m]
            X=np.array([scores(A,b,m,a,iid).mean() for a in t['arms']])
            v={a:scores(B,b,m,a,ids) for a in t['arms']}
            Y=np.array([x.mean() for x in v.values()])
            rho=None
            if np.ptp(X):
                if np.ptp(Y):
                    rho=float(np.corrcoef(rank(X),rank(Y))[0,1]);rhos.append(rho)
            o,p=v[t['own']],v[t['shared']]
            diff.append(o-p);selected.append(o);common.append(p)
            trial[m]=v[row['on']]-v[row['off']]
            details.append(dict(bench=b,model=m,n=n,own=t['own'],shared=t['shared'],selected=o.mean(),pool=p.mean(),rho=rho,reversal_effect=trial[m].mean(),**ci(o-p,draw)))
        test=ci(np.mean(diff,axis=0),draw)
        pos=trial[row['positive']];neg=trial[row['negative']]
        reversal=row['strength']>0 and pos.mean()>0 and neg.mean()<0
        contrast=ci(pos-neg,draw)
        rho=float(np.mean(rhos)) if rhos else None
        passed=bool(row['expand'] and reversal and contrast['low']>0 and rho is not None and rho>=.5 and test['delta']>=5 and test['low']>0)
        summary.append(dict(bench=b,n=n,diagnostic_arms=len(t['arms']),gap_dev=row['gap'],selected=np.mean(selected),pool=np.mean(common),**test,rho=rho,defined=len(rhos),reversal=bool(reversal),positive=pos.mean(),negative=neg.mean(),contrast_low=contrast['low'],contrast_high=contrast['high'],passed=passed))
    save('by_model',details);save('summary',summary)
    print(summary)
if __name__=='__main__':{'screen':screen,'freeze':freeze,'evaluate':evaluate}[sys.argv[1]]()
