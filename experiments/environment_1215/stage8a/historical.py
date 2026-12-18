"""Exploratory paired screen, aggregating backgrounds and repeats within each instance."""
import csv,json,itertools
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
prof=here.parents[1]/'profile_1214'
rng=np.random.default_rng(1215)
def dump(name,rows):
    with (here/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pc(x):return round(float(x)*100,3)
def read(p):
    return [json.loads(s) for s in p.read_text().splitlines()]
def panels():
    for b,d in [('ALF','alfout'),('DB','raw/results_dbbench'),('CMU','raw/results')]:
        data={}
        for file in sorted((prof/d).glob('*.jsonl')):
            for r in read(file):
                if b=='ALF': k,i,h,v=r['kind'],r['idx'],r['arm'],r['success']
                if b=='DB': k,i,h,v=r['task_type'],r['task_idx'],r['arm'],r['correct']
                if b=='CMU': k,i,h,v=r['task'],r['instance_id'],r['harness'],r['progress_score']
                key=((k,i),h)
                panel=data.setdefault(r['model'],{})
                assert key not in panel
                panel[key]=(v,r.get('api_errors',0)>0)
        common=set.intersection(*(set(x) for x in data.values()))
        items=sorted(set(k for k,h in common));arms=sorted(set(h for k,h in common));models=sorted(data)
        assert set(itertools.product(items,arms))==common
        arr=np.array([[[data[m][k,h] for k in items] for h in arms] for m in models])
        assert arr.shape[:3]=={'ALF':(3,16,20),'DB':(12,16,40),'CMU':(14,6,36)}[b]
        yield b,models,arms,np.array([k for k,i in items]),arr[:,:,:,0],arr[:,:,:,1].astype(bool)
def choose(dev,test):
    # uniform random choice among the tied winners, in expectation
    tied=np.isclose(dev,dev.max(1,keepdims=True),atol=1e-10,rtol=0)
    return (test*tied).sum(1)/tied.sum(1)
def gap(dev,test):
    return (choose(dev,test)-choose(dev.mean(0,keepdims=True),test)).mean()
effects=[];pairs=[];gaps=[]
for b,models,arms,labels,x,errors in panels():
    kinds=sorted(set(labels))
    print(b,x.shape,'API-affected episodes',errors.sum())
    gaps.append(dict(bench=b,group='oracle',n=len(labels),gap_pp=pc(gap(x.mean(2),x.mean(2)))))
    out=[]
    for k in kinds:
        test=labels==k
        delta=gap(x[:,:,~test].mean(2),x[:,:,test].mean(2))
        out.extend([delta]*sum(test))
        gaps.append(dict(bench=b,group=k,n=int(test.sum()),gap_pp=pc(delta)))
    print('oracle, leave-one-type-out pp',gaps[-len(kinds)-1]['gap_pp'],pc(np.mean(out)))
    gaps.append(dict(bench=b,group='crossfit',n=len(out),gap_pp=pc(np.mean(out))))
    # Joint resampling preserves pairing within item and keeps type counts fixed.
    boot=np.hstack([rng.choice(np.flatnonzero(labels==k),size=(10000,sum(labels==k))) for k in kinds])
    switches=arms[1:] if b=='CMU' else ['H2','H3','H4','H5']
    for j,h in enumerate(switches):
        if b=='CMU':
            off=[0];on=[j+1]
        else:
            off=[i for i,a in enumerate(arms) if a[2+j]=='0']
            on=[i+2**(3-j) for i in off]
            assert all(bin(i^k).count('1')==1 for i,k in zip(off,on))
        d=x[:,on,:]-x[:,off,:]
        clean=~(errors[:,on,:]|errors[:,off,:])
        per_item=d.mean(1)
        values=per_item.mean(1)
        sampled=per_item[:,boot].mean(2)
        loo=np.stack([per_item[:,labels!=k].mean(1) for k in kinds],axis=1)
        for i,m in enumerate(models):
            lo,hi=np.quantile(sampled[i],[.025,.975])
            effects.append(dict(bench=b,component=h,model=m,delta=pc(values[i]),lo=pc(lo),hi=pc(hi),
                            omit_type_min=pc(loo[i].min()),omit_type_max=pc(loo[i].max()),
                            dropped=int((~clean[i]).sum()),clean_delta=pc(d[i][clean[i]].mean())))
        for i,k in itertools.permutations(range(len(models)),2):
            if values[i]<.05-1e-10 or values[k]>-.05+1e-10:continue
            ok=clean[i]&clean[k]
            positive,negative=d[i][ok].mean(),d[k][ok].mean()
            same_bg=(d[i].mean(1)>0)&(d[k].mean(1)<0)
            pairs.append(dict(bench=b,component=h,positive=models[i],negative=models[k],plus=pc(values[i]),minus=pc(values[k]),
                    clean_plus=pc(positive),clean_minus=pc(negative),dropped=int((~ok).sum()),
                    backgrounds=int(same_bg.sum()),total=len(on),omit_type_keeps_sign=int(((loo[i]>1e-10)&(loo[k]<-1e-10)).sum()),types=len(kinds),
                    both_CIs_exclude_zero=int(np.quantile(sampled[i],.025)>1e-10 and np.quantile(sampled[k],.975)<-1e-10)))
dump('effects.csv',effects);dump('candidates.csv',pairs);dump('gaps.csv',gaps)
# Check all stage 7 records against the summary.
rows=list(csv.DictReader((here.parent/'stage7/episodes.csv').open()))
for r in csv.DictReader((here.parent/'stage7/summary.csv').open()):
    def matched(arm):
        return {t['idx']:int(t['success']) for t in rows if t['model']==r['model'] and t['arm']==arm}
    on=matched('ref');off=matched('minus'+r['component'])
    assert len(on)==6 and on.keys()==off.keys() and sum(on.values())==6 and sum(off.values())==int(r['off'])
print('Stage 7 full reference 12/12, negative margins impossible in these comparisons')
# All fixed-background DB contrasts, including flat and negative results.
from math import comb
def exact(g,l):
    n=g+l
    return min(1.,2.*sum(comb(n,k) for k in range(min(g,l)+1))/2**n)
_,ms,arms,lab,X,err=next(t for t in panels() if t[0]=='DB')
scores=X.mean(2)
edges=[]
for a,c in itertools.combinations(range(16),2):
    if (a^c).bit_count()!=1:continue
    h='H'+str(5-(a^c).bit_length()+1)
    diff=X[:,c]-X[:,a]
    for i,k in itertools.combinations(range(len(ms)),2):
        i,k=sorted([i,k],key=lambda j:diff[j].sum(),reverse=True)
        pos,neg=diff[[i,k]].sum(1)
        sel=scores[[i,k]]
        best=sel.max(1).mean()
        regret=best-(scores[i,c]+scores[k,a])/2
        edges.append(dict(component=h,off=arms[a],on=arms[c],higher=ms[i],lower=ms[k],
                          higher_pp=pc(pos/40),lower_pp=pc(neg/40),
                          hits_both=int(pos>=2 and neg<=-2),both_optimal=int(abs(regret)<1e-10),
                          oracle_gap_16=pc(best-sel.mean(0).max()),error_rows=int(err[[i,k]][:,[a,c]].sum())))
assert len(edges)==2112
dump('db_edges.csv',edges)
keep=[t for t in edges if t['hits_both']]
print('DB 2112 edges, opposite >=5pp',len(keep),'both optimal',sum(t['both_optimal'] for t in keep))
for t in keep:
    if t['both_optimal']:print(t)
chosen=['Qwen2.5-3B-Instruct','Qwen3-4B']
idx=[ms.index(m) for m in chosen]
z=X[idx]
s=z.mean(2)
print('selected pair 16 arms, personal, shared, gap',pc(s.max(1).mean()),pc(s.mean(0).max()),pc(gap(s,s)))
records=[]
for m in chosen:
    raw=read(prof/f'raw/results_dbbench/db_{m}.jsonl')
    by={(r['task_idx'],r['arm']):r for r in raw}
    ids=sorted(set(i for i,a in by))
    for n in ids:
        v,w=(by[n,a] for a in ('C_0011','C_0111'))
        assert v['task_type']==w['task_type'] and not v['api_errors'] and not w['api_errors']
        assert v['fires']['h3']==0 and w['fires']['h3']>0
        row=dict(model=m,task=n,kind=v['task_type'],change=int(w['correct']-v['correct']))
        for key in ['correct','status','sql_calls','sql_errors','dup_loops','turns','prompt_tokens','completion_tokens']:
            row[key+'_off']=v[key];row[key+'_on']=w[key]
        records.append(row)
    r=[t for t in records if t['model']==m]
    g=sum(t['change']==1 for t in r);l=sum(t['change']==-1 for t in r)
    print(m,'helped/harmed/tied',g,l,40-g-l,'unadjusted p',exact(g,l))
    for key in ['sql_errors','dup_loops','prompt_tokens','completion_tokens','turns']:
        print(key,*[sum(t[key+'_'+switch] for t in r) for switch in ('off','on')])
dump('db_pair.csv',records)
for a in (0,1,2,3,8,9,10,11):
    print(arms[a],arms[a+4],'H3 pp',*[pc(d) for d in s[:,a+4]-s[:,a]])
d=z[:,7]-z[:,3]
for k in sorted(set(lab)):
    print('omit',k,*[pc(y) for y in d[:,lab!=k].mean(1)])
print('both optimal with >=5pp full oracle gap',sum(t['both_optimal'] and t['oracle_gap_16']>=5 for t in keep))
for f in [0,1]:
    off=[a for a in range(16) if not (a&4) and a%2==f]
    avg=(s[:,np.array(off)+4]-s[:,off]).mean(1)
    print('H5',f,'mean H3 pp',*[pc(v) for v in avg])
from collections import Counter
remaining=json.loads((prof.parent/'qualification_1215/db.json').read_text())
blind=[t for t in remaining if t['split']=='blind']
assert not set(ids).intersection(t['idx'] for t in remaining)
print('old blind list only, availability unverified',Counter(t['kind'] for t in blind))
for m in chosen:
    for group,include in [('write',['INSERT','UPDATE']),('other read',['other','counting','ranking','comparison']),
                          ('aggregate',[k for k in set(lab) if k.startswith('aggregation-')])]:
        trials=[t for t in records if t['model']==m and t['kind'] in include]
        print(m,group,len(trials),sum(t['change'] for t in trials))
# Resample by question, keeping all involved models and arms aligned.
boot=np.hstack([rng.choice(np.flatnonzero(lab==k),size=(20000,sum(lab==k))) for k in sorted(set(lab))])
def ci(label,vec):
    assert vec.shape==(40,)
    print(label,'pp / descriptive percentiles',pc(vec.mean()),*[pc(v) for v in np.quantile(vec[boot].mean(1),[.025,.975])])
cond=[]
for f in [0,1]:
    off=np.array([f,2+f,8+f,10+f])
    c=(z[:,off+4]-z[:,off]).mean(1)
    for i in range(2):ci(f'H5={f} {chosen[i]} H3',c[i])
    ci(f'H5={f} H3 model difference',c[1]-c[0])
    cond.append(c)
interaction=cond[1]-cond[0]
ci('H3 x H5 x model',interaction[1]-interaction[0])
