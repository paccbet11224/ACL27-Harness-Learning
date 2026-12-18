"""A1. Pure development-only decisions. Test outcomes not loaded here."""
from pathlib import Path
from itertools import combinations
import hashlib,json,math
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'oracle_1216'/'h3'
MODELS=['Qwen2.5-3B-Instruct','Qwen3-4B','Qwen3-8B','Hermes-3-Llama-3.1-8B']
ARMS=['000','100','001','101','011','111','R1110','R1111']
TYPES=['AVG','SUM','MAX','MIN','COUNT','select']
PAIRS=list(combinations(range(8),2))
METHODS=['transfer','random','variance','history']
def check(name):
    expected=next(l.split()[0] for l in (SRC.parent/'findings.sha256').read_text().splitlines() if l.endswith('  h3/'+name))
    assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==expected
def matrix(name,n):
    check(name)
    data=pd.read_csv(SRC/name,dtype={'mask':str})
    data=data[data.idx<n]
    idx=pd.MultiIndex.from_product([MODELS,ARMS,range(n)])
    z=data.set_index(['model','mask','idx']).loc[idx,'y'].values
    assert z.size==len(data)==n*32 and np.isin(z,[0,1]).all()
    return z.astype(int).reshape(4,8,6,n//6)
def info(name,n):
    rows=[json.loads(l)['info'] for l in (SRC/name).read_text().splitlines()[:n]]
    assert [r['op'] for r in rows]==np.repeat(TYPES,n//6).tolist()
    return rows
def shortlist(s):
    # Sets of top four with uniform tie averaging at the boundary.
    sets=[p for p in combinations(range(8),4) if s[list(p)].min()>=np.delete(s,p).max()]
    return np.array([sum(a in p and b in p for p in sets)/len(sets) for a,b in PAIRS])
def plan(hist,a,b):
    old=hist[:,a]-hist[:,b]
    k=hist.sum((0,1))
    return dict(transfer=np.abs(old).sum(0),random=np.zeros_like(k),variance=k*(24-k)),old.sum()
def decide(groups):
    # Signed local differences in {-1,0,1}. Integer polynomial coefficients count
    # all possible combinations of tied questions, not just a single draw.
    hist=[np.bincount(g+1,minlength=3) for g in groups]
    z=np.array([1])
    for h in hist:z=np.convolve(z,h)
    den=math.prod(len(g) for g in groups)
    assert z.sum()==den and len(z)==13
    return dict(p_a=(z[7:].sum()+z[6]/2)/den,tie=z[6]/den,
                split=np.mean([np.mean(g!=0) for g in groups]),combinations=den,
                margin=np.mean([g.mean() for g in groups]))
def make(x):
    rec=[];tickets=[]
    for j,name in enumerate(MODELS):
        hist=np.delete(x,j,0)
        top=shortlist(hist.sum((0,2,3)))
        assert np.isclose(top.sum(),6)
        print(name,'source totals',hist.sum((0,2,3)).tolist(),'strong pairs',sum(top>0))
        for n,(a,b) in enumerate(PAIRS):
            base=dict(model=name,a=ARMS[a],b=ARMS[b],strong=top[n])
            scores,d=plan(hist,a,b)
            for m,s in scores.items():
                choices=[np.flatnonzero(v==v.max()) for v in s]
                groups=[]
                for t,ids in enumerate(choices):
                    # Only tied, eligible outcomes of this target and candidate pair.
                    groups.append(x[j,a,t,ids]-x[j,b,t,ids])
                    tickets.append(dict(**base,method=m,task=TYPES[t],n=len(ids),ids=' '.join(str(i+8*t) for i in ids)))
                ans=decide(groups)
                rev=decide([-g for g in groups])
                assert np.isclose(ans['p_a']+rev['p_a'],1)
                rec.append(dict(**base,method=m,**ans))
            rec.append(dict(**base,method='history',p_a=float((np.sign(d)+1)/2),tie=float(d==0),combinations=1))
    return pd.DataFrame(rec),pd.DataFrame(tickets)
def run():
    info('dev.jsonl',48)
    x=matrix('dev.csv',48)
    z,q=make(x)
    assert len(z)==448 and len(q)==2016
    z.to_csv(HERE/'decisions.csv',index=False)
    q.to_csv(HERE/'tickets.csv',index=False)
    print('dev decisions',len(z),'allocation sets',len(q))
    print(z.groupby('method')[['split','tie']].mean().round(4))
    files=['PLAN.md','select_pairs.py','decisions.csv','tickets.csv']
    (HERE/'decisions.sha256').write_text(''.join(hashlib.sha256((HERE/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
if __name__=='__main__':run()
