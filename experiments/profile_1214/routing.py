"""Exploratory cross-fitted policy. Only historical models may determine whether to spend."""
from replay import *
from scipy.stats import wilcoxon
def score(y,pr,dv,ts,b):
    rank=np.argsort(-pr)
    ids=rank[:b]
    return np.mean([y[ids[np.argmax(y[ids,t])],ts].mean()-y[rank[0],ts].mean() for t in dv])
def eval_gate(task,ms,x,cost,base,splits,subset):
    rng=np.random.default_rng(1214)
    b=8 if task=='DB' else 5
    arch=np.array([orig.STRICT_ARCH[m] for m in ms])
    n,c,k=x.shape
    out=[]
    # Evaluate every possible one-query task separately, with all other tasks held out.
    for family in sorted(set(arch)):
        train=np.flatnonzero(arch!=family)
        if len(set(arch[train]))<2:continue
        # Inner validation, grouping by base architecture.
        benefits=[]
        for j in train:
            hist=train[arch[train]!=arch[j]]
            prior=x[hist].mean((0,2))
            y=x[j]
            benefits.append(np.mean([score(y,prior,[t],np.delete(np.arange(k),t),b) for t in range(k)]))
        probe=np.mean(benefits)>1e-9
        for i in np.flatnonzero(arch==family):
            y=x[i]
            prior=x[train].mean((0,2))
            ids=np.argsort(-prior)[:b]
            for t in range(k):
                ts=np.delete(np.arange(k),t)
                scores=y[:,ts].mean(1)-base[i,ts].mean()
                pop=scores[ids[0]]
                alt=scores[ids[np.argmax(y[ids,t])]]
                # Low-budget sequence, prior tie break and no score normalization.
                r=dict(sample=subset,domain='DB' if task=='DB' else 'CMU',model=ms[i],task=task,arch=family,dev=t,
                       train_est=np.mean(benefits),pop=pop,screen=alt,gate=alt if probe else pop,
                       probes=b*int(probe),screen_tokens=cost[i,ids,t].sum(),gate_tokens=cost[i,ids,t].sum()*probe)
                for j in range(1,b+1):
                    r['top'+str(j)]=scores[ids[np.argmax(y[ids[:j],t])]]
                out.append(r)
    return out
if __name__=='__main__':
    errors=pd.read_csv('errors.csv')
    results=[]
    for task,ms,x,cost,base,splits in load():
        results+=eval_gate(task,ms,x,cost,base,splits,'all')
        if task!='DB':
            for name,drop in [('12models',{'Qwen2.5-14B-Int4','Ministral-8B-Instruct-2410'}),('no_api_errors',set(errors.query('task==@task and affected>0').model))]:
                keep=[i for i,m in enumerate(ms) if m not in drop]
                results+=eval_gate(task,[ms[i] for i in keep],x[keep],cost[keep],base[keep],splits,name)
    d=pd.DataFrame(results)
    d.to_csv('routing_raw.csv',index=False)
    a=d.groupby(['sample','domain','task']).mean(numeric_only=True).reset_index()
    a.to_csv('routing_tasks.csv',index=False)
    print(a.groupby(['sample','domain']).mean(numeric_only=True).round(5).to_string())
    print(a[a['sample']=='all'][['task','pop','screen','gate','probes']])
