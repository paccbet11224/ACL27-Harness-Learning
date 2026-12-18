"""Re-evaluate using only dev items on historical models, and row-level API error flags."""
from replay import *
def main():
    out=[]
    for task,ms,x,cost,base,splits in load():
        b=8 if task=='DB' else 5
        arms=cap.ARM_TO_IDX if task=='DB' else {a:j for j,a in enumerate(orig.PATCHES)}
        if task=='DB':
            df=pd.concat(pd.read_json(f,lines=True) for f in (P/'results_dbbench').glob('db_*.jsonl'))
            df['uid']=df.task_idx
        else:
            df=pd.concat(pd.read_json(f,lines=True) for f in (P/'results').glob('runs_*.jsonl'))
            df=df[(df.task==task)&df.harness.isin(orig.CORE_HARNESSES)]
            df=df.groupby('instance_id').filter(lambda v:len(v)==len(ms)*6)
            df['uid']=df.instance_id
        flags=df.groupby(['model','uid']).api_errors.max().unstack().loc[ms].values>0
        assert flags.shape==(len(ms),x.shape[2])
        for i,m in enumerate(ms):
            train=orig.get_train_indices(ms,i,'LOFO_strict')
            for sid,(dev,test) in enumerate(splits):
                p=x[train][:,:,dev].mean(axis=(0,2))
                rank=np.argsort(-p)
                score=x[i][:,test].mean(1)-base[i,test].mean()
                for t in dev:
                    r=dict(domain='DB' if task=='DB' else 'CMU',task=task,model=m,arch=orig.STRICT_ARCH[m],split=sid,instance=t,dev_api_error=int(flags[i,t]),test_api_error=int(flags[i,test].any()),oracle=score.max())
                    for k in range(1,b+1):
                        sel=rank[:k][np.argmax(x[i,rank[:k],t])]
                        r['top'+str(k)]=score[sel]
                        r['ptok'+str(k)]=cost[i,rank[:k],t].sum() if k>1 else 0
                    out.append(r)
    d=pd.DataFrame(out)
    d.to_csv('disjoint_items.csv.gz',index=False)
    for name,sub in [('all',d),('no_target_errors',d.query('dev_api_error==0 and test_api_error==0'))]:
        g=sub.groupby(['domain','task','model']).mean(numeric_only=True)
        print(name,len(g),g.groupby('domain').mean().round(5).to_string())
    r=pd.read_csv('routing_raw.csv')
    for name,sub in r.groupby(['sample','domain']):
        g=sub.groupby(['arch','model']).mean(numeric_only=True)
        print(name,'top3 - screen by arch', (g.top3-g.screen).groupby('arch').mean().round(4).to_dict())
        if name[0]=='all':
            a=g.top3-g.screen
            print('paired model bootstrap, delta/CI, counts W/T/L',a.mean(),np.quantile(np.random.default_rng(1214).choice(a,(20000,len(a))).mean(1),[.025,.975]),sum(a>1e-8),sum(abs(a)<=1e-8),sum(a< -1e-8))
if __name__=='__main__':main()
