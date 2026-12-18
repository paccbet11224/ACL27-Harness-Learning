"""Offline audit. No model endpoints or private credentials required."""
from pathlib import Path
from itertools import combinations,product
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
root=Path(__file__).resolve().parent
arms=['0000','1111','1010','0101','1100','0011','1001','0110']
models=['Qwen2.5-3B-Instruct','Qwen3-8B','Llama-3.2-3B-Instruct','gemma-3-4b-it']
families=np.array(['Qwen','Qwen','Llama','Gemma'])
labels=['Qwen2.5 3B','Qwen3 8B','Llama 3.2 3B','Gemma 3 4B']
benches=['alf','db','sci']
def panel(b,ms=models):
    data=[]
    for m in ms:
        path=root/'out'/f'{b}_{m}.jsonl'
        rows=list(map(json.loads,path.open()))
        assert len(rows)==160 and all(x['model']==m and x['bench']==b for x in rows),(path,len(rows))
        for x in rows:
            assert x['steps']==len(x['outputs']) and x['steps']>0 and x['prompt_tokens']>0
            assert x['status'] not in ['SampleStatus.CANCELLED','SampleStatus.TASK_ERROR']
            assert x['score']==100*x['success'] if b!='sci' else (x['score']==x['scores'][-1] and x['peak']==max([0]+x['scores']))
            if b=='sci':assert len(x['scores'])==x['steps']
            x['repeat']=sum(s==t for s,t in zip(x['outputs'],x['outputs'][1:]))
            x['empty']=sum(not s.strip() for s in x['outputs'])
            x['context_episode']=int(x['context_hits']>0)
            if b=='db':x['parsed_calls']=len(x['calls'])
            x['loop']=int(x['status'] in ['SampleStatus.AGENT_INVALID_ACTION','loop'])
            x['limit']=int(x['status'] in ['SampleStatus.TASK_LIMIT_REACHED','budget'])
        data.extend(rows)
    d=pd.DataFrame(data)
    assert not d.duplicated(['model','arm','idx']).any()
    assert d.idx.nunique()==20 and set(d.arm)==set(arms)
    for col in ['kind','goal_hash']+(['game'] if b=='alf' else ['variation'] if b=='sci' else []):
        assert d.groupby('idx')[col].nunique().max()==1,(b,col)
    if b=='alf':assert d.game.nunique()==20
    if b=='sci':assert len(d[['kind','variation']].drop_duplicates())==20
    assert d.groupby(['model','arm']).size().eq(20).all()
    return d
def split_masks(kinds,bykind=False):
    ks=np.array(kinds);groups=[np.flatnonzero(ks==k) for k in sorted(set(ks))]
    if bykind:
        subsets=(np.concatenate(x) for x in combinations(groups,len(groups)//2) if sum(map(len,x))==10)
    else:
        choices=[[s for n in sorted({len(g)//2,(len(g)+1)//2}) for s in combinations(g,n)] for g in groups]
        subsets=(sum(x,()) for x in product(*choices) if sum(map(len,x))==10)
    w=np.array([np.isin(np.arange(20),s) for s in subsets])
    assert len(w)>0 and np.all(w.sum(1)==10) and np.allclose(w.mean(0),.5)
    return w
def winners(x):
    w=x==x.max(-1,keepdims=True)
    return w/w.sum(-1,keepdims=True)
def residual(x):
    return x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-1,-2),keepdims=True)
def stats(b,d,col='score',bykind=False,arms=arms):
    kinds=d.groupby('idx').kind.first().to_numpy()
    w=split_masks(kinds,bykind)
    v=d.pivot(index=['model','arm'],columns='idx',values=col).reindex(pd.MultiIndex.from_product([models,arms])).to_numpy().reshape(4,len(arms),20)
    z=v.mean(2)
    train=np.einsum('si,mai->sma',w,v)/10
    test=np.einsum('si,mai->sma',~w,v)/10
    own=(winners(train)*test).sum(2)
    pool=(winners(train.mean(1,keepdims=True))*test).sum(2)
    other=np.stack([(winners(train[:,families!=f].mean(1))*test[:,i]).sum(1) for i,f in enumerate(families)],axis=1)
    rank=lambda x:rankdata(x,axis=-1)-(len(arms)+1)/2
    t,u=rank(train),rank(test)
    den=np.sqrt((t*t).sum(-1)*(u*u).sum(-1))
    rho=np.divide((t*u).sum(-1),den,out=np.full_like(den,np.nan),where=den>0)
    detail=[]
    for i,m in enumerate(models):
        r=rho[:,i];ok=np.isfinite(r)
        detail.append(dict(bench=b,metric=col,split='category' if bykind else 'matched',model=m,lo=z[i].min(),hi=z[i].max(),spread=np.ptp(z[i]),best=' '.join(arms[j] for j in np.flatnonzero(z[i]==z[i].max())),rho=r[ok].mean() if ok.any() else np.nan,defined=ok.mean(),own=own[:,i].mean(),pool=pool[:,i].mean(),other=other[:,i].mean(),delta=(own-pool)[:,i].mean()))
    raw=z.max(1).mean()-z.mean(0).max()
    delta=(own-pool).mean(1)
    tt=residual(train);uu=residual(test)
    norm=np.sqrt((tt**2).mean()*(uu**2).mean())
    a=dict(bench=b,metric=col,split=detail[0]['split'],splits=len(w),shared=z.mean(0).max(),shared_best=' '.join(arms[i] for i in np.flatnonzero(z.mean(0)==z.mean(0).max())),oracle=z.max(1).mean(),oracle_gap=raw,own=own.mean(),pool=pool.mean(),other=other.mean(),own_pool=delta.mean(),own_other=(own-other).mean(),win=(delta>1e-8).mean(),p10=np.percentile(delta,10),p90=np.percentile(delta,90),rho_defined=np.isfinite(rho).mean(),rho=np.nanmean(rho) if np.isfinite(rho).any() else np.nan,interaction_rms=np.sqrt((residual(z)**2).mean()),interaction_cv_product=(tt*uu).mean(),interaction_corr=(tt*uu).mean()/norm if norm else np.nan)
    return a,detail
def main():
    summary=[];details=[];panels=[];effects=[]
    for b in benches:
        d=panel(b);panels.append(d)
        for col in (['score','peak','completion'] if b=='sci' else ['score']):
            if col=='completion':d[col]=d.success*100
            for mode in (False,True):
                a,det=stats(b,d,col,mode);summary.append(a);details+=det
        for m,g in d.groupby('model'):
            for j in range(4):
                cond=g.arm.str[j]=='1'
                effects.append(dict(bench=b,model=m,switch='H'+str(j+2),effect=g[cond].score.mean()-g[~cond].score.mean()))
    d=pd.concat(panels,ignore_index=True)
    assert len(d)==1920
    d.groupby(['bench','model','arm']).agg(n=('score','size'),score=('score','mean'),success=('success','mean'),steps=('steps','mean'),prompt_tokens=('prompt_tokens','sum'),completion_tokens=('completion_tokens','sum'),seconds=('seconds','sum')).to_csv('cells.csv')
    q=d.groupby(['bench','model']).agg(n=('score','size'),score=('score','mean'),success=('success','mean'),steps=('steps','sum'),repeated=('repeat','sum'),empty=('empty','sum'),loops=('loop','mean'),limit=('limit','mean'),contexts=('context_episode','sum'),context_hits=('context_hits','sum'),prompt_tokens=('prompt_tokens','sum'),completion_tokens=('completion_tokens','sum'),seconds=('seconds','sum'),calls=('parsed_calls','sum'))
    q['repeat_rate']=q.repeated/(q.steps-q.n)
    q['db_call_rate']=q.calls.where(q.index.get_level_values(0)=='db')/q.steps
    q.to_csv('diagnostics.csv')
    d.drop_duplicates(['bench','idx'])[['bench','idx','kind','variation','game','goal_hash']].sort_values(['bench','idx']).to_csv('panel.csv',index=False)
    for name,records in [('summary',summary),('by_model',details),('effects',effects)]:
        pd.DataFrame(records).to_csv(name+'.csv',index=False,float_format='%.6f')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print('Verified',len(d),'main rows,',d.prompt_tokens.sum(),'input,',d.completion_tokens.sum(),'output')
    n=pd.DataFrame(map(json.loads,(root/'out'/f'native_{models[2]}.jsonl').open()))
    assert len(n)==40 and set(n.arm)=={'0000','1111'} and n.model.eq(models[2]).all()
    pairs=n.merge(d[(d.model==models[2])&(d.bench=='alf')],on=['idx','goal_hash','game','arm'],validate='one_to_one',suffixes=('_native','_text'))
    assert len(pairs)==40
    pairs[['idx','arm','score_native','score_text','steps_native','steps_text','status_native','status_text']].to_csv('native_control.csv',index=False)
    print(pairs.groupby('arm')[['score_native','score_text']].mean())
if __name__=='__main__':main()
