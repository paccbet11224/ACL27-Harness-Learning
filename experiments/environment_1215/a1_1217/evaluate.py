"""Assess frozen A1 decisions on the 96 complete held-out questions only."""
from select_pairs import *
def load():
    for l in (HERE/'decisions.sha256').read_text().splitlines():
        h,f=l.split()
        assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h
    a=info('dev.jsonl',48); b=info('confirm.jsonl',96)
    for key in ['title','question','table','content']:
        assert not {r[key] for r in a}&{r[key] for r in b}
    print('Disjoint by title, question, table ID, content; 48 vs 96')
    x=np.stack([matrix(f'confirm{r}_all.csv',96) for r in (1,2,3)],axis=0).reshape(3,4,8,96)
    check('holdout_matrix.csv')
    assert np.allclose(x.mean((0,3))*100,pd.read_csv(SRC/'holdout_matrix.csv',index_col=0).loc[MODELS,ARMS].values)
    return pd.read_csv(HERE/'decisions.csv',dtype={'a':str,'b':str}),x
def main():
    z,x=load()
    mi=[(m,ARMS[a],ARMS[b],k) for m in MODELS for a,b in PAIRS for k in METHODS]
    z=z.set_index(['model','a','b','method']).loc[mi].reset_index()
    def col(q):return z[q].values.reshape(4,28,4)
    p=col('p_a')
    left,right=np.array(PAIRS).T
    # [target,pair,method,round,page]
    a=x[:,:,left,:].transpose(1,2,0,3)[:,:,None]
    b=x[:,:,right,:].transpose(1,2,0,3)[:,:,None]
    out=b+(a-b)*p[:,:,:,None,None]
    z['test_a']=np.broadcast_to(a.mean((-1,-2)),p.shape).flatten()
    z['test_b']=np.broadcast_to(b.mean((-1,-2)),p.shape).flatten()
    z['picked_acc']=out.mean((-1,-2)).flatten()
    z['diff_vs_random_pp']=100*(out-out[:,:,1:2]).mean((-1,-2)).flatten()
    z['diff_vs_variance_pp']=100*(out-out[:,:,2:3]).mean((-1,-2)).flatten()
    z['diff_vs_history_pp']=100*(out-out[:,:,3:4]).mean((-1,-2)).flatten()
    z.to_csv(HERE/'pairs.csv',index=False)
    bt=np.random.default_rng(121701).multinomial(16,[1/16]*16,size=(20000,6)).reshape(-1,96)/96
    allw=np.ones((4,28))
    strong=col('strong')[:,:,0]
    scopes={'all':allw,'strong':strong}
    for j,m in enumerate(MODELS):
        for prefix,keep in [('only',np.arange(4)==j),('drop',np.arange(4)!=j)]:
            scopes[prefix+'_'+m]=allw*keep[:,None]
            scopes['strong_'+prefix+'_'+m]=strong*keep[:,None]
    for k,arm in enumerate(ARMS):
        scopes['exclude_'+arm]=allw*((left!=k)&(right!=k))[None,:]
    lines=[]
    for scope,w in scopes.items():
        f=w/w.sum()
        vals=np.einsum('ij,ijkrs->krs',f,out)
        byq=vals.mean(1)
        scores=byq.mean(1)
        delta=byq[0]-byq
        ci=np.quantile(bt@delta.T,[.025,.975],axis=0)
        oracle=(np.maximum(a.mean((-1,-2)),b.mean((-1,-2)))[:,:,0]*f).sum()
        for k,m in enumerate(METHODS):
            lines.append(dict(scope=scope,method=m,n=w.sum(),acc=100*scores[k],ours_minus_pp=100*delta[k].mean(),lo=100*ci[0,k],hi=100*ci[1,k],
                      split=100*(col('split')[:,:,k]*f).sum(),tie=100*(col('tie')[:,:,k]*f).sum(),
                      pair_oracle=100*oracle,**{f'delta_r{r+1}':100*(vals[0,r]-vals[k,r]).mean() for r in range(3)}))
    t=pd.DataFrame(lines)
    t.to_csv(HERE/'summary.csv',index=False)
    print(t[t.scope.isin(['all','strong'])].round(4).to_string(index=False))
    print(t.pivot(index='scope',columns='method',values='ours_minus_pp').round(3).to_string())
    print(t[t.scope.str.startswith('only')].pivot(index='scope',columns='method',values='acc').round(3))
if __name__=='__main__':main()
