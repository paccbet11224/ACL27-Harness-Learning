"""Fresh pages only. Each page is one unit even when repeated."""
from analysis import *
def choices(plan):
    assert plan['models']==models and plan['arms']==plus
    return np.array([plus.index(q) for q in plan['individual']]),plus.index(plan['shared'])
def reversals(dev,attempts):
    x=attempts.mean(0);s=x.mean(2)
    rows=[]
    mean=dev.mean(2)
    rng=np.random.default_rng(1216)
    strata=np.arange(x.shape[2])//16
    assert x.shape==(4,8,96)
    # Stratified nonparametric bootstrap from task triplet means. Share the draws.
    be=score(x,boot(strata,np.ones(6)/6,n=50000))-s
    for a,b,i,j in reversal(x):
        if i>=j:continue
        if mean[i,b]-mean[i,a]<mean[j,b]-mean[j,a]-1e-10:i,j=j,i
        row=dict(lo=plus[a],hi=plus[b],on=models[i],off=models[j])
        for key,m,f,g in [('on',i,b,a),('off',j,a,b)]:
            ds=mean[m,f]-mean[m,g]
            d=s[m,f]-s[m,g]
            row[key+'_dev']=ds*100
            row[key+'_pp']=d*100
            row[key+'_regret']=(s[m].max()-s[m,f])*100
            error=be[:,m,f]-be[:,m,g]
            row[key+'_p']=(1+np.sum(error>=d-1e-12))/(len(be)+1) if np.std(error)>1e-10 else 1.
            for t,trial in enumerate(attempts):
                u=trial[m,f]-trial[m,g]
                row[key+str(t+1)]=100*u.mean()
                win=sum(u>0);n=sum(u!=0)
                row[key+str(t+1)+'_p']=binomtest(win,n,p=.5,alternative='greater').pvalue if n else 1.
        row['dev_sign']=min(row['on_dev'],row['off_dev'])>1e-9
        row['confirm_sign']=min(row['on_pp'],row['off_pp'])>1e-9
        row['both_5']=min(row['on_pp'],row['off_pp'])>=5-1e-9
        row['p']=max(row['on_p'],row['off_p'])
        row['conservative']=max(row[w+str(t)+'_p'] for w in ['on','off'] for t in [1,2,3])
        rows.append(row)
    t=pd.DataFrame(rows);assert len(t)==42
    t['holm']=holm(t.p)
    t['holm_all_repeats']=holm(t.conservative)
    t.to_csv(root/'holdout_edges.csv',index=False)
    print('42 contrasts: dev opposite, confirm opposite as directed, same both, Holm, all repeats Holm')
    print(t.dev_sign.sum(),t.confirm_sign.sum(),sum(t.dev_sign&t.confirm_sign),sum(t.holm<.05),sum(t.holm_all_repeats<.05))
def main():
    plan=json.loads((root/'choices.json').read_text())['eight']
    k,h=choices(plan)
    dev=matrix(pd.read_csv(root/'dev.csv',dtype={'mask':str}))
    assert (order(dev.mean(2))[0]==k).all() and order(dev.mean(2))[1]==h
    parts=[pd.read_csv(root/f'confirm{r}.csv',dtype={'mask':str}) for r in [1,2,3]]
    attempted=np.array([matrix(d,n=96) for d in parts])
    groups=np.arange(96)//16
    q=[]
    for w,name in [(np.ones(6)/6,'balanced'),(natural,'weighted')]:
        weight=wts(groups,w)
        samples=boot(groups,w)
        for tag,x in [('main',attempted.mean(0))]+[(str(i+1),v) for i,v in enumerate(attempted)]:
            s=score(x,weight)
            row=dict(dist=name,rep=tag)
            row.update({key:val*100 for key,val in compare(s,score(x,samples),k,h).items()})
            q.append(row)
            if name=='balanced' and tag=='main':
                pd.DataFrame(100*s,columns=plus,index=models).to_csv(root/'holdout_matrix.csv')
                pd.DataFrame(s[:,k]*100,index=models,columns=models).to_csv(root/'holdout_transfer.csv')
                print('per model',100*(s[np.arange(4),k]-s[:,h]))
                r=diff(s,k)
                pd.DataFrame(dict(mask=plus,paired_pp=100*r)).to_csv(root/'vs_all.csv',index=False)
                # Fixed policy vs development shared. Hoeffding worst case per page.
                change=np.mean(k!=h);radius=change*np.sqrt(2*(weight@weight)*np.log(40))
                print('Hoeffding fixed policy +/- pp',100*radius)
                print('Hoeffding Gap upper pp',min(100,100*(gap(s)+np.sqrt(2*(weight@weight)*np.log(2*4*28/.05)))))
    out=pd.DataFrame(q);print(out.round(3).to_string(index=False))
    out.to_csv(root/'holdout_summary.csv',index=False)
    reversals(dev,attempted)
    print('discordance in triplicates',np.ptp(attempted,axis=0).mean())
    pd.concat(parts,keys=range(1,4),names=['rep']).reset_index().groupby(['rep','model','mask'])[['turns','prompt','completion','limit','overflow','submitted','elapsed']].mean().to_csv(root/'holdout_cost.csv')
if __name__=='__main__':main()
