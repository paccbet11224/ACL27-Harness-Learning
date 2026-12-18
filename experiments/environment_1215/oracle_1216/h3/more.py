"""Distributions and scoring sensitivity for the crossed panel. Post hoc only."""
from analysis import *
from execution_metric import apply
from inspect_extended import inspect
from validation import choices
def main():
    data=[json.loads(l)['entry'] for l in (root/'confirm.jsonl').read_text().splitlines()]
    plan=json.loads((root/'choices.json').read_text())
    allparts=[]
    for rep in [1,2,3]:
        name='confirm'+str(rep)
        df=pd.read_csv(root/(name+'.csv'),dtype={'mask':str})
        hits=apply(data,root/'runs/msq4cuda'/name,df)
        df=df.merge(hits,on=['model','idx','mask','y'],validate='one_to_one')
        df['rep']=rep
        allparts.append(df)
    comb=pd.concat(allparts,ignore_index=True)
    comb['clipped']=(comb['clip']>0).astype(int)
    comb['repaired']=(comb['h2']>0).astype(int)
    grouped=comb.groupby(['model','mask'])[['y','normalized','submitted','turns','limit','overflow','clipped','repaired','completion','prompt','last','both','lost','any_hit']].mean()
    grouped.to_csv(root/'holdout_qdiag.csv')
    print('full panel',comb.groupby('model')[['submitted','limit','overflow','clipped','repaired','completion','prompt']].sum().to_string())
    scored=[]
    for p,masks in [('eight',plus),('six',core)]:
        spec=plan[p]
        k=np.array([masks.index(q) for q in spec['individual']])
        h=masks.index(spec['shared'])
        assert list(masks)==spec['arms']
        for metric in ['y','normalized','last','both','any_hit']:
            a=np.array([matrix(u,n=96,masks=masks,y=metric) for u in allparts]).mean(0)
            s=a.mean(2)
            scored.append(dict(pool=p,metric=metric,gap=100*gap(s),realized=100*diff(s,k)[h],vs_top=100*diff(s,k).min()))
            if p=='eight' and metric=='y':
                d=a.reshape(4,8,6,16).mean(-1).transpose(2,0,1)
                print('apparent by type',np.round(100*gap(d),3),'mean',100*gap(d).mean())
                print('removing each model',np.round([gap(np.delete(s,i,0))*100 for i in range(4)],3))
                print('removing each type',np.round([gap(np.delete(d,i,0).mean(0))*100 for i in range(6)],3))
                print('101->111 change pp',np.round(100*(s[:,5]-s[:,3]),3))
    q=pd.DataFrame(scored);q.to_csv(root/'alternate_metrics.csv',index=False)
    print(q.round(3).to_string(index=False))
    full=pd.concat([pd.read_csv(root/('confirm'+str(i)+'_all.csv'),dtype={'mask':str}).assign(rep=i) for i in [1,2,3]])
    print('all rows',len(full),'prompt, output, calls, overflow, turn cap')
    print(full[['prompt','completion','turns','overflow','limit']].sum().to_dict())
    k,h=choices(plan['eight'])
    for metric in ['turns','prompt','completion','overflow','limit']:
        ss=np.array([matrix(u,n=96,masks=plus,y=metric) for u in allparts]).mean((0,3))
        print(metric,'personal vs shared on 96',round(pol(ss,k),3),round(ss[:,h].mean(),3))
    print('dev 7/42 big (>=5 both) contrasts, retention')
    edge=pd.read_csv(root/'holdout_edges.csv',dtype={'lo':str,'hi':str})
    for v in [0,4.999999]:
        part=edge[(edge.on_dev>v)&(edge.off_dev>v)]
        print(len(part),'keep sign',part.confirm_sign.sum(),'keep >=5',part.both_5.sum(),'p min',part.p.min(),'Holm min',part.holm.min())
    print(edge[(edge.lo=='101')&(edge.hi=='111')&(edge.on==models[1])&(edge.off==models[3])].round(4).to_string(index=False))
if __name__=='__main__': main()
