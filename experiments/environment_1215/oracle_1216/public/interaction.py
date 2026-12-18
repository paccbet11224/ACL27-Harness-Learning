"""Post hoc, exhaustive directions. Comparisons sharing cells are correlated."""
import pandas as pd,numpy as np,itertools
from prepare import get,weights,root
from evaluate import scoring,gap
m,h,t,a=get()
x=np.nanmean(a['y'],3)
out=[]
for b in ['both',*t.benchmark.unique()]:
    parts={}
    for part in ['dev','confirm','all']:
        d=t if b=='both' else t[t.benchmark==b]
        if part!='all':d=d[d.part==part]
        parts[part]=scoring(x[:,:,d.index],weights(d))
    d,v,z=parts.values()
    g=[]
    for i,j in itertools.combinations(range(len(m)),2):
        for f,l in itertools.combinations(range(len(h)),2):
            ds=d[[i,j],f]-d[[i,j],l]
            vs=v[[i,j],f]-v[[i,j],l]
            zs=z[[i,j],f]-z[[i,j],l]
            def rev(diff,threshold=1e-10):return diff.min()<=-threshold and diff.max()>=threshold
            both=rev(ds) and (vs*ds>1e-12).all()
            large=rev(ds,.05-1e-10)
            g.append([rev(ds),both,large,large and both,large and both and rev(vs,.05-1e-10),rev(zs,.05-1e-10)])
    print(b,'N, dev opposite, preserved, dev>=5 each, preserved sign, preserved >=5 each, whole>=5 each',len(g),np.sum(g,axis=0))
    print('dev shared, confirmed fixed policy, shared on confirm, gap pooled',h[d.mean(0).argmax()],v[np.arange(len(m)),d.round(12).argmax(1)].mean()*100,v[:,d.mean(0).argmax()].mean()*100,gap(z)*100)
    if b!='both':
        base=v[:,d.mean(0).round(12).argmax()]
        pers=v[np.arange(len(m)),d.round(12).argmax(1)]
        out.append([gap(z),pers.mean()-base.mean()])
print('benchmark-conditioned pooled gap and dev selection gain vs benchmark-only pp',np.mean(out,0)*100)
pairs=[]
for i,j in itertools.combinations(range(len(m)),2):
    for f,l in itertools.combinations(range(len(h)),2):
        u,w=f,l
        scores={}
        for part in ('dev','confirm','all'):
            subset=t if part=='all' else t[t.part==part]
            scores[part]=scoring(x[:,:,subset.index],weights(subset))
        D,V,Z=scores.values()
        if D[i,f]<D[i,l]:u,w=l,f
        arow={'first':m[i],'second':m[j],'arm1':h[u],'arm2':h[w]}
        for name,k in scores.items():
            arow[name+'_a']=(k[i,u]-k[i,w])*100
            arow[name+'_b']=(k[j,w]-k[j,u])*100
            arow[name+'_worst_regret']=max(k[i].max()-k[i,u],k[j].max()-k[j,w])*100
        pairs.append(arow)
q=pd.DataFrame(pairs)
q.to_csv(root/'all_pairs.csv',index=False)
strong=q[(q[['dev_a','dev_b','confirm_a','confirm_b']]>=5-1e-8).all(axis=1)]
print('strong replicated pairs within 2pp of both maxima: dev, confirm, both',sum(strong.dev_worst_regret<=2),sum(strong.confirm_worst_regret<=2),sum(strong[['dev_worst_regret','confirm_worst_regret']].max(axis=1)<=2))
print('systems in replicated pairs',pd.concat([strong.arm1,strong.arm2]).value_counts().to_dict())
print('model pairs',strong.groupby(['first','second']).size().to_dict())
