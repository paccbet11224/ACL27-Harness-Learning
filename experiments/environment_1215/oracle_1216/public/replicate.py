"""Exploratory check of large opposite effects selected by fixed development thresholds."""
from prepare import get,weights,root
from evaluate import scoring,bootstrap,holm
import itertools,numpy as np,pandas as pd
m,h,d,y=get('main','dev')
_,_,c,u=get('main','confirm')
ds=scoring(np.nanmean(y['y'],3),weights(d))
x=np.nanmean(u['y'],3)
test=scoring(x,weights(c))
boot=scoring(x,bootstrap(c,20000))
pairs=[]
for i,j in itertools.combinations(range(len(m)),2):
    for a,b in itertools.permutations(range(len(h)),2):
        if min(ds[i,a]-ds[i,b],ds[j,b]-ds[j,a])<.05-1e-9:continue
        row={'m1':m[i],'m2':m[j],'a':h[a],'b':h[b]}
        ps=[]
        for k,f,g,name in [(i,a,b,'first'),(j,b,a,'second')]:
            v=test[k,f]-test[k,g]
            row[name]=100*v
            row[name+'_regret']=100*(test[k].max()-test[k,f])
            z=boot[:,k,f]-boot[:,k,g]
            ps.append((1+sum(z-v>=v-1e-12))/(1+len(z)))
            raw=u['y'][k,f]-u['y'][k,g]
            row[name+'_positive_attempts']=int(sum(weights(c)@np.nan_to_num(raw,nan=-1)>1e-10))
        row['joint_p']=max(ps)
        pairs.append(row)
f=pd.DataFrame(pairs)
assert len(f)==62
f['holm']=holm(f.joint_p)
f.sort_values('joint_p').to_csv(root/'selected_reversals.csv',index=False)
print(len(f),'nominal',sum(f.joint_p<.05),'adjusted',sum(f.holm<.05))
print('each of 3 attempts positive in both models',sum((f.first_positive_attempts==3)&(f.second_positive_attempts==3)))
print(f.sort_values('joint_p').head(3).round(4).to_string(index=False))
