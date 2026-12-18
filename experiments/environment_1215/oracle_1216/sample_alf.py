import pandas as pd,hashlib
a=pd.read_csv('alf.csv')
a['key']=a.path.map(lambda p:hashlib.sha256(('oracle1216|'+p).encode()).hexdigest())
a=a.sort_values('key')
s=a[a.life_idx.isin([0,10,25,57,71,92])]
t=a[(a.split=='train') & (a.solvable==True)].groupby('kind').head(2)
print(t.kind.value_counts())
for f,v in [('smoke',s),('sample',t)]:
    open(f+'.txt','w').write('\n'.join(v.path)+'\n')
