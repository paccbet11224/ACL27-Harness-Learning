from design import *
import records,pandas as pd
records.P=P/'live'
for b in ['grid','db','alf']:
    (records.P/f'{b}.json').write_bytes((P/f'{b}.json').read_bytes())
df=pd.DataFrame(records.read('dev'))
df=df[df.arm.isin([zero,full])]
print(len(df))
out=[]
for b,x in df.groupby('bench'):
    w=x.pivot(index=['model','idx'],columns='arm',values='success').dropna()
    print(b,x.shape,len(w))
    for m,g in w.groupby(level=0):
        a=x[x.model==m]
        o=dict(bench=b,model=m,n=len(g),base=int(g[zero].sum()),full=int(g[full].sum()),gain=round((g[full]-g[zero]).mean()*100,1),wins=int((g[full]>g[zero]).sum()),losses=int((g[full]<g[zero]).sum()),backend=a.backend.iloc[0],parsed=round(100*a.parsed_steps.sum()/a.steps.sum(),1))
        out.append(o)
    print(w.sum(), (w[full]-w[zero]).mean()*100)
    print(x.groupby('arm')[['pt','ct','steps']].mean())
    print(x.groupby(['arm','kind']).success.agg(['sum','count']))
v=pd.DataFrame(out);print(v.to_string(index=False));v.to_csv('live/status.csv',index=False)
