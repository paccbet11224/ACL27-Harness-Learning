from analyze import *
d=panel('alf')
subset=[a for a in arms if a[2]=='1']
print('H4 enabled only, descriptive secondary check')
a,details=stats('alf',d,arms=subset)
print(a)
pd.DataFrame([a]).to_csv('h4_summary.csv',index=False)
pd.DataFrame(details).to_csv('h4_models.csv',index=False)
# At first context limit, some scores might change with a longer context.
print('ALF context-hit fractions')
print(d.groupby('model').context_episode.mean())
print('Overall vs after dropping any game with a context hit on any model or arm')
mask=d.groupby('idx').context_episode.transform('max')==0
print('Items remaining',d[mask].idx.nunique())
if mask.any():print(d[mask].groupby(['model','arm']).score.mean().unstack().round(2))
s=panel('sci')
s['negative']=s.score.lt(0)
print(s.groupby('model').agg({'score':'mean','peak':'mean','negative':'sum','success':'sum'}))
