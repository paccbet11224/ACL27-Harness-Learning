"""Summarize warm-start wins, plateaus and paired outcomes; keep split counts separate from unique tasks."""
import numpy as np, pandas as pd,json
d=pd.read_csv('masked_local_rounds.csv')
assert len(d)==1200 and all(d.episodes==7*(1+d.stage)+d.probe)
z=d.pivot_table(index=['model','split'],columns=['method','stage'],values='acc')
for b in [15,22,28,36]:
    # Last completed round affordable at this solver budget. No target test selection.
    f=d.query('episodes<=@b').sort_values('stage').groupby(['model','method','split']).tail(1)
    print('budget',b,f.groupby('method').acc.mean().round(4).to_dict())
for method in ['scratch','direct','pop','cap','full']:
    final=d[(d.stage==3)&(d.method==method)]
    print(method,'accepted',sum(p['accepted'] for h in final.history for p in json.loads(h)),
          'first layer votes',final.history.map(lambda h:int(json.loads(h)[0]['before'],2)^int(json.loads(h)[0]['proposal'],2)).value_counts().to_dict())
print('per model cap-pop pp',((z['cap',3]-z['pop',3])*100).groupby('model').mean())
print('per model initial cap-pop pp',((z['cap',0]-z['pop',0])*100).groupby('model').mean())
