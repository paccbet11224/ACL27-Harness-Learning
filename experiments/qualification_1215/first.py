from records import *
import csv
rr=[r for r in read('dev') if r['model']==models[0] and r['bench']=='grid' and r['arm'] in [zero,full]]
assert len(rr)==40
results=[]
for i in sorted({r['idx'] for r in rr}):
    x,y=sorted([r for r in rr if r['idx']==i],key=lambda r:r['arm'])
    assert x['layout']==y['layout']
    results.append(dict(idx=i,kind=x['kind'],base=x['success'],full=y['success'],steps_base=x['steps'],steps_full=y['steps'],pt_base=x['pt'],pt_full=y['pt'],**{k:v for k,v in y.items() if k.startswith('fire_')}))
with open('first_pairs.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
