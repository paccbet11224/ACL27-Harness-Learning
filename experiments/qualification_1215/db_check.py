from design import *
import gzip,csv
def loadsub(folder):
    return { (x['arm'],x['idx']):x for x in map(json.loads,gzip.open(P/folder/f'db_{models[0]}_dev.jsonl.gz')) if x['arm'] in (zero,full)}
original=loadsub('db_v1'); current=loadsub('out')
assert original.keys()==current.keys() and len(current)==40
rows=[]
for a,i in sorted(original):
    row={'arm':a,'idx':i}
    for k,c in [('old',original),('new',current)]:
        r=c[a,i];tr=r['trace']
        if k=='new':assert all(t['adapter']=='v2' for t in tr)
        row.update({k+'_success':r['success'],k+'_steps':len(tr),k+'_parsed':sum(t['parsed'] for t in tr)})
    assert original[a,i]['trace'][0]['raw']==current[a,i]['trace'][0]['raw']
    rows.append(row)
with open('db_parser.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for a in [zero,full]:
    print(a,{k:sum(x[k] for x in rows if x['arm']==a) for k in list(rows[0])[2:]})
