"""Pre-inference flags only, preserving all 48 items in main analysis."""
import json,sqlite3,re,csv,collections
from pathlib import Path
p=Path(__file__).resolve().parent
db=sqlite3.connect((p/'data/dev.db').as_uri()+'?mode=ro&immutable=1',uri=True)
qs=[json.loads(l) for l in open(p/'data/dev.jsonl')]
out=[]
for i,r in enumerate(map(json.loads,open(p.parent/'h3/dev.jsonl'))):
    info=r['info']
    q=qs[int(info['idx'])]['sql']
    t='table_'+info['table'].replace('-','_')
    sql='SELECT COUNT(*) FROM '+t
    args=[]
    for j,k,x in q['conds']:
        sql+=(' AND ' if args else ' WHERE ')+f'col{j}'+['=','>','<'][k]+'?'
        args.append(x.lower() if isinstance(x,str) else x)
    n,=db.execute(sql,args).fetchone()
    op=info['op']
    row=dict(i=i,source_id=info['idx'],op=op,matching_rows=n,multi_agg=int(n>=2 and op in ['SUM','MAX','MIN','AVG']),question=r['entry']['description'],label='|'.join(r['entry']['label']))
    row['review']= {5:'asks for number of games but label uses AVG of February',31:'query also uses fastest lap',32:'number of losses vs row count',33:'pick number vs row count',34:'total goals vs row count',38:'points vs row count',39:'grid number vs row count'}.get(i,'')
    row['num_zero']=int(row['label'] in ('0','0.0'))
    out.append(row)
with (p/'quality.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('matched rows',collections.Counter(r['matching_rows'] for r in out))
print('number of multirow numeric aggregations',sum(r['multi_agg'] for r in out))
print('review flags',sum(bool(r['review']) for r in out),'zero labels',sum(r['num_zero'] for r in out))
