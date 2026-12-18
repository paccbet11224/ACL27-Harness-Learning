from panel import *
from collections import Counter
def qualify(split):
    pool=make(split)
    queries=rows(root/'data'/f'{split}.jsonl')
    db=sqlite3.connect((root/'data'/f'{split}.db').as_uri()+'?mode=ro&immutable=1',uri=True)
    keys=['title','content','question']
    used={r['info'][k] for r in rows(root.parent/'h3/candidates.jsonl') for k in keys}
    out=[]
    for r in pool:
        d=r['info'];op=d['op']
        if op not in ('SUM','AVG','MAX','MIN') or any(d[k] in used for k in keys):continue
        q=queries[int(d['idx'])]['sql']
        t='table_'+d['table'].replace('-','_')
        sql='SELECT col'+str(q['sel'])+' FROM '+t
        args=[]
        for j,k,x in q['conds']:
            sql+=(' AND ' if args else ' WHERE ')+f'col{j}'+['=','>','<'][k]+'?'
            args.append(x.lower() if isinstance(x,str) else x)
        vals=[v[0] for v in db.execute(sql,args)]
        if len(set(vals))<2 or not all(isinstance(v,(int,float)) for v in vals):continue
        y={'SUM':sum,'MIN':min,'MAX':max,'AVG':lambda z:sum(z)/len(z)}[op](vals)
        if abs(y-float(r['entry']['label'][0]))>1e-6:continue
        d['matches']=len(vals)
        used.update(d[k] for k in keys)
        out.append(r)
    db.close()
    print(split,len(out),Counter(r['info']['op'] for r in out), 'distinct page titles',len({r['info']['title'] for r in out}))
    return out
if __name__=='__main__':
    for phase in ['dev','test']:
        a=qualify(phase)
        if phase=='dev':
            with open(root.parent/'h3'/'multi.jsonl','w') as f:
                for r in a:print(json.dumps(r,ensure_ascii=False),file=f)
