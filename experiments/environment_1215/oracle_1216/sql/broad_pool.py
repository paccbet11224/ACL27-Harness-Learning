"""Prepare disjoint checks only if the development gate calls for independent confirmation."""
from panel import *
ops=['AVG','SUM','MAX','MIN','COUNT','select']
def holdout():
    pool=make('test')
    keys=['title','content','question']
    used={r['info'][k] for r in rows(root.parent/'h3/candidates.jsonl') for k in keys}
    out=[]
    for op in ops:
        c=0
        for row in pool:
            m=row['info']
            if m['op']!=op or any(m[k] in used for k in keys):continue
            out.append(row)
            used.update(m[k] for k in keys)
            c+=1
            if c==120:break
        assert c==120
    with open(root.parent/'h3/confirmation_pool.jsonl','w') as f:
        for r in out:print(json.dumps(r,ensure_ascii=False),file=f)
    print('test candidates',len(out))
if __name__=='__main__':holdout()
