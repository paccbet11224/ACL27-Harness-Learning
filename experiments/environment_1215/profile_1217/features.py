"""Single-episode features. Development split only. All output is numeric or identifiers."""
from pathlib import Path
import gzip, hashlib, json, re
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
src=out.parent/'oracle_1216'/'h3'
names=['Qwen2.5-3B-Instruct','Qwen3-4B','Qwen3-8B','Hermes-3-Llama-3.1-8B']
short=['Q25-3','Q3-4','Q3-8','Hermes']
arms=['000','100','001','101','011','111','R1110','R1111']
types=['AVG','SUM','MAX','MIN','COUNT','select']
def check(f):
    p=src/f
    expected=next(l.split()[0] for l in (src.parent/'findings.sha256').read_text().splitlines() if l.endswith('  h3/'+f))
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
def signature(tc):
    try:
        body=tc['function']
        v=json.loads(body['arguments'])
        n=body['name']
        if not isinstance(v,dict):return None
        if n=='execute_sql' and set(v)=={'query'} and isinstance(v['query'],str):
            return (n,v['query'].strip())
        if n=='commit_final_answer' and set(v)=={'answers'} and isinstance(v['answers'],list) and all(isinstance(a,str) for a in v['answers']):
            return (n,tuple(v['answers']))
    except (TypeError,KeyError,ValueError):pass
    return None
def read(r):
    t=json.load(gzip.open(src/'runs'/'msq4cuda'/'dev'/r.model/f'{r.idx}_{r.mask}.json.gz'))
    assert (t['model'],t['idx'],t['mask'],t['correct'],len(t['calls']),t['completion'])==(r.model,r.idx,r.mask,r.y,r.turns,r.completion)
    seen=set();valid=reps=native=0
    for c in t['calls']:
        acts=c['response']['choices'][0]['message'].get('tool_calls') or []
        native+=bool(acts)
        keys=[signature(a) for a in acts]
        if keys and None not in keys:
            valid+=1
            reps+=any(k in seen for k in keys)
            seen.update(keys)
    assert native==r.native and valid<=native<=r.turns
    # In these records all database responses are result lists or MySQL errors.
    was_error=False;recovered=False
    for _,_,response in t['sql']:
        if response.startswith('['):
            if was_error:recovered=True
        else:
            assert re.match(r'^\d+ \([A-Z0-9]+\):',response),response[:25]
            was_error=True
    return dict(model=r.model,mask=r.mask,idx=r.idx,y=r.y,turns=r.turns,tokens=r.completion,
               valid=valid/r.turns,repeat=reps/r.turns,recovery=int(recovered) if was_error else np.nan,
               has_error=int(was_error),overflow=r.overflow,limit=r.limit)
if __name__=='__main__':
    check('dev.csv')
    d=pd.read_csv(src/'dev.csv',dtype={'mask':str})
    assert d.shape[0]==1536 and not d.duplicated(['model','mask','idx']).any()
    info=[json.loads(line)['info'] for line in (src/'dev.jsonl').read_text().splitlines()]
    assert [z['op'] for z in info]==np.repeat(types,8).tolist()
    u=pd.DataFrame([read(r) for r in d.itertuples()])
    u.to_csv(out/'features.csv',index=False)
    s=u.groupby(['mask','model']).agg(n=('y','size'),accuracy=('y','mean'),turns=('turns','mean'),tokens=('tokens','mean'),valid=('valid','mean'),repeat=('repeat','mean'),errors=('has_error','sum'),recovery=('recovery','mean'),limit=('limit','sum'),overflow=('overflow','sum'))
    assert len(s)==32 and (s.n==48).all()
    s.to_csv(out/'profiles.csv')
    print('development',len(u),'calls',u.turns.sum(),'overflow',u.overflow.sum(),'limits',u.limit.sum())
    print(s.loc['111'].round(4).to_string())
    print('error opportunity counts',s.errors.min(),s.errors.max(),'missing',s.recovery.isna().sum())
