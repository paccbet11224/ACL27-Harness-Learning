"""WikiSQL inventory, no model answers. SQLite reference compared with bound parameters, avoiding key collisions."""
from pathlib import Path
from babel.numbers import parse_decimal,NumberFormatError
from collections import defaultdict,Counter
import hashlib,json,sqlite3,csv,re
root=Path(__file__).resolve().parent
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def norm(x): return re.sub(r'\W+','',str(x).casefold())
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def tableid(h,r):return digest([list(map(norm,h)),sorted([list(map(norm,t)) for t in r])])
old=rows(root/'../../stage8b/standard.jsonl')+rows(root/'../../stage8b/dev.jsonl')
tables=[v['table']['table_info'] for v in old]
qset={norm(v['description']) for v in old}
hset={tableid([c['name'] for c in v['columns']],v['rows']) for v in tables}
titles={norm(v['table']['table_name']) for v in old}
out=[]
for split in ['dev','test']:
    path=root/'data'/split
    db=sqlite3.connect(path.with_suffix('.db').as_uri()+'?mode=ro&immutable=1',uri=True)
    data={r['id']:r for r in rows(path.with_suffix('.tables.jsonl'))}
    for i,r in enumerate(rows(path.with_suffix('.jsonl'))):
        tb=data[r['table_id']]
        q=r['sql']
        t='table_'+tb['id'].replace('-','_')
        assert re.fullmatch('table_[0-9_]+',t)
        op=['','MAX','MIN','COUNT','SUM','AVG'][q['agg']]
        col='col'+str(q['sel'])
        agg=op+'('+col+')' if op else col
        checks=[];vs=[];cs=[];reason=[]
        for j,k,x in q['conds']:
            if k==3:reason.append('operator');break
            if isinstance(x,str):
                x=x.lower()
                if tb['types'][j]=='real':
                    try:x=float(parse_decimal(x,locale='en_US'))
                    except NumberFormatError:
                        ns=re.findall(r'[-+]?\d*\.\d+|\d+',x)
                        if not ns:reason.append('numeric');break
                        x=float(ns[0])
            checks.append('col'+str(j)+['=','>','<'][k]+'?')
            vs.append(x);cs.append(j)
        if len(cs)!=len(set(cs)):reason.append('repeated_key')
        if op in ('MAX','MIN','AVG','SUM') and tb['types'][q['sel']]!='real':reason.append('text_agg')
        answer=None
        if not reason:
            suffix=' FROM '+t+(' WHERE '+' AND '.join(checks) if checks else '')
            answer=[v[0] for v in db.execute('SELECT '+agg+suffix,vs)]
            if not answer or None in answer:reason.append('empty')
            if op in ('MAX','MIN','AVG','SUM'):
                raw=[v[0] for v in db.execute('SELECT '+col+suffix,vs)]
                if any(not isinstance(v,(int,float)) for v in raw): reason.append('mixed')
                elif raw:
                    check={'MAX':max,'MIN':min,'SUM':sum,'AVG':lambda x:sum(x)/len(x)}[op](raw)
                    if abs(answer[0]-check)>1e-6*max(1,abs(check)):reason.append('mismatch')
        tid=tableid(tb['header'],tb['rows'])
        title=norm(tb.get('page_title','')) or tid
        hd=norm(tb['header'])
        out.append(dict(split=split,idx=i,op=op or 'select',table=tb['id'],title=digest(title),content=tid,header=digest(hd),question=digest(norm(r['question'])),result=digest(answer),issues='|'.join(reason),old=(norm(r['question']) in qset or tid in hset or title in titles)))
    db.close()
# exclude all tasks on overlapping pages, tables and question duplicates across dev and test
for key in ['title','content','question']:
    blocked={r[key] for r in out if r['old']}
    dev={r[key] for r in out if r['split']=='dev'}
    for r in out:
        if r[key] in blocked or (r['split']=='test' and r[key] in dev):r['issues']+='|overlap_'+key
for s in ['dev','test']:
    part=[r for r in out if r['split']==s]
    print(s,len(part),'old',sum(r['old'] for r in part),'exclusion flags',Counter(v for r in part for v in r['issues'].split('|') if v))
    clean=[r for r in part if not r['issues'] and not r['old']]
    print('eligible',len(clean),Counter(r['op'] for r in clean))
    aggs=[v for v in clean if v['op'] in ('AVG','SUM','MIN','MAX')]
    print('numeric agg only',len(aggs),'tables',len({r['content'] for r in aggs}),'titles',len({r['title'] for r in aggs}), 'unique schemas',len({r['header'] for r in aggs}))
with (root/'inventory.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
