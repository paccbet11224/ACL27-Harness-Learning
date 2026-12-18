"""Build a development pool for MySQL, using the released WikiSQL SQLite contents.
No model results are used. Each query stays paired with its SQLite result digest."""
import csv,hashlib,json,sqlite3,re,collections,sys
from pathlib import Path
from babel.numbers import parse_decimal,NumberFormatError
root=Path(__file__).resolve().parent
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def make(split):
    assert split in ('dev','test')
    path=root/'data'/split
    db=sqlite3.connect(path.with_suffix('.db').as_uri()+'?mode=ro&immutable=1',uri=True)
    queries=rows(path.with_suffix('.jsonl'))
    tables={t['id']:t for t in rows(path.with_suffix('.tables.jsonl'))}
    out=[]; skip=collections.Counter()
    for row in csv.DictReader((root/'inventory.csv').open()):
        if row['split']!=split or row['issues'] or row['old']=='True':continue
        i=int(row['idx']);r=queries[i];tab=tables[row['table']]
        tn=tab.get('page_title','').strip()
        h=[a.strip() for a in tab['header']]
        if any(not 1<=len(a)<=64 or re.search(r'[`\\\x00-\x1f]',a) for a in h+[tn]) or len({s.casefold() for s in h})!=len(h):
            skip['schema']+=1;continue
        table='table_'+tab['id'].replace('-','_')
        raw=db.execute('SELECT * FROM '+table).fetchall()
        if not raw or len(raw)>200 or len(h)>20 or any(v is None for rr in raw for v in rr):
            skip['size_null']+=1;continue
        q=r['sql'];op=row['op'];k=q['sel']
        query='SELECT '+(f'{op}(col{k})' if op!='select' else f'col{k}')+' FROM '+table
        def col(j):
            ck='`'+h[j]+'`'
            if tab['types'][j]=='real':return 'CAST('+ck+' AS DECIMAL(40,10))'
            return ck
        value=col(k)
        mysql='SELECT '+(f'{op}({value})' if op!='select' else value)+' FROM `'+tn+'`'
        vs=[]
        for j,o,x in q['conds']:
            if isinstance(x,str):
                x=x.lower()
                if tab['types'][j]=='real':
                    try:x=float(parse_decimal(x,locale='en_US'))
                    except NumberFormatError:x=float(re.findall(r'[-+]?\d*\.\d+|\d+',x)[0])
            cond=(' AND ' if vs else ' WHERE ')
            symbol=['=','>','<'][o]
            query+=cond+'col'+str(j)+symbol+'?'
            literal='CONVERT(0x'+x.encode().hex()+' USING utf8mb4)' if isinstance(x,str) else str(x)
            mysql+=cond+col(j)+symbol+literal
            vs.append(x)
        y=[x[0] for x in db.execute(query,vs)]
        assert sha(json.dumps(y,sort_keys=True,ensure_ascii=False))==row['result']
        if len(y)>10 or any(len(str(z))>128 for z in y):
            skip['long_answer']+=1;continue
        entry=dict(description=r['question'],add_description=f"The name of this table is {tn}, and the headers of this table are {','.join(h)}.",type=['other'],
                   table=dict(table_name=tn,table_info=dict(columns=[dict(name=c,type='TEXT') for c in h],rows=raw)),
                   label=[str(v) for v in y])
        out.append(dict(entry=entry,oracle=mysql,info={k:row[k] for k in ('idx','op','title','question','header','content','table')}))
    db.close()
    out.sort(key=lambda r:sha('o1216|'+split+'|'+r['info']['idx']))
    print(split,'skipped',skip,'available',collections.Counter(v['info']['op'] for v in out))
    return out
def sample(pool,n):
    groups=set();seen=set();out=[]
    for op in ['AVG','SUM','MAX','MIN','COUNT','select']:
        count=0
        for r in pool:
            d=r['info']
            if d['op']!=op or d['title'] in groups or d['question'] in seen:continue
            groups.add(d['title']);seen.add(d['question']);out.append(r);count+=1
            if count==n:break
        assert count==n
    return out
if __name__=='__main__':
    pool=make('dev')
    x=sample(pool,16)
    with open(root.parent/'h3'/'candidates.jsonl','w') as f:
        for v in x:print(json.dumps(v,ensure_ascii=False),file=f)
    print(len(x),'candidates with distinct titles',len({v['info']['content'] for v in x}))
