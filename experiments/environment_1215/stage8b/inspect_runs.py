from pathlib import Path
import csv,gzip,json,re,collections,sys
root=Path(__file__).resolve().parent
def load_raw():
    raw={}
    for p in root.glob('raw*.gz'):
        for line in gzip.open(p,'rt'):
            if 'ALFTRACE [' not in line:continue
            uid,text,toks,why=json.loads(line.split('ALFTRACE ',1)[1])
            assert uid not in raw
            raw[uid]=(text,len(toks),why)
    return raw
def review(t,raw):
    count=collections.Counter(dict.fromkeys('length no_tool malformed mixed unparsed parser_change bad_schema many_tools sql_failed repeated missed_update sql_total'.split(),0))

    seen=set()
    for j,c in enumerate(t['calls'],1):
        resp=c['response']
        text,n,why=raw[resp['id']]
        assert n==resp['usage']['completion_tokens']
        count['length']+=int(why=='length')
        calls=resp['choices'][0]['message'].get('tool_calls') or []
        count['no_tool']+=not calls
        count['many_tools']+=int(len(calls)>1)
        tagged=[]
        for fragment in re.findall(r'<tool_call>(.*?)</tool_call>',text,re.S):
            try:
                v=json.loads(fragment)
                tagged.append((v['name'],v['arguments']))
            except (ValueError,TypeError,KeyError):count['malformed']+=1
        parsed=[]
        for call in calls:
            fn=call['function']; name=fn['name']
            try:args=json.loads(fn['arguments'])
            except (ValueError,TypeError):args=None
            parsed.append((name,args))
            if name=='execute_sql' and isinstance(args,dict) and set(args)=={'query'} and isinstance(args['query'],str):
                query=args['query']

                count['repeated']+=query in seen
                seen.add(query)
            elif name!='commit_final_answer' or not isinstance(args,dict) or set(args)!={'answers'} or not isinstance(args['answers'],list) or not all(isinstance(a,str) for a in args['answers']):
                count['bad_schema']+=1
        if tagged and tagged!=parsed:
            if len(tagged)==text.count('<tool_call>')==text.count('</tool_call>'):
                count['parser_change' if parsed else 'unparsed']+=1
            else:
                count['mixed']+=1
    count['missed_update']=int([s for s in t['sql'] if s[0]<t['turns']]!=t['updates'])
    executed=[s for s in t['sql'] if not s[1].startswith('select md5(group_concat(rowhash')]
    count['sql_total']=len(executed)
    count['sql_failed']=sum(bool(re.match(r'^\d+ \([0-9A-Z]+\):',s[2])) for s in executed)
    return dict(model=t['model'],idx=t['idx'],arm=t['arm'],correct=t['correct'],status=t['status'],turns=t['turns'],prompt=t['prompt'],completion=t['completion'],h3=len(t['trace']['h3']),h4=len(t['trace']['h4']),h5=len(t['trace']['h5']),updates=len(t['updates']),**count)
def main():
    raw=load_raw()
    recs=[json.load(gzip.open(p)) for p in sorted((root/'runs').glob('*/*.json.gz'))]
    rows=[review(t,raw) for t in recs]
    assert len(rows)==len({(r['model'],r['idx'],r['arm']) for r in rows})
    for m in sorted(set(r['model'] for r in rows)):
        d=[r for r in rows if r['model']==m]
        print(m,len(d),'episodes', {k:sum(r[k] for r in d) for k in list(d[0])[5:]})
        for a in sorted(set(r['arm'] for r in d)):
            s=[r for r in d if r['arm']==a]
            print(a,len(s),*(sum(r[k] for r in s) for k in ['correct','turns','prompt','completion','no_tool','bad_schema','length']))
    with (root/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
