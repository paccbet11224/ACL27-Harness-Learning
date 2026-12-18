"""Audit interventions, complete-request cache and paired outcomes. No external services."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from itertools import zip_longest
import sys

HERE = Path(__file__).resolve().parent
MODELS = ('Qwen2.5-3B-Instruct','Qwen3-8B')
IDS = (10,25,57,92,71,0)
BITS = 'ENART'
ref_keys='TRVBENA'
pilot = {(MODELS[0],i,a) for i in (71,0) for a in ('official','corrected')}
main = {(m,i,a) for m in MODELS for i in IDS for a in ['ref',*['minus'+b for b in BITS]]}
cases={}
answers={}
unique=Counter()
rows=[]


def write(name, rows):
    with (HERE / (name+'.csv')).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def actions(r):
    return [t['env']['action'] for t in r['turns'] if 'env' in t]


def difference(a,b):
    return next((i for i,(x,y) in enumerate(zip_longest(a,b),1) if x!=y),None)


def exposure(r,b):
    if b=='R':
        return [e['turn'] for e in r['events'] if e['component']=='R' and e['rescued']]
    if b=='T':
        return [1] if r['hooks']['h3'] else []
    return [e['turn'] for e in r['events'] if e['component']=='merge' and e['source']==b and e['visible']]


def check(path):
    r=json.load(gzip.open(path))
    m,i,a=r['model'],r['idx'],r['arm']
    k=m,i,a
    assert k in pilot|main and k not in cases
    assert path.name==f'{i}_{a}.json.gz' and path.parent.name==m
    assert r['version']==('official' if a=='official' else 'corrected')
    keys='TRVBENALUF' if k in pilot else ref_keys if a=='ref' else ref_keys.replace(a[-1],'')
    assert keys==r['keys']
    frozen=json.load(gzip.open(HERE.parent/'reference'/'runs'/m/f'{i}_1111.json.gz'))
    assert r['turns'][0]['request']['messages']==frozen['turns'][0]['request']['messages']
    assert r['status'] in ('SampleStatus.COMPLETED','SampleStatus.TASK_LIMIT_REACHED','SampleStatus.AGENT_INVALID_ACTION')
    assert len(r['turns'])==r['rounds']<=50
    assert len(actions(r))==r['actions']
    assert r['success'] in (0,1)
    assert not r['success'] or (r['turns'][-1]['env']['done'] and r['status']=='SampleStatus.COMPLETED')
    native=0
    recovered=0
    missing=0
    for n,t in enumerate(r['turns'],1):
        req=t['request']
        assert req['model']==m and req['seed']==1214 and req['temperature']==0 and req['max_tokens']==192
        if m==MODELS[1]:
            assert req['chat_template_kwargs']=={'enable_thinking':False}
        key=hashlib.sha256(json.dumps(req,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        pair=t['response'],t['raw']
        assert answers.setdefault(key,pair)==pair
        unique[key]+=int(not t['cached'])
        assert len(t['raw']['tokens'])==t['response']['usage']['completion_tokens']
        msg=t['response']['choices'][0]['message']
        calls=msg.get('tool_calls') or []
        native+=bool(calls)
        if 'env' in t:
            assert t['env']['round']==n
            if not calls:
                assert 'R' in keys
                recovered+=1
            if n<r['rounds']:
                monitor=[e for e in r['events'] if e['component']=='monitor' and e['turn']==n+1]
                assert len(monitor)==1
                e=monitor[0]
                missing+=not e['linked']
                if a!='official':
                    assert e['linked'] and e['executed_turn']==n and e['read_action']==t['env']['action']
        delivered=[e['visible'] for e in r['events'] if e['turn']==n and e['component']=='merge' and e['visible']]
        if delivered:
            assert req['messages'][-1]==dict(role='user',content='\n'.join(delivered))
    assert r['rescued']==recovered and r['missed']==missing
    assert sum(not t['cached'] for t in r['turns'])==r['fresh']
    cases[k]=r
    fields=['model','idx','arm','keys','success','rounds','actions','native','rescued','missed','hints','fresh','status']
    rows.append({f:(native if f=='native' else r[f]) for f in fields} | {b:len(exposure(r,b)) for b in BITS})


def compare(m,i,b):
    on,off=cases[m,i,'ref'],cases[m,i,'minus'+b]
    shown=exposure(on,b)
    assert not exposure(off,b)
    p=difference([t['request'] for t in on['turns']],[t['request'] for t in off['turns']])
    a=difference(actions(on),actions(off))
    if not shown:
        assert p is None and a is None and on['success']==off['success']
    else:
        n=shown[0]
        if b=='R':
            assert p is None or p>n
            assert 'env' in on['turns'][n-1] and 'env' not in off['turns'][n-1]
        elif b=='T':
            assert p==1
            assert on['turns'][0]['request']['tools']!=off['turns'][0]['request']['tools']
        else:
            assert p==n,(m,i,b,n,p)
            x,y=on['turns'][p-1]['request'],off['turns'][p-1]['request']
            assert x['messages'][:-1]==y['messages'] and x['tools']==y['tools']
    return dict(model=m,idx=i,component=b,opportunities=len(shown),first_trigger=shown[0] if shown else None,
                first_input_delta=p,first_action_delta=a,on=on['success'],off=off['success'],
                gain=on['success']-off['success'],on_turns=on['rounds'],off_turns=off['rounds'])


if __name__=='__main__':
    for f in sorted((HERE/'runs').glob('*/*.json.gz')):
        check(f)
    assert all(n==1 for n in unique.values())
    print('cases',len(cases),'turns',sum(r['rounds'] for r in rows),'unique requests',len(unique))
    if not set(sys.argv[1:]).intersection(['--partial']):
        assert cases.keys()==main|pilot
    if pilot<=cases.keys():
        for i in (71,0):
            for a in ('official','corrected'):
                r=cases[MODELS[0],i,a]
                print(i,a,'success',r['success'],'turns',r['rounds'],'missed',r['missed'],'rescues',r['rescued'],actions(r)[:6])
    pairs=[compare(m,i,b) for m in MODELS for b in BITS for i in IDS
           if (m,i,'ref') in cases and (m,i,'minus'+b) in cases]
    write('episodes',rows)
    if pairs:
        write('pairs',pairs)
        summary=[]
        for m in MODELS:
            for b in BITS:
                p=[v for v in pairs if v['model']==m and v['component']==b]
                if p:
                    rec=dict(model=m,component=b,paired=len(p),
                             exposed=sum(bool(v['opportunities']) for v in p),
                             altered=sum(bool(v['first_action_delta']) for v in p),
                             on=sum(v['on'] for v in p),off=sum(v['off'] for v in p),
                             helped=[v['idx'] for v in p if v['gain']==1],
                             harmed=[v['idx'] for v in p if v['gain']==-1],
                             on_turns=sum(v['on_turns'] for v in p),off_turns=sum(v['off_turns'] for v in p))
                    print(*rec.values())
                    summary.append(rec)
        write('summary',summary)
