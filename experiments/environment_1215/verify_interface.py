"""Audit raw vLLM generation, parsed calls, Life-Harness H2 and executed actions."""
import json,gzip,re,csv
from pathlib import Path

root=Path(__file__).resolve().parent
def calls(msg):
    return [(x['function']['name'],json.loads(x['function']['arguments'])) for x in msg.get('tool_calls') or []]
def unwrap(text):
    # Check well-formed full tags independently. Hermes can also accept a missing closing tag.
    payloads=re.findall(r'<tool_call>(.*?)</tool_call>',text,re.S)
    return [json.loads(x) for x in payloads]
def check(path):
    d=json.load(gzip.open(path))
    i,a,m=d['idx'],d['arm'],d['model']
    rows=[r for r in map(json.loads,(root.parent/'profile_1214'/'alfout'/f'alf_{m}.jsonl').open()) if r['idx']==i and r['arm']=='C_'+a]
    old,=rows
    stats=dict.fromkeys('tags native native_turns schema_ok malformed unclosed rescue altered blocked env empty length multi unpaired'.split(),0)
    actions=[]
    for n,t in enumerate(d['turns'],1):
        y=t['response']
        assert y['model']==m and y['usage']['completion_tokens']==len(t['raw']['tokens'])
        text=t['raw']['text']
        parsed=y['choices'][0]['message']
        native=calls(parsed)
        try:
            complete=unwrap(text)
        except json.JSONDecodeError:
            assert not native and text.count('<tool_call>')==1
            stats['malformed']+=1
            complete=[]
        if text.count('<tool_call>')>text.count('</tool_call>'):
            assert text.count('<tool_call>')==1
            complete=[json.loads(text.split('<tool_call>')[1])]
            stats['unclosed']+=1
        stats['schema_ok']+=int(len(native)==1 and native[0][0]=='take_action' and
             isinstance(native[0][1],dict) and set(native[0][1])=={'action'} and isinstance(native[0][1]['action'],str)
             and bool(native[0][1]['action'].strip()))
        assert [(c['name'],c['arguments']) for c in complete]==native,(m,i,a,n,text,native)
        if not native:assert text==(parsed.get('content') or '')
        stats['tags']+=len(complete)
        stats['native']+=len(native)
        stats['native_turns']+=bool(native)
        stats['multi']+=len(native)>1
        stats['length']+=t['raw']['reason']=='length'
        rescued=calls(t['after_rescue'])
        if native:assert rescued==native
        if rescued and not native:stats['rescue']+=1
        sent=[v for msg in t['after_h2'] for v in calls(msg)]
        if sent:
            assert len(sent)==1 and sent[0][0]=='take_action'
            act=sent[0][1]['action']
            assert t['env']['round']==n and act==t['env']['output']==t['env']['action']
            stats['env']+=1
            stats['empty']+=not act.strip()
            stats['altered']+=sent!=rescued
            actions.append(act)
        else:
            assert 'env' not in t
            stats['blocked']+=bool(rescued)
        if 'env' in t and n<len(d['turns']):
            h=d['turns'][n]['request']['messages']
            last=max(j for j,msg in enumerate(h) if msg['role']=='tool')
            assert h[last]['content'].startswith(t['env']['observation'])
            stats['unpaired']+=h[last]['tool_call_id'] not in [c['id'] for msg in h[:last] for c in msg.get('tool_calls') or []]
    assert d['same_actions']==(actions==old['actions'])
    return dict(model=m,idx=i,arm=a,turns=len(d['turns']),**stats,success=d['success'],old=old['success'],same_actions=int(d['same_actions']))
if __name__=='__main__':
    results=[]
    for model in ['Qwen2.5-3B-Instruct','Qwen3-8B']:
        for idx in [71,84,0,85,4]:
            pair=[]
            for arm in ['1111','1011']:
                p=root/model/f'{idx}_{arm}.json.gz'
                assert p.exists(), p
                row=check(p)
                results.append(row)
                req=json.load(gzip.open(p))['turns'][0]['request']
                desc=req['tools'][0]['function'].pop('description')
                assert ('Always call' in desc)==(arm=='1111')
                pair.append(req)
            if len(pair)==2:assert pair[0]==pair[1]
    for i in [0,71]:
        p=root/'repeat'/'Qwen2.5-3B-Instruct'/f'{i}_1111.json.gz'
        x,y=[json.load(gzip.open(q))['turns'] for q in (root/p.parent.name/p.name,p)]
        assert x[0]['request']==y[0]['request']
        print('repeat',check(p),'first generation same',x[0]['raw']==y[0]['raw'])
    for m,a in sorted(set((r['model'],r['arm']) for r in results)):
        group=[r for r in results if r['model']==m and r['arm']==a]
        print(m,a,len(group),{k:sum(r[k] for r in group) for k in list(group[0])[3:]})
    if (root/'replay.jsonl').exists():
        replay=[json.loads(l) for l in (root/'replay.jsonl').read_text().splitlines()]
        assert len(replay)==len(set(r['path'] for r in replay))==22
        for r in replay:
            ts=json.load(gzip.open(root/r['path']))['turns']
            assert r['turns']==len(ts)
            assert sum(r['reasons'].values())==sum(bool(calls(t['after_rescue'])) for t in ts)
        print('replayed',len(replay),'episodes',sum(r['turns'] for r in replay),'turns')
    with (root/'interface.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
