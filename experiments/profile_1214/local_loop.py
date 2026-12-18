"""Offline ALFWorld feedback loop. Local Qwen proposes edits, cached episodes score them.
Never transmits data outside localhost. No evaluation labels in the proposer.
"""
from pathlib import Path
import sys,os,json,hashlib,re,math
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from replay import cap,orig,np,pd
from grid_warm import alf
import httpx
def table():
    data=pd.concat(pd.read_json(f,lines=True) for f in Path('alfout').glob('alf_*.jsonl'))
    assert len(data)==960
    return {(m,int(a[2:],2)):g.sort_values('idx').to_dict('records') for (m,a),g in data.groupby(['model','arm'])}
def evidence(rows):
    info=[]
    for r in rows:
        info.append(dict(task=r['kind'],won=int(r['success']),turns=int(r['steps']),calls=int(r['tool_calls']),
                         action_tail=r['actions'][-3:],interventions=r['hooks']))
    return info
def prompt(bits,info,tried):
    return ('You are tuning a household text-game agent on ALFWorld. Improve the fraction of games won. '
            'One edit flips one layer. H2 validates and repairs invalid actions. H3 augments the tool description. '
            'H4 tracks progress, breaks loops and gives step-by-step subgoal guidance. H5 adds a procedural hint at the start. '
            'A layer can also hurt. The four bits in order H2,H3,H4,H5 indicate enabled (1) or disabled (0). '
            f'The current configuration is {bits}. '
            'Evidence for the incumbent from development games only: '+json.dumps(info,separators=(',',':'))+
            ' Earlier proposals and development outcomes: '+json.dumps(tried)+
            ' Select a single layer to toggle. Do not propose an already evaluated configuration. '
            'Return just the layer number (2, 3, 4 or 5), no other text.')
masked='--mask' in sys.argv
prefix='masked_' if masked else ''
def get_reply(txt):
    h=hashlib.sha256(txt.encode()).hexdigest()
    p=cache/(h+'.json')
    if p.exists():return json.loads(p.read_text())
    if client is None:raise ValueError('Missing local response cache '+h)
    options={'max_tokens':10}
    if masked:
        # Qwen tokenizer maps the four digits to ids 17..20.
        a=int(re.search('configuration is ([01]{4})',txt)[1],2)
        previous=json.JSONDecoder().raw_decode(txt.split("development outcomes: ")[1])[0]
        seen={int(row[k],2) for row in previous for k in ('before','proposal')}
        ids=[15+j for j in range(2,6) if a^(1<<(5-j)) not in seen]
        assert ids
        options=dict(max_tokens=1,allowed_token_ids=ids)
    answer=client.post('/v1/chat/completions',json=dict(model='Qwen3-14B-AWQ',temperature=0,seed=1214,
              chat_template_kwargs={'enable_thinking':False},**options,messages=[dict(role='user',content=txt)]))
    answer.raise_for_status()
    d=answer.json()
    msg=d['choices'][0]['message']['content'].replace('<think>','').replace('</think>','').strip()
    if masked:assert int(msg)+15 in ids, (ids,msg)
    res=dict(reply=msg,usage=d['usage'],prompt=txt)
    p.write_text(json.dumps(res))
    return res
def init():
    name,ms,x,toks,splits=alf()
    hist=table()
    states=[];ties=[]
    for i,m in enumerate(ms):
        tr=orig.get_train_indices(ms,i,'LOFO_strict')
        y=x[i]
        for sid,(dev,test) in enumerate(splits):
            assert not set(dev)&set(test)
            # Historical models only get development instances, no test-item scores.
            prior=cap.estimate_priors(x[tr][:,:,dev],toks[tr][:,:,dev],'structured_m1')
            mu=prior['mu']
            tied=np.flatnonzero(np.isclose(mu,mu.max()))
            pop=tied[0]
            tkn=toks[tr][:,:,dev].mean((0,2))
            cheap=tied[tkn[tied].argmin()]
            testscore=y[:,test].mean(1)
            full=15
            p=cap.run_structured_cap(prior,y[:,dev],toks[i][:,dev],np.arange(3),8,'cost_kg','two_stage')
            assert len(p['probe_arms'])==8
            top3=np.argsort(-mu,kind='stable')[:3]
            small=top3[np.argmax(y[top3,dev[0]])]
            z=tied[np.argmax(y[tied,dev[0]])]
            ties.append(dict(model=m,split=sid,n_ties=len(tied),pop=testscore[pop],pop_uniform=testscore[tied].mean(),
                        pop_last=testscore[tied[-1]],pop_cheap=testscore[cheap],full=testscore[full],base=testscore[0],
                        cap=testscore[p['arm']],tied_screen=testscore[z],top3=testscore[small],oracle=testscore.max(),
                        pop_id=int(pop),cap_id=p['arm'],changed=int(p['arm']!=pop)))
            if sid>=20:continue
            # Ten complementary split pairs. No probe task is used in the selection batch.
            batch=dev[3:]
            source=tr[(sid//2)%len(tr)]
            direct=int(np.argmax(x[source][:,dev].mean(1)))
            for method,arm,b in [('scratch',0,0),('direct',direct,0),('pop',pop,0),('cap',p['arm'],8),('full',15,0)]:
                states.append(dict(model=m,split=sid,method=method,arm=int(arm),seen=[int(arm)],past=[],batch=batch,test=test,
                                   episodes=b+len(batch),probe=b,local_tokens=0,cost0=p['probe_tokens'] if b else 0))
    pd.DataFrame(ties).to_csv('ties.csv',index=False)
    return states,hist
def run():
    states,hist=init()
    if 'ties' in sys.argv:return
    records=[]
    for rnd in range(4):
        questions={}
        for st in states:
            m=st['model'];a=st['arm']
            rows=hist[m,a]
            items=[rows[j] for j in st['batch']]
            if rnd==0:st['solver_tokens']=st['cost0']+sum(item['prompt_tokens'] for item in items)
            records.append({k:st[k] for k in ['model','split','method','arm','episodes','probe','solver_tokens','local_tokens']}|
                           dict(stage=rnd,dev=sum(r['success'] for r in items),acc=np.mean([rows[j]['success'] for j in st['test']]),
                                history=json.dumps(st['past'])))
            if rnd==3:continue
            txt=prompt(f'{a:04b}',evidence(items),st['past'])
            questions.setdefault(txt,[]).append(st)
        with ThreadPoolExecutor(6) as pool:
            for txt,answer in zip(questions,pool.map(get_reply,questions)):
                for st in questions[txt]:
                    a=st['arm'];m=st['model']
                    st['local_tokens']+=answer['usage']['total_tokens']
                    match=re.fullmatch(r'[Hh]?([2-5])[.。]?',answer['reply'].strip())
                    if not match:st['past'].append(dict(invalid=True));continue
                    proposed=a^(1<<(5-int(match[1])))
                    if proposed in st['seen']:
                        st['past'].append(dict(repeated=f'{proposed:04b}'))
                        continue
                    st['seen'].append(proposed)
                    inc=sum(hist[m,a][i]['success'] for i in st['batch'])
                    cand=sum(hist[m,proposed][i]['success'] for i in st['batch'])
                    st['episodes']+=len(st['batch'])
                    st['solver_tokens']+=sum(hist[m,proposed][i]['prompt_tokens'] for i in st['batch'])
                    if cand>inc:st['arm']=proposed
                    st['past'].append(dict(before=f'{a:04b}',proposal=f'{proposed:04b}',wins_before=int(inc),wins_after=int(cand),accepted=bool(cand>inc)))
        print('stage',rnd,len(questions),'distinct prompts',flush=True)
    d=pd.DataFrame(records)
    d.to_csv(prefix+'local_rounds.csv',index=False)
    assert len(d)==1200
    for _,g in d.groupby(['method','split','model']):
        assert (np.diff(g.dev)>=0).all()
    result=d.groupby(['method','stage'])[['acc','dev','episodes','solver_tokens','local_tokens']].mean()
    result.to_csv(prefix+'local_summary.csv')
    print(result.round(4).to_string())
if __name__=='__main__':
    cache=Path(prefix+'proposal_cache')
    cache.mkdir(exist_ok=True)
    client=httpx.Client(base_url='http://127.0.0.1:18615',timeout=120,trust_env=False) if '--local' in sys.argv else None
    if client is not None:
        assert client.get('/v1/models').json()['data'][0]['id']=='Qwen3-14B-AWQ'
    run()
