"""Strict baseline on unaffected runs. Force old model responses on the two affected runs."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json
import replay
import policy
from corrected import make_task, ExecutionHarness
from switches import Audit
from switches import ALL


def affected(task,row):
    requests = []

    def post(url,json):
        n = len(requests)
        requests.append(deepcopy(json))
        resp = deepcopy(row['turns'][n]['response'])
        return NS(status_code=200,json=lambda:resp)

    replay.api = NS(post=post)
    session = replay.Session(task.tools)
    output = task.sync_start_sample(row['idx'],session)
    data = output.result
    assert data and len(requests)==len(row['turns'])
    events = data['component_trace']
    observed = [e for e in events if e['component']=='monitor']
    rescues = [e['turn'] for e in events if e['component']=='R' and e['rescued']]
    assert [e['round'] for e in data['log']] == rescues
    assert data['log'] == [t['env'] for t in row['turns'] if 'env' in t]
    assert len(observed) == len(rescues)-1
    assert [e['executed_turn'] for e in observed] == rescues[:-1]
    def public(messages):
        return [{k:v for k,v in m.items() if k!='tool_call_id'} for m in messages if not (m['role']=='user' and
                m['content'].startswith(('Harness:', 'Hint:', '[')))]
    # The deterministic rescue id hashes history length (including H4 hints).
    for history in (session.history, row['last_history']):
        for j,m in enumerate(history):
            if m['role']=='tool':
                assert history[j-1]['role']=='assistant'
                prior=history[:j-1]
                if prior[-1]['role']=='user' and prior[-1]['content'].startswith(('Harness:', 'Hint:', '[')):
                    prior=prior[:-1]  # session passes public history from before this round's H4
                rescued=policy.transform_response(history[j-1],prior)
                assert rescued['tool_calls'][0]['id']==m['tool_call_id']
    changed = []
    for i,(req,old) in enumerate(zip(requests,row['turns'],strict=True),1):
        if req != old['request']:
            changed.append(i)
            assert i > rescues[0]
        replay.compare(str(i), dict(req,messages=public(req['messages'])),dict(old['request'],messages=public(old['request']['messages'])))
    assert public(session.history)==public(row['last_history'])
    print(json.dumps(dict(id=row['idx'],model=row['model'],rescues=rescues,
                          observed=observed,changed_requests=changed,turns=len(requests))),flush=True)
    return len(observed)


def full_fixed_history(row):
    # Independently fix the executed action and observation at their archived values.
    # Report divergences, never substitute them into a frozen transition.
    h=ExecutionHarness(Audit(ALL))
    changes=[]
    for e in row['events']:
        method=e['method']
        if method=='pre_validate_action':
            continue
        args,kw=e['inputs']
        result=getattr(h,method)(*args,**kw)
        if method=='h2':
            n=h._turn
            archived=row['turns'][n-1].get('env')
            if archived:
                chosen=json.loads(result['tool_calls'][0]['function']['arguments'])['action']
                if chosen!=archived['action']:
                    changes.append([n,archived['action'],chosen])
                h.record(archived['action'])
    read=[e for e in h._audit.records if e['component']=='monitor']
    assert [e['read_action'] for e in read]==[t['env']['action'] for t in row['turns'][:-1] if 'env' in t]
    print(json.dumps(dict(full_fixed_id=row['idx'], restored=len(read), divergences=changes,
                          force=[e for e in h._audit.records if e['component']=='F'])),flush=True)
    return len(read)


if __name__ == '__main__':
    tasks = {'1111':make_task(replay.params,ALL), '0000':make_task(replay.params,'')}
    replay.model = replay.MODELS[0]
    assert sum(full_fixed_history(replay.load(replay.model,i,'1111')) for i in (71,0))==17
    soft=make_task(replay.params, ALL.replace('F',''))
    restored = sum(affected(soft,replay.load(replay.model,i,'1111')) for i in (71,0))
    assert restored == 17
    replay.instrument(policy)
    runs=[]
    for m in replay.MODELS:
        replay.model=m
        for i in replay.IDS:
            for arm,task in tasks.items():
                if m==replay.MODELS[0] and arm=='1111' and i in (0,71):
                    continue
                result=replay.verify(task,replay.load(m,i,arm))
                runs.append(result)
                print(json.dumps(result),flush=True)
    assert len(runs)==22 and sum(r['turns'] for r in runs)==582
    print(json.dumps(dict(restored=restored,unaffected=len(runs),strict_turns=582)))
