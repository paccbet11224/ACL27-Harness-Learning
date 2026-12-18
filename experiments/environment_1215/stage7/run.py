"""Step 7. Compare only complete identical serialized requests, within each model."""
import gzip
import hashlib
import json
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace as NS
import sys
import httpx
import replay
from corrected import make_task
from switches import ALL

root=Path(__file__).resolve().parent
model, phase = sys.argv[1:3]
replay.model=model
dest=root/'runs'/model
dest.mkdir(parents=True,exist_ok=True)
client=httpx.Client(base_url='http://127.0.0.1:18735/v1/',timeout=150,trust_env=False)
assert client.get('models').json()['data'][0]['id']==model
cache={}


def key_of(req):
    return hashlib.sha256(json.dumps(req,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def add(turn):
    key=key_of(turn['request'])
    if key in cache:
        assert cache[key]==turn['response']
    else:
        cache[key]=turn['response']


for path in sorted(dest.glob('*.json.gz')):
    for t in json.load(gzip.open(path))['turns']:
        add(t)


class API:
    def post(self,url,json):
        assert url=='chat/completions'
        key=key_of(json)
        cached=key in cache
        if cached:
            data=cache[key]
        else:
            response=client.post(url,json=json)
            response.raise_for_status()
            data=response.json()
            cache[key]=data
        turn=dict(request=deepcopy(json),response=data,cached=cached)
        turns.append(turn)
        return NS(status_code=200,json=lambda:deepcopy(data))


replay.api=API()
raw={}
for log in root.glob(model+'.*.server.log'):
    for line in log.open(errors='replace'):
        if 'ALFTRACE [' in line:
            uid,text,tokens,why=json.loads(line.split('ALFTRACE ',1)[1])
            raw[uid]=dict(text=text,tokens=tokens,reason=why)
server_log=Path(sys.argv[3]).open(errors='replace')


def run(i,arm,version,keys):
    global turns
    out=dest/f'{i}_{arm}.json.gz'
    if out.exists():
        return
    turns=[]
    task=make_task(replay.params,keys,version)
    session=replay.Session(task.tools)
    output=task.sync_start_sample(i,session)
    data=output.result
    assert data and data['init_prompt']==replay.load(model,i,'1111')['init']
    assert 1<=len(turns)<=50
    for line in server_log:
        if 'ALFTRACE [' in line:
            uid,text,tokens,why=json.loads(line.split('ALFTRACE ',1)[1])
            raw[uid]=dict(text=text,tokens=tokens,reason=why)
    for t in turns:
        t['raw']=raw[t['response']['id']]
        assert len(t['raw']['tokens'])==t['response']['usage']['completion_tokens']
    for e in data['log']:
        turns[e['round']-1]['env']=e
    events=data['component_trace']
    observed=[e for e in events if e['component']=='monitor']
    expect=[(e['round'],e['action']) for e in data['log'] if e['round']<len(turns)]
    if version=='corrected':
        assert [(e['executed_turn'],e['read_action']) for e in observed]==expect
        assert all(e['turn']==e['executed_turn']+1 for e in observed)
    assert all(e['source'] in keys for e in events if e['component']=='merge')
    assert not any(e['component']=='F' and e['phase']=='apply' for e in events if 'F' not in keys)
    summary=dict(model=model,idx=i,arm=arm,version=version,keys=keys,success=int(data['result']),
                 status=str(output.status),rounds=len(turns),actions=len(data['log']),
                 fresh=sum(not t['cached'] for t in turns),
                 rescued=sum(e['component']=='R' and e['rescued'] for e in events),
                 missed=sum(not e['linked'] for e in observed),
                 hints=len(data['harness_trace']['h4']))
    temp=out.with_suffix('.tmp')
    with gzip.open(temp,'wt') as f:
        json.dump(dict(**summary,turns=turns,events=events,hooks=data['harness_trace'],
                       last_history=session.history),f,ensure_ascii=False)
    temp.replace(out)
    print(json.dumps(summary),flush=True)


if phase=='pilot':
    for i in (71,0):
        for version in ('official','corrected'):
            run(i,version,version,ALL)
elif phase=='main':
    for i in (10,25,57,92,71,0):
        run(i,'ref','corrected','TRVBENA')
        for bit in 'ENART':
            run(i,'minus'+bit,'corrected','TRVBENA'.replace(bit,''))
else:
    raise ValueError(phase)
