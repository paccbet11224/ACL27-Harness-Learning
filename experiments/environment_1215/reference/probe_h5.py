"""Instrument the pinned Profile driver. Run from its original working directory."""
import sys,hashlib,gzip,json,subprocess,os
from pathlib import Path
from copy import deepcopy
from functools import wraps
root=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
src=Path('alf.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='dae795f62f237ff5a20ec1fc2d529ca1d23b4c3aa9fd9459460224fd297751b8'
mode,model=sys.argv[1:3]
assert mode in ['collect','replay','pilot']
sys.argv=['alf.py',model,'18735']
prefix=src.split(b'tasks={}')[0]
if mode!='collect':prefix=prefix.split(b'api=httpx.Client')[0]+b'class Session:'+prefix.split(b'class Session:')[1]
exec(compile(prefix,'alf.py','exec'))
from src.server.harness import alfworld as ah
from src.server.harness.session import FourHookSession
dest=root/'runs'/model
dest.mkdir(parents=True,exist_ok=True)
def normal(v):
    if isinstance(v,dict):return {str(k):normal(a) for k,a in v.items()}
    if isinstance(v,(list,tuple)):return [normal(a) for a in v]
    if isinstance(v,set):return sorted(normal(a) for a in v)
    if hasattr(v,'__dict__'):return normal(vars(v))
    return v
def monitor(cls,key):
    method=getattr(cls,key)
    @wraps(method)
    def observe(self,*args,**kw):
        evt=dict(method=key,inputs=normal([args,kw]),before=normal(self))
        events.append(evt)
        result=method(self,*args,**kw)
        evt.update(after=normal(self),result=normal(result))
        return result
    setattr(cls,key,observe)
for key in ('h2','h3','h4','h5'):monitor(ah.Harness,key)
monitor(ah.ALFWorldHarnessRuntime,'pre_validate_action')
rescue=ah.transform_response
def trans(msg,history):
    result=rescue(msg,history)
    turns[-1]['after_rescue']=deepcopy(result)
    return result
ah.transform_response=trans
orig=FourHookSession._finish_action
def finish(self,*args):
    result=orig(self,*args)
    turns[-1]['after_h2']=deepcopy(result.messages)
    return result
FourHookSession._finish_action=finish
if mode=='collect':post=api.post
class Recorder:
    def post(self,url,json):
        n=len(turns)
        if mode=='collect':
            resp=post(url,json=json)
            resp.raise_for_status()
            data=resp.json()
        else:
            ref=target['turns'][n]
            assert json==ref['request'],(model,i,a,n,'request')
            data=deepcopy(ref['response'])
        t=dict(request=deepcopy(json),response=deepcopy(data))
        if mode!='collect':t['raw']=ref['raw']
        turns.append(t)
        return NS(status_code=200,json=lambda:data)
api=Recorder()
def raw_outputs():
    log=subprocess.check_output(['docker','logs','interface1215'],stderr=subprocess.DEVNULL,text=True)
    return {k:dict(text=t,tokens=tok,reason=why) for l in log.splitlines() if 'ALFTRACE [' in l for k,t,tok,why in [json.loads(l.split('ALFTRACE ',1)[1])]}
old={(r['idx'],r['arm'][2:]):r for r in map(json.loads,path.open())}
profiles=yaml.safe_load(Path('configs/tasks/alfworld.yaml').read_text())
tasks={}
events=[]
for a in ['0000','1111','1110']:
    cfg={f'h{j+2}':b=='1' for j,b in enumerate(a)}|dict(enabled=a!='0000')
    if a!='1110':
        prof=profiles['alfworld-std'+('-baseline' if a=='0000' else '')]['parameters']
        assert all((params|cfg)[k]==v for k,v in prof.items())
    tasks[a]=ALFWorld(**(params|cfg))
def run(i,a):
    global turns,events
    turns=[];events=[]
    task=tasks[a]
    h=old[i,a]
    assert task.data_files[i].endswith(h['game'])
    session=Session(task.tools)
    output=task.sync_start_sample(i,session)
    data=output.result
    assert data and hashlib.sha256(data['init_prompt'].encode()).hexdigest()==h['goal_hash']
    if mode=='collect':
        raw=raw_outputs()
        for t in turns:
            t['raw']=raw[t['response']['id']]
            assert len(t['raw']['tokens'])==t['response']['usage']['completion_tokens']
    for item in data['log']:turns[item['round']-1]['env']=item
    if a=='0000':assert not events and not any(data['harness_trace'].values())
    else:
        assert sum(x['method']=='h2' for x in events)==len(turns)
        assert sum(x['method']=='h4' for x in events)==len(turns)-1
    return dict(model=model,arm=a,idx=i,kind=h['kind'],turns=turns,events=events,hooks=data['harness_trace'],status=str(output.status),success=int(data['result']),init=data['init_prompt'],last_history=session.history)
def save(p,v):
    temp=p.with_suffix('.tmp')
    with gzip.open(temp,'wt') as f:json.dump(v,f,ensure_ascii=False)
    temp.replace(p)
def summary(v):
    return dict(model=model,idx=i,arm=a,turns=len(v['turns']),actions=sum('env' in t for t in v['turns']),status=v['status'],success=v['success'])
ids=[0,10,25,57,71,92] if mode!='pilot' else [0,4,71,84,85]
for i in ids:
 for a in (['0000','1111'] if mode!='pilot' else ['1111']):
    out=dest/f'{i}_{a}.json.gz'
    if mode=='collect':
        if out.is_file():continue
        row=run(i,a)
        save(out,row)
        print('collected',summary(row),flush=True)
        continue
    target=json.load(gzip.open(out if mode=='replay' else root.parent/model/f'{i}_{a}.json.gz'))
    row=run(i,a)
    for k in target:
        if k!='same_actions':assert row[k]==target[k],(i,a,k)
    record=summary(row)
    if a=='1111':
        assert not row['hooks']['h5']
        other=run(i,'1110')
        for k in ['turns','hooks','status','success','init','last_history']:
            assert row[k]==other[k],(i,k,'H5')
        record['h5_same']=True
    print(json.dumps(record),flush=True)
