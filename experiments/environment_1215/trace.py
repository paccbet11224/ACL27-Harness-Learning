"""Run from Profile directory. Instrument without changing prompts, parser or scoring."""
from pathlib import Path
import sys, hashlib, json, gzip, subprocess
from copy import deepcopy
sys.path.insert(0,str(Path.cwd()))
src=Path('alf.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='dae795f62f237ff5a20ec1fc2d529ca1d23b4c3aa9fd9459460224fd297751b8'
exec(compile(src.split(b'tasks={}')[0],'alf.py','exec'))
from src.server.harness.session import FourHookSession
from src.server.harness import alfworld as ah
dest=Path(__file__).resolve().parent/os.environ.get('TRACE_GROUP','.')/model
dest.mkdir(parents=True,exist_ok=True)
post,finish,rescue=api.post,FourHookSession._finish_action,ah.transform_response
def request(url,**kw):
    turn={'request':deepcopy(kw['json'])}
    r=post(url,**kw)
    turn['response']=r.json()
    turns.append(turn)
    return r
def record_rescue(msg,history):
    reply=rescue(msg,history)
    turns[-1]['after_rescue']=deepcopy(reply)
    return reply
def record_finish(self,output,original,public):
    r=finish(self,output,original,public)
    turns[-1]['after_h2']=deepcopy(r.messages)
    return r
api.post=request
ah.transform_response=record_rescue
FourHookSession._finish_action=record_finish
def raw_outputs():
    lines=subprocess.check_output(['docker','logs','interface1215'],stderr=subprocess.DEVNULL,text=True).splitlines()
    return {k:dict(text=t,tokens=tok,reason=why) for l in lines if 'ALFTRACE [' in l for k,t,tok,why in [json.loads(l.split('ALFTRACE ',1)[1])]}
items={idx:(kind,path) for kind,idx,path in sample}
old={(r['idx'],r['arm'][2:]):r for r in map(json.loads,path.open())}
arms=sys.argv[4].split(',') if len(sys.argv)>4 else ['1111','1011']
tasks={a:ALFWorld(**(params|{f'h{j+2}':b=='1' for j,b in enumerate(a)}|dict(enabled=a!='0000'))) for a in arms}
for i in map(int,sys.argv[3].split(',')):
    for a in arms:
        out=dest/f'{i}_{a}.json.gz'
        if out.exists():continue
        task=tasks[a]
        assert task.data_files[i].endswith(items[i][1])
        turns=[]
        session=Session(task.tools)
        result=task.sync_start_sample(i,session)
        data=result.result
        raw=raw_outputs()
        for t in turns:
            t['raw']=raw[t['response']['id']]
            assert len(t['raw']['tokens'])==t['response']['usage']['completion_tokens']
        for l in data['log']:turns[l['round']-1]['env']=l
        hist=old[i,a]
        assert hashlib.sha256(data['init_prompt'].encode()).hexdigest()==hist['goal_hash']
        same=[l['action'] for l in data['log']]==hist['actions']
        row=dict(model=model,idx=i,arm=a,success=int(data['result']),status=str(result.status),turns=turns,hooks=data['harness_trace'],same_actions=same)
        tmp=out.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f: json.dump(row,f)
        tmp.replace(out)
        print(model,i,a,len(turns),session.calls,row['success'],same,repr(turns[0]['raw']['text'][:125]),flush=True)
