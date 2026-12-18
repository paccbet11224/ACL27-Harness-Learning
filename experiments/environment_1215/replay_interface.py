"""Offline repeat with saved model responses through the unmodified Profile runtime."""
from pathlib import Path
import json,sys,hashlib,gzip,os
from copy import deepcopy
from collections import Counter
sys.path.insert(0,str(Path.cwd()))
src=Path('alf.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='dae795f62f237ff5a20ec1fc2d529ca1d23b4c3aa9fd9459460224fd297751b8'
sys.argv=['alf.py','replay','0']
exec(compile(src.split(b'api=httpx.Client')[0]+b'class Session:'+src.split(b'class Session:')[1].split(b'tasks={}')[0],'alf.py','exec'))
from src.server.harness import alfworld as ah
from src.server.harness.session import FourHookSession
original=ah.ALFWorldHarnessRuntime.pre_validate_action
finish=FourHookSession._finish_action
def validate(self,*args,**kw):
    v=original(self,*args,**kw)
    reasons[v['reason']]+=1
    return v
def record_finish(self,*args):
    r=finish(self,*args)
    assert r.messages==current['after_h2']
    return r
FourHookSession._finish_action=record_finish
ah.ALFWorldHarnessRuntime.pre_validate_action=validate
class Offline:
    def post(self,url,json):
        global current
        current=next(seq)
        assert json==current['request'],(path,session.turns)
        return NS(status_code=200,json=lambda:deepcopy(current['response']))
api=Offline()
root=Path(__file__).resolve().parent
tasks={a:ALFWorld(**(params|{f'h{j+2}':b=='1' for j,b in enumerate(a)}|dict(enabled=True))) for a in ['1111','1011']}
for path in sorted([*root.glob('Q*/*.json.gz'),*root.glob('repeat/Q*/*.json.gz')]):
    d=json.load(gzip.open(path))
    reasons=Counter()
    model=d['model']
    seq=iter(d['turns'])
    task=tasks[d['arm']]
    session=Session(task.tools)
    result=task.sync_start_sample(d['idx'],session)
    assert next(seq,None) is None
    assert result.result['log']==[t['env'] for t in d['turns'] if 'env' in t],path
    assert result.result['harness_trace']==d['hooks']
    assert int(result.result['result'])==d['success'] and str(result.status)==d['status']
    print(json.dumps(dict(path=str(path.relative_to(root)),turns=session.turns,reasons=reasons)),flush=True)
