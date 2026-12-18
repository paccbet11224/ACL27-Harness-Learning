"""Run original Life-Harness task, tools, four hooks and TextWorld scoring via local vLLM."""
import os,json,sys,random,hashlib,time,yaml,httpx,threading
from types import SimpleNamespace as NS
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from src.server.tasks.alfworld import ALFWorld
model,port=sys.argv[1:3]
path=Path("alf_"+model+".jsonl")
params=yaml.safe_load(Path("configs/tasks/alfworld.yaml").read_text())["default"]["parameters"]
for k in ("data_path","config_path","prompts_path"):
    params[k]=params[k].replace("/app/",str(Path.cwd())+"/")
games=json.load(open("data/alfworld/new_std.json"))
rng=random.Random(1214)
sample=[];offset=0
for kind,files in games.items():
    sample.extend((kind,i+offset,files[i]) for i in rng.sample(range(len(files)),4 if kind in ['pick_cool_then_place','pick_heat_then_place'] else 3))
    offset+=len(files)
rng.shuffle(sample)
api=httpx.Client(base_url=f'http://127.0.0.1:{port}/v1/',timeout=150,trust_env=False)
assert api.get("models").json()['data'][0]['id']==model
class Session:
    def __init__(self,tools):
        self.tools=tools
        self.history=[]
        self.controller=NS(env_output=NS())
        self.pt=self.ct=self.turns=self.calls=0
    def cover(self,x): self.history=x
    def set_tools(self,x): self.tools=x
    def set_full_history(self,x): assert x
    def inject(self,x):
        if isinstance(x,dict) and x.get('role'): self.history.append(x)
    def sync_action(self):
        req=dict(model=model,temperature=0,max_tokens=192,tools=self.tools,messages=self.history,seed=1214)
        if model.startswith("Qwen3"):req['chat_template_kwargs']={'enable_thinking':False}
        r=api.post("chat/completions",json=req)
        if r.status_code!=200: raise RuntimeError(r.text[:320])
        d=r.json()
        self.pt+=d["usage"]["prompt_tokens"];self.ct+=d["usage"]["completion_tokens"];self.turns+=1
        msg={k:v for k,v in d['choices'][0]['message'].items() if k in ('role','content','tool_calls') and v is not None}
        self.calls+=len(msg.get('tool_calls',[]))
        self.inject(msg)
        return NS(messages=[msg])
tasks={}
for a in range(16):
    switches={f'h{i+2}':b=='1' for i,b in enumerate(f'{a:04b}')}
    tasks[a]=ALFWorld(**(params|switches|dict(enabled=a!=0)))
for t in tasks.values(): t.env.lock=tasks[0].env.lock
def episode(a,spec):
    kind,i,file=spec
    task=tasks[a];assert task.data_files[i].endswith(file)
    session=Session(task.tools);t=time.time()
    result=task.sync_start_sample(i,session)
    if not isinstance(result.result,dict) or 'result' not in result.result:raise RuntimeError(str(result.status))
    data=result.result
    return dict(model=model,arm=f'C_{a:04b}',kind=kind,idx=i,game=file,success=int(data["result"]),status=str(result.status),steps=session.turns,tool_calls=session.calls,prompt_tokens=session.pt,completion_tokens=session.ct,seconds=round(time.time()-t,2),hooks={k:len(v) for k,v in data['harness_trace'].items()},goal_hash=hashlib.sha256(data['init_prompt'].encode()).hexdigest(),actions=[v['action'] for v in data['log']])
done={(r['arm'],r['idx']) for r in map(json.loads,path.open())} if path.exists() else set()
queue=[(a,s) for a in [0,15,14,*range(1,14)] for s in sample if (f'C_{a:04b}',s[1]) not in done]
if 'test' in sys.argv:queue=[(a,sample[0]) for a in (0,15) if (f'C_{a:04b}',sample[0][1]) not in done]
with path.open('a') as out,ThreadPoolExecutor({'Qwen3-8B':6,'Qwen3-14B-AWQ':12}.get(model,18)) as pool:
    futures=[pool.submit(episode,*args) for args in queue]
    try:
        for f in as_completed(futures):
            r=f.result()
            print(json.dumps(r),file=out,flush=True)
            print(r['arm'],r['idx'],r['success'],r['steps'],r['tool_calls'],r['seconds'],flush=True)
    except BaseException:
        for f in futures:f.cancel()
        raise
