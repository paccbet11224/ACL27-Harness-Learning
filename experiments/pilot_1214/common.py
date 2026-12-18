import fcntl
import sys,os,json,random,time,hashlib,re,threading,httpx
from pathlib import Path
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
model,port=sys.argv[1:3]
arms=['0000','1111','1010','0101','1100','0011','1001','0110']
root=Path(__file__).resolve().parent
smoke='smoke' in sys.argv
api=httpx.Client(base_url=f'http://127.0.0.1:{port}/v1/',timeout=240,trust_env=False,limits=httpx.Limits(max_keepalive_connections=0))
assert api.get("models").json()['data'][0]['id']==model
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def switches(a):
    return dict(enabled=a!='0000',**{'h'+str(i+2):v=='1' for i,v in enumerate(a)})
class Chat:
    def __init__(self,tools=None):
        self.tools=tools
        self.history=[]
        self.controller=NS(env_output=NS(history=[]))
        self.pt=self.ct=self.reward=self.cut=0
        self.raw=[]
        self.t=time.time()
    def cover(self,x): self.history=deepcopy(x)
    def set_tools(self,x): self.tools=deepcopy(x)
    def set_full_history(self,x): assert x
    def inject(self,x):
        if isinstance(x,dict) and x.get('role'):self.history.append(deepcopy(x))
        elif hasattr(x,'reward'):self.reward=float(x.reward or 0)
    def ask(self,prompt,n=32):
        while (root/("cool_"+port)).exists():time.sleep(1)
        req=dict(model=model,temperature=0,max_tokens=n,messages=[dict(role='user',content=prompt)],seed=1214,stop=['\n'],truncate_prompt_tokens=12288-n)
        if model.startswith('Qwen3'):req['chat_template_kwargs']={'enable_thinking':False}
        r=send(req)
        if r.status_code!=200:raise RuntimeError(r.text[:450])
        d=r.json();self.pt+=d['usage']['prompt_tokens'];self.ct+=d['usage']['completion_tokens']
        self.cut+=int(d['usage']['prompt_tokens']>=12288-n)
        s=d['choices'][0]['message']['content'] or ''
        self.raw.append(s)
        return s.strip().strip('` ')
    def record(self,idx,kind,goal,score,success,**kwargs):
        return dict(model=model,idx=idx,kind=kind,goal_hash=digest(goal),score=score,success=int(success),steps=len(self.raw),prompt_tokens=self.pt,completion_tokens=self.ct,context_hits=self.cut,seconds=round(time.time()-self.t,3),outputs=self.raw,**kwargs)
def render(m):
    if m.get('tool_calls'):return 'Previous call: '+str([x['function'] for x in m['tool_calls']])
    return str(m.get('content',''))
def run(bench,sample,episode,workers):
    path=root/'out'/f'{"smoke_" if smoke else ""}{bench}_{model}.jsonl'
    done={(r['arm'],r['idx']) for r in map(json.loads,path.open())} if path.exists() else set()
    queue=[(a,s) for a in arms for s in sample if (a,s[1]) not in done]
    if smoke:queue=[(a,sample[0]) for a in arms[:2] if (a,sample[0][1]) not in done]
    random.Random(1214).shuffle(queue)
    if "SHARD" in os.environ:
        assert bench=="alf" and not smoke
        queue=[(a,s) for a,s in queue if arms.index(a)%4==int(os.environ["SHARD"])]
        workers=4 if "8B" in model else 6
    with path.open('a') as out,ThreadPoolExecutor(workers) as pool:
        fs={pool.submit(episode,a,s):a for a,s in queue}
        try:
            for f in as_completed(fs):
                r=f.result();r.update(arm=fs[f],bench=bench)
                assert r['steps'] and r['prompt_tokens']
                fcntl.flock(out,fcntl.LOCK_EX)
                print(json.dumps(r),file=out,flush=True)
                fcntl.flock(out,fcntl.LOCK_UN)
                print(bench,model,r['arm'],r['idx'],r['score'],r['steps'],r['seconds'],flush=True)
        except BaseException:
            for f in fs:f.cancel()
            raise
def send(req):
    for retry in range(3):
        try:return api.post('chat/completions',json=req)
        except (httpx.RemoteProtocolError,httpx.ConnectError):
            if retry==2:raise
            print('Retrying interrupted local transport',flush=True)
            time.sleep(.4)

def tool_history(history):
    # Llama 3.2's template requires exactly one call if the key exists.
    if not model.startswith('Llama'):return history
    result=[]
    for m in deepcopy(history):
        if m.get('tool_calls'):
            for call in m['tool_calls']:result.append({**m,'tool_calls':[call]})
        else:
            m.pop('tool_calls',None)
            if m.get('content') is None:m['content']=''
            result.append(m)
    return result

def native_request(req):
    req['messages']=tool_history(req['messages'])
    limit=req.pop('truncate_prompt_tokens')
    for i in range(20):
        r=send(req)
        if r.status_code==400 and 'maximum context length' in r.text.lower():
            r=send(dict(req,truncate_prompt_tokens=limit))
        if r.status_code!=400 or 'Already borrowed' not in r.text:return r
        time.sleep(.2*(1+i))
    return r
