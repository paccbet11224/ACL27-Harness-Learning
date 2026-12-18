from design import *
import sys,os,string,time,threading,httpx,re,fcntl,gzip
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import lru_cache
model,b,stage=sys.argv[1:4]
assert model in models
client=httpx.Client(base_url='http://127.0.0.1:18815/v1/',timeout=180,trust_env=False)
backend=os.getenv('BACKEND','cpu')
cpu=backend in ('cpu','cuda')
served=client.get('models').json()['data'][0]['id']
assert served==model,(served,model)
def memo_call(req):
    path=P/'memo'/model
    path.mkdir(parents=True,exist_ok=True)
    f=path/(digest(json.dumps(req,sort_keys=True)+(str(True) if backend=='cpu' else backend))+'.json')
    if f.exists():return json.loads(f.read_text())
    for retry in range(5):
        try:
            response=client.post('chat/completions',json=req)
            if response.status_code==200:break
            if 'Already borrowed' not in response.text:raise RuntimeError(response.text[:380])
        except httpx.TransportError:
            if retry==4:raise
        time.sleep(.3+retry)
    response.raise_for_status()
    d=response.json()
    temp=f.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(d))
    temp.replace(f)
    return d
T=P/'out';T.mkdir(exist_ok=True)
class Run:
    def __init__(self,a,s):
        self.a=a;self.s=s;self.h=[];self.log=[]
    def ask(self,goal,state,acts,hint,rule,cap):
        labels=list(string.ascii_uppercase+string.ascii_lowercase+string.digits)[:len(acts)]
        if acts:
            assert 1<=len(acts)<=62
            menu='Choose ONE action by its letter.\n'+'\n'.join(f'{x}: {y}' for x,y in zip(labels,acts))+'\nLetter:'
        else:menu='Reply with ONE MySQL statement prefixed SQL: or submit FINAL: ["value"] as a JSON array of strings. After a successful update or insert submit FINAL: ["ok"]. No markdown or explanation.'
        prompt,flags=render(self.a,b,goal,state,menu,self.h,cap,hint,rule)
        req=dict(model=model,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=4 if acts else 160,seed=1215)
        if acts:
            if cpu:req.update(grammar='root ::= ['+''.join(labels)+']',max_tokens=1)
            else:req.update(guided_choice=labels)
        if model.startswith('Qwen3'):
            if cpu:req['messages'][0]['content']+='/no_think'
            else:req.update(chat_template_kwargs={'enable_thinking':False})
        r=memo_call(req);u=r['usage'];raw=r['choices'][0]['message']['content'] or ''
        if acts:action=acts[labels.index(raw.strip())]
        else:action=raw.strip().strip('`').removeprefix('sql\n').strip()
        self.log.append(dict(prompt=prompt,raw=raw,action=action,fire=flags,pt=u['prompt_tokens'],ct=u['completion_tokens'],finish=r['choices'][0]['finish_reason']))
        return action
    def observed(self,act,state,failed):
        self.h.append((act,state,failed));self.log[-1].update(result=state,failed=bool(failed))
    def record(self,ok,status):
        assert self.log
        row=dict(**self.s,backend=backend,model=model,bench=b,arm=self.a,success=int(ok),status=status,steps=len(self.log),pt=sum(x['pt'] for x in self.log),ct=sum(x['ct'] for x in self.log),fires=[sum(n in x['fire'] for x in self.log) for n in names],trace=self.log)
        return row

if b=='grid':
    import minigrid,gymnasium as gym
    from scene import babyai_scene_description
    def view(o):
        img=o['image'];n=img.shape[0]//2
        obj,col,_=img[n,-1]
        carry=minigrid.core.constants.IDX_TO_COLOR[col]+' '+minigrid.core.constants.IDX_TO_OBJECT[obj] if obj in (5,6,7) else None
        return 'Facing '+['east','south','west','north'][o['direction']]+'. '+'; '.join(babyai_scene_description(img,carry))
    def play(r,s):
        env=gym.make('MiniGrid-'+s['kind']+'-v0')
        try:
            o,_=env.reset(seed=s['seed']);g=env.unwrapped
            assert digest(str((g.grid.encode().tobytes(),g.agent_pos,g.agent_dir,o['mission'])))==s['layout']
            visit=s['kind'].startswith('GoTo')
            acts=['turn left','turn right','forward','pickup','drop','toggle','done']
            goal=o['mission']+('. Use done when adjacent.' if visit else '. Step onto the goal.')
            cap=24;seen={}
            for j in range(cap):
                state=view(o);seen[state]=seen.get(state,0)+1
                hint=''
                if visit and re.search(re.escape(o['mission'].split('the ')[-1])+r' 1 step (forward|right|left)(;|$)',state):hint='done'
                elif 'key 1 step forward' in state and 'carry' not in state:hint='pickup'
                elif 'door 1 step forward' in state and 'open ' not in state and 'carry' in state:hint='toggle'
                elif 'goal' in state:
                    t=state.split('goal')[-1].split(';')[0]
                    hint='forward' if 'forward' in t else 'turn left' if 'left' in t else 'turn right'
                elif 'wall 1 step forward' in state:hint='turn right'
                act=r.ask(goal,state,acts,hint,'Turns rotate 90 degrees. Pickup and toggle act on the cell directly ahead. Use the matching key to toggle a locked door.',cap)
                o,reward,done,trunc,_=env.step(acts.index(act))
                nxt=view(o);r.observed(act,nxt,nxt==state and reward==0)
                if done or trunc:return r.record(reward>0,'end')
                if seen.get(nxt,0)>=4:return r.record(False,'repeat')
            return r.record(False,'limit')
        finally:env.close()
elif b=='alf':
    import yaml
    os.chdir(P.parent/'profile1214');sys.path.insert(0,str(Path.cwd()))
    from src.server.tasks.alfworld import ALFWorld
    from src.server.tasks.alfworld.utils import process_ob
    p=yaml.safe_load(Path('configs/tasks/alfworld.yaml').read_text())['default']['parameters']
    for k in ('data_path','config_path','prompts_path'):p[k]=p[k].replace('/app/',str(Path.cwd())+'/')
    task=ALFWorld(**p);w=task.env
    def play(r,s):
        e=w.create_env(task.data_files[s['idx']])
        try:
            obs,info=w.reset_env(e)
            state='\n'.join(obs[0].split('\n\n')[1:])
            goal=state.split('Your task is to:')[-1].strip()
            targets=set(re.findall('[a-z]+',goal.lower()))-set('a an the to on in with and put some two at look find clean cool hot heat'.split())
            for j in range(50):
                acts=sorted(info['admissible_commands'][0])
                matches=[x for x in acts if x.split()[0] in ('take','put','move','use','clean','heat','cool') and targets.intersection(x.split())]
                new=[x for x in acts if x.startswith(('open ','go to ')) and x not in {a for a,_,_ in r.h}]
                hint=next(iter(matches or new),'')
                act=r.ask(goal,state,acts,hint,'Only nearby objects can be taken. Open closed containers to see inside. Use a sink for cleaning, fridge for cooling and microwave for heating.',50)
                obs,_,done,info=w.step_env(e,act)
                state=process_ob(obs[0]);r.observed(act,state,'Nothing happens' in state)
                if done[0]:return r.record(info['won'][0],'end')
                if len(r.h)>3 and len(set(x[0] for x in r.h[-3:]))==1:return r.record(False,'repeat')
            return r.record(False,'limit')
        finally:w.close_env(e)
elif b=='db':
    from dbadapter import play
else:raise ValueError(b)
def run(job):
    a,s=job
    return play(Run(a,s),s)
samples=json.loads((P/f'{b}.json').read_text())
split='smoke' if stage=='smoke' else 'blind' if stage=='blind' else 'dev'
plan=json.loads((P/'blind.json').read_text())[b][model] if stage=='blind' else None
sample=[s for s in samples if s['split']==split]
if plan:sample=sample[:plan['n']]
if stage=='smoke':sample=sample[-1:]
panel=plan['arms'] if plan else [zero,full] if stage in ('smoke','screen') else arms
file=T/f'{b}_{model}_{split}.jsonl.gz'
done={(x['arm'],x['idx']) for x in map(json.loads,gzip.open(file,'rt'))} if file.exists() else set()
jobs=[(a,s) for a in panel for s in sample if (a,s['idx']) not in done]
random.Random(1215).shuffle(jobs)
if 'SHARDS' in os.environ:jobs=[(a,s) for a,s in jobs if s['idx']%int(os.environ['SHARDS'])==int(os.environ['RANK'])]
print('jobs',b,stage,model,len(jobs))
with ThreadPoolExecutor(int(os.getenv('WORKERS','12'))) as pool:
    pending=[pool.submit(run,j) for j in jobs]
    try:
        for i,f in enumerate(as_completed(pending)):
            row=f.result()
            blob=gzip.compress((json.dumps(row,ensure_ascii=False)+'\n').encode(),compresslevel=2,mtime=0)
            with open(file,'ab',buffering=0) as fp:
                fcntl.flock(fp,fcntl.LOCK_EX);fp.write(blob)
            print(i+1,b,row['idx'],row['arm'],row['success'],row['steps'])
    finally:
        for f in pending:f.cancel()
