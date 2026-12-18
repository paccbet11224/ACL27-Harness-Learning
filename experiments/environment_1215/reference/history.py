"""Replay executed environment actions only. Historical model messages are unavailable."""
import os,sys,json,hashlib,yaml
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path.cwd()))
from src.server.tasks.alfworld import ALFWorld
from src.server.tasks.alfworld.utils import process_ob
root=Path(__file__).resolve().parent
conf=yaml.safe_load(Path('configs/tasks/alfworld.yaml').read_text())
p=conf['default']['parameters']|conf['alfworld-std-baseline']['parameters']
for k in ['data_path','config_path','prompts_path']: p[k]=p[k].replace('/app/',str(Path.cwd())+'/')
task=ALFWorld(**p)
models=['Qwen2.5-3B-Instruct','Qwen3-8B']
rows=[r for m in models for r in map(json.loads,open('alf_'+m+'.jsonl')) if r['arm'] in ('C_0000','C_1111')]
assert len(rows)==80
kinds=defaultdict(list)
for r in rows:kinds[r['kind']].append(r['idx'])
ids=sorted(min(g) for g in kinds.values())
assert ids==[0,10,25,57,71,92]
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
with (root/'history.jsonl').open('w') as f:
 for i in ids:
    env=task.env.create_env(task.data_files[i])
    try:
        for r in sorted([r for r in rows if r['idx']==i],key=lambda r:(r['model'],r['arm'])):
            assert task.data_files[i].endswith(r['game'])
            obs,info=task.env.reset_env(env)
            init='Here is your task. '+'\n'.join(obs[0].split('\n\n')[1:])+task.get_available_actions(info['admissible_commands'][0])
            assert digest(init)==r['goal_hash']
            done=won=False
            logs=[]
            for action in r['actions']:
                assert not done
                obs,_,end,info=task.env.step_env(env,action)
                won=bool(info['won'][0]);done=bool(end[0])
                logs.append([action,process_ob(obs[0]),done,won])
            assert int(won)==int(r['success']),r
            record={k:r[k] for k in ('model','idx','kind','arm','goal_hash','steps','success','status')}
            record.update(steps_executed=len(logs),won=won,game_sha256=hashlib.sha256(Path(task.data_files[i]).read_bytes()).hexdigest(),action_obs_sha256=digest(json.dumps(logs)))
            print(json.dumps(record),file=f,flush=True)
            print(i,r['model'],r['arm'],len(logs),won,flush=True)
    finally:task.env.close_env(env)
