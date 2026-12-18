from design import *
from collections import defaultdict
import gymnasium as gym,minigrid
def ids(path,key):return {json.loads(s)[key] for s in path.open()}
old=ids(P.parent/'profile1214/alf_Qwen3-8B.jsonl','idx')|ids(P.parent/'pilot1214/out/alf_Qwen3-8B.jsonl','idx')
alf=[]
for k,files in json.load(open(P.parent/'profile1214/data/alfworld/new_std.json')).items():
    for f in files:alf.append((k,f))
db=list(map(json.loads,open(P.parent/'external_audit/DBBench/data/dbbench/standard.jsonl')))
od=ids(P.parent/'results_dbbench/db_Qwen3-8B.jsonl','task_idx')|ids(P.parent/'pilot1214/out/db_Qwen3-8B.jsonl','idx')
rng=random.Random(1215)
def strat(data,skip):
    buckets=defaultdict(list)
    for i,k in enumerate(data):
        if i not in skip:buckets[k].append(i)
    for v in buckets.values():rng.shuffle(v)
    return [dict(idx=v[j],kind=k) for j in range(len(data)) for k,v in sorted(buckets.items()) if j<len(v)]
a=strat([k for k,f in alf],old)
d=strat([x['type'][0] for x in db],od)
grid=[]
for k in ['Empty-Random-6x6','DoorKey-5x5','GoToObject-6x6-N2','SimpleCrossingS9N2']:
    env=gym.make('MiniGrid-'+k+'-v0')
    unique=set()
    for i in range(121500,130000):
        obs,_=env.reset(seed=i)
        sig=digest(str((env.unwrapped.grid.encode().tobytes(),env.unwrapped.agent_pos,env.unwrapped.agent_dir,obs['mission'])))
        if sig in unique:continue
        unique.add(sig)
        grid.append(dict(idx=i,kind=k,layout=sig))
        if len(unique)==31:break
    env.close()
    assert len(unique)==31,(k,len(unique))
g=[dict(x,idx=x['idx']+n*1000000,seed=x['idx']) for row in zip(*(grid[j:j+31] for j in range(0,124,31))) for n,x in enumerate(row)]
for b,v in zip(['alf','db','grid'],[a,d,g]):
    print(b,len(v),v[:2])
    for i,x in enumerate(v):x.update(split='dev' if i<20 else 'blind' if i<min(len(v)-1,120) else 'smoke')
    print('smoke',v[-1])
    (P/f'{b}.json').write_text(json.dumps(v,indent=1))
