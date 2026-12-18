# Run offline in profile1214. No access to any model. Export only lengths, hashes and rewards.
import os,json,sys,hashlib,random,yaml
from pathlib import Path
from src.server.tasks.alfworld.environment import SingleAlfredTWEnv
from src.server.tasks.alfworld.utils import load_config
base=Path.cwd()/'data/alfworld'
os.environ['ALFWORLD_DATA']=str(base)
cfg=load_config('src/server/tasks/alfworld/configs/base_config.yaml')
cfg['general']['training_method']='dagger'
cfg['dagger']['training']['max_nb_steps_per_episode']=150
def play(p):
    random.seed(1216)
    game=str(base/p)
    def run(actions=None):
        env=SingleAlfredTWEnv(cfg if actions is None else load_config('src/server/tasks/alfworld/configs/base_config.yaml'),game,train_eval='train' if actions is None else 'eval_out_of_distribution').init_env(1)
        trace=[]
        try:
            obs,info=env.reset()
            assert ('extra.expert_plan' in info)==(actions is None)
            for i in range(150 if actions is None else len(actions)):
                a=info['extra.expert_plan'][0][0] if actions is None else actions[i]
                obs,reward,done,info=env.step([a])
                trace.append(a)
                if done[0] or info['won'][0] or trace[-6:]==['look']*6:break
            return trace,bool(info['won'][0]),float(reward[0])
        finally:env.close()
    seq,won,reward=run()
    replay,won2,r2=run(seq[:50])
    return dict(path=p,n=len(seq),won=won,reward=reward,won50=won2,reproduced=(won2==(won and len(seq)<=50) and seq[:50]==replay and float(won2)==r2),digest=hashlib.sha256(json.dumps(seq).encode()).hexdigest())
for path in sys.argv[1:]:
    print('AUDIT',json.dumps(play(path)),flush=True)
