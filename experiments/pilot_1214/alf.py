from common import *
import yaml
os.chdir(root.parent/'profile1214')
sys.path.insert(0,str(Path.cwd()))
from src.server.tasks.alfworld import ALFWorld
p=yaml.safe_load(Path('configs/tasks/alfworld.yaml').read_text())['default']['parameters']
for k in ('data_path','config_path','prompts_path'):p[k]=p[k].replace('/app/',str(Path.cwd())+'/')
games=json.load(open('data/alfworld/new_std.json'))
old={json.loads(l)['idx'] for l in open('alf_Qwen3-8B.jsonl')}
rng=random.Random(1215);sample=[];offset=0
for kind,files in games.items():
    candidates=[i for i in range(len(files)) if i+offset not in old]
    sample.extend((kind,i+offset,files[i]) for i in rng.sample(candidates,4 if kind in ['pick_cool_then_place','pick_heat_then_place'] else 2 if kind=='pick_clean_then_place' else 4 if kind=='pick_two_obj' else 3))
    offset+=len(files)
assert len(sample)==20
class Session(Chat):
    def sync_action(self):
        body='\n'.join(render(x) for x in self.history)
        hint=self.tools[0]['function']['description']
        action=self.ask(hint+'\n'+body+'\nThe interface calls take_action for you. Output ONLY one exact action from the latest list, without JSON, quotes, or commentary.\nAction:')
        msg=dict(role='assistant',content='',tool_calls=[dict(type='function',id='call_'+str(len(self.raw)),function=dict(name='take_action',arguments=json.dumps({'action':action})))])
        self.inject(msg)
        return NS(messages=[msg])
tasks={a:ALFWorld(**(p|switches(a))) for a in arms}
for t in tasks.values():t.env.lock=tasks['0000'].env.lock
def episode(a,s):
    kind,i,file=s
    task=tasks[a];assert task.data_files[i].endswith(file)
    c=Session(task.tools)
    res=task.sync_start_sample(i,c)
    data=res.result
    return c.record(i,kind,data['init_prompt'],int(data['result'])*100,data['result'],game=file,status=str(res.status),hooks={k:len(v) for k,v in data['harness_trace'].items()},actions=[x['action'] for x in data['log']])
if __name__=='__main__':run('alf',sample,episode,16 if '8B' not in model else 10)
