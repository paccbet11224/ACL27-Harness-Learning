from common import *
import asyncio,yaml,logging
base=root.parent/'external_audit'/'DBBench'
sys.path.insert(0,str(base))
from src.server.tasks.dbbench.task import DBBenchTask
logging.getLogger('src.server.tasks.dbbench.interaction').setLevel(logging.CRITICAL)
tools=yaml.safe_load((base/'configs/tasks/dbbench.yaml').read_text())['default']['parameters']['tools']
data=base/'data/dbbench/standard.jsonl'
rows=list(map(json.loads,data.open()))
old={json.loads(x)['task_idx'] for x in (root.parent/'results_dbbench/db_Qwen3-8B.jsonl').open()}
rng=random.Random(1215)
sample=[]
for tp in sorted({x['type'][0] for x in rows}):
    ids=[i for i,x in enumerate(rows) if x['type'][0]==tp and i not in old]
    sample.extend((tp,i) for i in rng.sample(ids,2))
assert len(sample)==20
class Session(Chat):
    async def action(self):
        hints='\n'.join(x['function']['name']+': '+x['function']['description'] for x in self.tools)
        body='\n'.join(render(x) for x in self.history)
        prompt=hints+'\n'+body+'\nThe tool interface takes ONE line. To execute_sql output SQL: followed by one MySQL statement. To commit_final_answer output FINAL: followed by a JSON array of answer strings. No explanation or markdown.\nNext tool:'
        s=await asyncio.to_thread(self.ask,prompt,160)
        msg=dict(role='assistant',content=s)
        op=None
        if re.match(r'(?i)^(sql:|execute_sql:|select |show |desc |describe |insert |update |with )',s):
            op='execute_sql';args={'query':re.sub(r'(?i)^(sql|execute_sql):\s*','',s).strip('` ')}
        elif re.match(r'(?i)^(final|commit_final_answer):',s):
            op='commit_final_answer';v=s.split(':',1)[1].strip()
            try:v=json.loads(v)
            except ValueError:pass
            args={'answers':[str(x) for x in (v if isinstance(v,list) else [v])]}
        if op:
            msg.update(content='',tool_calls=[dict(type='function',id='call_'+str(len(self.raw)),function=dict(name=op,arguments=json.dumps(args)))])
        self.inject(msg)
        return NS(messages=[msg])
def episode(a,s):
    tp,i=s
    async def evaluate():
        task=DBBenchTask(name='db_'+a,data_file=str(data),db_file='',max_round=15,tools=deepcopy(tools),harness=switches(a)|dict(h5_top_k=1),env_driver='native_mysql',env_options={'host':'127.0.0.1','port':13714},db_password=(root/'.dbpass').read_text().strip())
        c=Session(deepcopy(tools))
        try:res=await task.start_sample(i,c)
        finally:
            if task.env_controller_background_task:task.env_controller_background_task.cancel()
        d=res.result
        assert isinstance(d,dict) and 'harness_trace' in d,(i,res.status)
        ok=int(d.get('is_correct',False));assert ok==int(c.reward)
        return c.record(i,tp,json.dumps(rows[i],sort_keys=True),100*ok,ok,status=str(res.status),hooks={k:len(v) for k,v in d['harness_trace'].items()},calls=[m['tool_calls'][0]['function'] for m in c.history if m.get('tool_calls')])
    return asyncio.run(evaluate())
if __name__=='__main__':run('db',sample,episode,12 if '8B' not in model else 8)
