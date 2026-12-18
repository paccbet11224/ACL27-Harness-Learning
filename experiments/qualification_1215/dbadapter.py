from normalize import normalize
from design import *
import sys,asyncio,logging,yaml,re
from copy import deepcopy
from types import SimpleNamespace
base=P.parent/'external_audit'/'DBBench'
sys.path.insert(0,str(base))
from src.server.tasks.dbbench.task import DBBenchTask
logging.getLogger('src.server.tasks.dbbench.interaction').setLevel(logging.CRITICAL)
tools=yaml.safe_load((base/'configs/tasks/dbbench.yaml').read_text())['default']['parameters']['tools']
data=base/'data/dbbench/standard.jsonl'
limit=6
class DB:
    def __init__(self,r,schema):
        self.r=r;self.history=[];self.reward=0;self.schema=schema
        self.controller=SimpleNamespace(env_output=SimpleNamespace(history=[]))
    def inject(self,x):
        if isinstance(x,dict) and x.get('role'):self.history.append(deepcopy(x))
        elif hasattr(x,'reward'):self.reward=float(x.reward or 0)
    def set_full_history(self,x):pass
    async def action(self):
        r=self.r
        last=self.history[-1].get('content','') if r.log else ''
        if r.log:
            last=last[:650]
            bad=bool(re.search('error|invalid|must call|no valid',last,re.I)) or not r.log[-1]['parsed']
            r.observed(r.log[-1]['action'],last,bad)
        state=self.schema+'\n'+last
        hint='Submit the answer if the result already answers the question.' if r.h and not r.h[-1][2] else 'Inspect a sample row with SELECT * and LIMIT 1 if uncertain.'
        s=await asyncio.to_thread(r.ask,self.history[1]['content'],state,[],hint,'Use backticks for identifiers, single quotes for values. Columns are text. Cast numbers for numeric comparison.',limit)
        s=normalize(s)
        r.log[-1].update(normalized=s,adapter="v2")
        msg=dict(role='assistant',content=s)
        op=None
        if re.match(r'(?is)^(sql\s*:|select\s|show\s|desc\s|describe\s|insert\s|update\s|with\s)',s):
            sql=re.sub(r'(?i)^sql\s*:\s*','',s).strip().rstrip(';')
            if ';' not in sql and re.match(r'(?i)^(select|show|desc|describe|insert|update|with)\b',sql) and not re.search(r'(?i)\b(outFile|dumpFile|load_file|sleep|benchmark|information_schema|performance_schema|mysql\.)',sql):
                op='execute_sql';args={'query':sql}
        elif re.match(r'(?i)^final:',s):
            v=s.split(':',1)[1].strip()
            try:v=json.loads(v)
            except ValueError:pass
            op='commit_final_answer';args={'answers':[str(x) for x in (v if isinstance(v,list) else [v])]}
        r.log[-1].update(parsed=bool(op),op=op,args=args if op else None)
        if op:msg.update(content='',tool_calls=[dict(type='function',id='c'+str(len(r.log)),function=dict(name=op,arguments=json.dumps(args)))])
        self.inject(msg)
        return SimpleNamespace(messages=[msg])
def play(r,s):
    async def evaluate():
        task=DBBenchTask(name='qual_db',data_file=str(data),db_file='',max_round=limit,tools=deepcopy(tools),harness={'enabled':False},env_driver='native_mysql',env_options={'host':'127.0.0.1','port':13815},db_password=(P/'.dbpass').read_text().strip())
        entry=task.dataset[s['idx']][0]
        schema='\n'.join(x for x in task._build_init_sql(entry) if isinstance(x,str))
        c=DB(r,schema)
        try:res=await task.start_sample(s['idx'],c)
        finally:
            if task.env_controller_background_task:task.env_controller_background_task.cancel()
        d=res.result
        assert isinstance(d,dict) and 'harness_trace' in d,(s,res.status)
        ok=int(d.get('is_correct',False));assert ok==int(c.reward)
        if len(r.h)<len(r.log):
            result='committed' if r.log[-1]['op']=='commit_final_answer' else next((m['content'] for m in reversed(c.history) if m.get('role')=='tool'),'no result')
            r.observed(r.log[-1]['action'],result,not r.log[-1]['parsed'] or 'error' in result.lower())
        return r.record(ok,str(res.status))
    return asyncio.run(evaluate())
