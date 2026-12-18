from pathlib import Path
import asyncio,sys,os,logging,copy,json,yaml,ast,hashlib,contextvars,contextlib,io
from types import SimpleNamespace
import legacy
from openai.types.chat import ChatCompletion
ROOT=Path(__file__).resolve().parent
H=ROOT.parents[1]
DB=H/'pilot_1214/vendor/external_audit/DBBench'
sys.path.insert(0,str(DB))
from src.server.tasks.dbbench.task import DBBenchTask, MySQLDatabase, DBBenchHarnessRuntime, DBBenchHarness
# Use the prepared WikiSQL development set to initialize DBBenchTask.
# The actual data set is installed by expanded.py or locked.py immediately after construction.
DATA=Path(os.environ.get('DBBENCH_DATA', ROOT/'standard.jsonl'))
TOOLS=yaml.safe_load((DB/'configs/tasks/dbbench.yaml').read_text())['default']['parameters']['tools']
ARMS={k[2:]:v for k,v in legacy.build_16_arms()}
MODELS=['Qwen2.5-3B-Instruct','Qwen3-4B']
OLD=legacy.pick_stratified_tasks(DATA) if DATA.exists() else []
logging.getLogger('src.server.tasks.dbbench').setLevel(logging.CRITICAL)
track=contextvars.ContextVar('audit')
orig_sql=MySQLDatabase.execute
orig_update=DBBenchHarnessRuntime.update_state_after_sql
orig_context=DBBenchHarness.bind_task_context
async def watch_sql(self,sql,*args,**kw):
    result=await orig_sql(self,sql,*args,**kw)
    t=track.get()
    t['sql'].append([len(t['calls']),sql,result])
    return result
def watch_update(self,sql,response,*args,**kw):
    t=track.get()
    t['updates'].append([len(t['calls']),sql,response])
    return orig_update(self,sql,response,*args,**kw)
def watch_context(self,ctx):
    assert set(ctx)<=set('description type table evidence add_description'.split())
    track.get()['context']=sorted(ctx)
    return orig_context(self,ctx)
DBBenchHarnessRuntime.update_state_after_sql=watch_update
MySQLDatabase.execute=watch_sql
DBBenchHarness.bind_task_context=watch_context
class Tap:
    def __init__(self,provider):
        self.chat=self.completions=self
        self.provider=provider
    async def create(self,**kw):
        t=track.get()
        req=copy.deepcopy(kw)
        assert req['temperature']==0 and req['seed']==42 and req['max_tokens']==1024 and req['tool_choice']=='auto'
        assert req.get('extra_body')==({'chat_template_kwargs':{'enable_thinking':False}} if req['model']==MODELS[1] else None)
        assert not any('[HARNESS_TRACE_V1]' in m.get('content','') for m in req['messages'])
        try:
            resp=await self.provider(req,len(t['calls']))
        except Exception as exc:
            import gzip
            p=ROOT/'faults'/t['model']
            p.mkdir(exist_ok=True,parents=True)
            with gzip.open(p/f"{t['idx']}_{t['arm']}_{len(t['calls'])}.gz",'wt') as f:
                json.dump(dict(record=t,request=req,reason=type(exc).__name__,status=getattr(exc,'status_code',None)),f)
            raise
        t['calls'].append(dict(request=req,response=resp))
        return ChatCompletion.model_validate(resp)
def make(arm):
    return DBBenchTask(name='db_C_'+arm,data_file=str(DATA),db_file='',db_password=os.environ['MYSQL_ROOT_PASSWORD'],max_round=15,tools=copy.deepcopy(TOOLS),harness=ARMS[arm],env_driver='native_mysql',env_options=dict(host='127.0.0.1',port=int(os.environ['DBPORT'])))
async def episode(task,model,arm,idx,provider):
    t=dict(idx=idx,arm=arm,model=model,calls=[],sql=[],updates=[])
    token=track.set(t)
    sess=legacy.LocalVLLMSession(Tap(provider),model,TOOLS,model==MODELS[1])
    try:
        res=await task.start_sample(idx,sess)
        status=res.status.value
        assert not sess.api_errors and len(t['calls'])==sess.llm_calls,(idx,arm,'API error',sess.history[-4:][0].get('role'))
        assert status in ('completed','task limit reached'),(idx,arm,status)
        assert bool(res.result.get('is_correct',False))==bool(sess.reward)
        t.update(status=status,correct=int(sess.reward),turns=sess.llm_calls,prompt=sess.prompt_tokens,completion=sess.completion_tokens,history=sess.history,trace=res.result['harness_trace'])
        assert not t['trace']['h2']
        assert len(t['trace']['h3'])==3*int(arm[1]), (idx,arm,'H3')
        assert len(t['trace']['h5'])<=int(arm[3])
        for call in t['calls']:
            sysmsg=call['request']['messages'][0]['content']
            assert sysmsg.count('Some tips that may help for this task:')==len(t['trace']['h5'])
        return t
    finally:track.reset(token)
def release(task):
    if task.env_controller_background_task: task.env_controller_background_task.cancel()
    assert not task.env_controller.sessions
def verify():
    src=H/'external_audit/run_dbbench_main_queue.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='6091bd9ba409c8ed7a0ea7282e87c48388d491569ee020d3b7b3e4f900694f87'
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()=='cf8dec6fb8051f46e6171136824aaa8b8707c3affbb3185c0bad2b39bc6b71e2'
    def nodes(p):
        return [ast.dump(n) for n in ast.parse(p.read_text()).body if getattr(n,'name',None) in ['build_16_arms','pick_stratified_tasks','LocalVLLMSession']]
    assert nodes(src)==nodes(Path(legacy.__file__)) and len(nodes(src))==3
    for model in MODELS:
        rows=list(map(json.loads,(H/f'results_dbbench/db_{model}.jsonl').read_text().splitlines()))
        assert len(rows)==640 and {(r['arm'][2:],r['task_idx'],r['task_type']) for r in rows}=={(arm,i,k) for arm in ARMS for i,k in OLD}
        for r in rows:
            assert ''.join(str(r['h'+str(n)]) for n in range(2,6))==r['arm'][2:]
    print('runner AST, standard data, 1280 historical keys verified')
