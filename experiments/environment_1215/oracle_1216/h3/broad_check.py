from switch import *
from db import MODELS,make,release
from verify import fake,sql,commit
import json,asyncio,contextlib,io,math,ast,collections
from decimal import Decimal
def result(raw):
    def node(v):
        if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=='Decimal' and len(v.args)==1:
            return float(Decimal(ast.literal_eval(v.args[0])))
        if isinstance(v,(ast.List,ast.Tuple)):return [node(x) for x in v.elts]
        return ast.literal_eval(v)
    return [x[0] for x in node(ast.parse(raw,mode='eval').body)]
def same(a,b):
    if len(a)!=len(b):return False
    try:return all(math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-7) for x,y in zip(sorted(map(float,a)),sorted(map(float,b))))
    except (TypeError,ValueError):return sorted(map(str,a))==sorted(map(str,b))
def load(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def dataset(rows):
    return [(copy.deepcopy({k:v for k,v in r['entry'].items() if k!='label'}),r['entry']['label']) for r in rows]
async def check():
    pool=load(HERE/'confirmation_pool.jsonl')
    for r in pool:
        assert set(r['entry'])=={'description','add_description','label','type','table'} and r['entry']['type']==['other']
    task=make('0111')
    task.dataset=dataset(pool)
    sem=asyncio.Semaphore(5)
    async def trial(i):
        async with sem:
            q=pool[i]
            y=q['entry']['label']
            model=MODELS[i%2]
            t=await run(task,model,'111',i,fake([sql(q['oracle']),commit(y)]))
            raw=t['sql'][0][2]
            try:
                if not same(result(raw),y):return 'dialect'
            except Exception:return 'sql_or_parse'
            if t['correct']!=1:return 'gold_rejected'
            bad=await run(task,model,'000',i,fake([sql('SELECT 1'),commit(['definitely_incorrect_1216'])]))
            assert not bad['correct']
            return 'ok'
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res=await asyncio.gather(*(trial(i) for i in range(len(pool))),return_exceptions=True)
        for v in res:
            if isinstance(v,BaseException):raise v
        print('MySQL and scorer audit',collections.Counter(res))
        take=[];extras=[]
        for op in ['AVG','SUM','MAX','MIN','COUNT','select']:
            ok=[r for r,s in zip(pool,res) if r['info']['op']==op and s=='ok']
            print(op,len(ok))
            assert len(ok)>=80
            take+=ok[:16];extras+=ok[16:80]
        (HERE/'holdout_eligibility.json').write_text(json.dumps(res))
        with (HERE/'confirm.jsonl').open('w') as f:
            for r in take+extras:print(json.dumps(r,ensure_ascii=False),file=f)
    finally:release(task)
if __name__=='__main__':asyncio.run(check())
