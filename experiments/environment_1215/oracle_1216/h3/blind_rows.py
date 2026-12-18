"""Mask table row metadata inside the harness. Reuse the exact logged SQL observations."""
from switch import *
from references import reference
from db import MODELS,make,release,MySQLDatabase
from replay import equal
from check_data import dataset,load
import asyncio,contextlib,io,gzip,json,collections
frozen=contextvars.ContextVar('frozen')
class Mismatch(BaseException): pass
class Done(BaseException): pass
class Blank(Split):
    def bind_task_context(self,ctx):
        ctx=copy.deepcopy(ctx)
        assert ctx['type']==['other']
        assert ctx['table']['table_info']['rows']
        ctx['table']['table_info']['rows']=[]
        track.get()['masked']=True
        return super().bind_task_context(ctx)
async def echo(self,sql,*args,**kwargs):
    t=track.get()
    row=frozen.get()
    j=len(t['sql'])
    if j>=len(row['sql']) or row['sql'][j][:2]!=[len(t['calls']),sql]:raise Mismatch('executed action')
    t['sql'].append(copy.deepcopy(row['sql'][j]))
    return row['sql'][j][2]
async def verify_set(folder):
    upstream.DBBenchHarness=Blank
    MySQLDatabase.execute=echo
    pool=load(HERE/('dev.jsonl' if folder=='dev' else 'confirm.jsonl'))
    tasks={}
    for arm in ['0111','1110','1111']:
        t=make(arm)
        t.dataset=dataset(pool);tasks[arm]=t
    lim=asyncio.Semaphore(4)
    async def play(p):
        async with lim:
            row=json.load(gzip.open(p))
            tk=frozen.set(row)
            mask=row['mask']
            async def provider(req,j):
                t=track.get()
                assert t.get('masked')
                if j==len(row['calls']) and row['status']=='context exceeded':
                    if not equal(t['updates'],row['updates']) or t['sql']!=row['sql']:raise Mismatch('prefix')
                    raise Done()
                if j>=len(row['calls']) or not equal(req,row['calls'][j]['request']):raise Mismatch('input '+str(j))
                return copy.deepcopy(row['calls'][j]['response'])
            try:
                rec=await (reference if mask.startswith('R') else run)(tasks[row['arm']],row['model'],mask,row['idx'],provider)
                for k in ['sql','updates','calls','turns','status','correct','trace']:
                    if not equal(rec[k],row[k]):raise Mismatch(k)
                return 'complete',len(row['calls'])
            except Done:return 'prefix',len(row['calls'])
            except Mismatch as e:return str(e),0
            finally:frozen.reset(tk)
    try:
        for d in sorted((HERE/'runs/msq4cuda'/folder).glob('*')):
            if not d.is_dir():continue
            MODELS[1]='Qwen3-8B' if d.name=='Qwen3-8B' else 'Qwen3-4B'
            files=sorted(d.glob('*.json.gz'))
            if 'tiny' in sys.argv:files=files[:8]
            with contextlib.redirect_stdout(io.StringIO()):
                result=await asyncio.gather(*(play(p) for p in files),return_exceptions=True)
            for p,v in zip(files,result):
                if isinstance(v,BaseException):raise v
                if not v[1]:print('mismatch',d.name,p.name,v[0])
            print(folder,d.name,len(files),'calls',sum(v[1] for v in result),'status',dict(collections.Counter(v[0] for v in result)))
    finally:
        for t in tasks.values():release(t)
if __name__=='__main__':asyncio.run(verify_set(sys.argv[1]))
