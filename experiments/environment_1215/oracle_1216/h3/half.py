from switch import *
from references import reference
from check_data import load,dataset
from db import MODELS,make,release
import json,asyncio,contextlib,io,time,gzip,os,hashlib
from openai import AsyncOpenAI,APIConnectionError
import httpx
mi=int(sys.argv[1])
MODELS.extend(['Llama-3.2-3B-Instruct','Qwen3-8B','Hermes-3-Llama-3.1-8B'])
if mi==3:
    MODELS[1]=MODELS[3]
model=MODELS[mi]
rep=int(sys.argv[2])
assert rep in (1,2,3) and mi in (0,1,3,4)
mode='dev'
ref=os.environ.get('REFERENCE','')
assert ref in ('','R1110','R1111')
destination=HERE/'runs'/os.environ['ENGINE']/('confirm'+str(rep))/model
destination.mkdir(parents=True,exist_ok=True)
ids=list(range(96))
shard=os.environ.get('PART','all')
if shard!='all':
    assert shard in ('0','1') and mi==0
    ids=[i for i in ids if (i+i//16+rep)%2==int(shard)]
    assert len(ids)==48
masks=['000','100','001','101','011','111']
if ref:masks=[ref]
fixed={1:'011',3:'001',4:'101'}
class Exceeded(BaseException):
    pass
class BadRequest(BaseException):
    pass
async def main():
    client=AsyncOpenAI(base_url='http://127.0.0.1:'+os.environ['LOCAL_PORT']+'/v1',api_key="local",max_retries=0,timeout=420,http_client=httpx.AsyncClient(trust_env=False,timeout=420,limits=httpx.Limits(max_connections=6,max_keepalive_connections=6,keepalive_expiry=2)))
    assert (await client.models.list()).data[0].id==model
    task=make(ref[1:] if ref else '0111')
    if mode in ('dev','pilot'):task.dataset=dataset(load(HERE/'confirm.jsonl'))
    lim=asyncio.Semaphore(int(os.environ.get('PARALLEL','2')))
    async def one(i,mask):
        async with lim:
            p=destination/f'{i}_{mask}.json.gz'
            if p.exists():return json.load(gzip.open(p))
            start=time.monotonic()
            async def provider(req,n):
                try:
                    for attempt in range(3):
                        try:
                            ans=await client.chat.completions.create(**req)
                            break
                        except APIConnectionError as err:
                            print('transport',model,i,mask,n,attempt,type(err.__cause__).__name__,file=sys.stderr,flush=True)
                            if attempt==2:raise
                            await asyncio.sleep(1+attempt)
                    return ans.model_dump(exclude_none=True)
                except Exception as e:
                    state=track.get()
                    if getattr(e,'status_code',None)==400 and 'exceeds the available context size' in str(e):
                        raise Exceeded(copy.deepcopy(state))
                    record=dict(message=str(e)[:400],status=getattr(e,'status_code',None),t=state,request=req)
                    with gzip.open(destination/f'{i}_{mask}.{time.time_ns()}.fault.gz','wt') as f:json.dump(record,f)
                    raise BadRequest(str(e)[:180])
            try:
                rec=await (reference if ref else run)(task,model,mask,i,provider)
            except Exceeded as e:
                rec=e.args[0]
                assert len(rec['calls'])>0
                usage=[c['response']['usage'] for c in rec['calls']]
                rec.update(mask=mask,status="context exceeded",correct=0,turns=len(usage),
                    prompt=sum(c['prompt_tokens'] for c in usage),completion=sum(c['completion_tokens'] for c in usage))
            except BadRequest as e:
                raise RuntimeError(str(e))
            rec['elapsed']=time.monotonic()-start
            with gzip.open(str(p)+'.part','wt') as f:json.dump(rec,f)
            os.replace(str(p)+'.part',p)
            print(model,i,mask,rec['correct'],rec['turns'],len(rec['sql']),round(rec['elapsed'],1),file=sys.stderr,flush=True)
            return rec
    try:
        batch=[(i,k) for i in ids for k in masks]
        if mi in fixed:
            more=[fixed[mi]] if not ref else (['R1110'] if ref=='R1110' else [])
            batch.extend((i,k) for i in range(96,480) for k in more)
        import random
        random.Random(12160+rep).shuffle(batch)
        assert mi==0 and rep==3 and shard=='0'
        side=int(os.environ['SIDE'])
        batch=[(i,k) for i,k in batch if (i//2)%2==side]
        assert len(batch)==24*len(masks)
        with contextlib.redirect_stdout(io.StringIO()):
            out=await asyncio.gather(*(one(i,k) for i,k in batch),return_exceptions=True)
        for rec in out:
            if isinstance(rec,BaseException):raise rec
            if mode=='probe':
                print('sql',len(rec['sql']),'tools',sum(bool(c['response']['choices'][0]['message'].get('tool_calls')) for c in rec['calls']),'turns',rec['turns'])
                assert any(c['response']['choices'][0]['message'].get('tool_calls') for c in rec['calls'])
    finally:
        release(task)
        await client.close()
asyncio.run(main())
