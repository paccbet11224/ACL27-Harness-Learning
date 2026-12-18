from db import *
from openai import AsyncOpenAI
import time,gzip
from collections import Counter
model=MODELS[int(sys.argv[1])]
phase=sys.argv[2]
dirpath=ROOT/'runs'/model
dirpath.mkdir(exist_ok=True,parents=True)
async def main():
    verify()
    cl=AsyncOpenAI(api_key='local',base_url='http://127.0.0.1:18316/v1',max_retries=1,timeout=150)
    assert (await cl.models.list()).data[0].id==model
    async def provider(req,n):
        result=await cl.chat.completions.create(**req)
        return result.model_dump(exclude_none=True)
    if phase=='smoke': ids=[i for i,k in OLD[:10]];arms=['0011','0111','0010','0110']
    elif phase=='main': ids=[i for i,k in OLD[10:]];arms=['0011','0111']
    elif phase=='remaining': ids=[i for i,k in OLD[10:]];arms=['0111']
    elif phase=='control': ids=[i for i,k in OLD[10:]];arms=['0010','0110']
    else: raise ValueError(phase)
    sem=asyncio.Semaphore(8)
    for arm in arms:
        task=make(arm)
        async def one(i):
            async with sem:
                p=dirpath/f'{i}_{arm}.json.gz'
                if p.exists():return json.load(gzip.open(p))
                rec=await episode(task,model,arm,i,provider)
                with gzip.open(str(p)+'.part','wt',encoding='utf-8') as f:json.dump(rec,f,ensure_ascii=False)
                os.replace(str(p)+'.part',p)
                return rec
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rows=await asyncio.gather(*(one(i) for i in ids),return_exceptions=True)
            for r in rows:
                if isinstance(r,BaseException):raise r
            print(time.strftime('%H:%M:%S'),model,phase,arm,'wins',sum(t['correct'] for t in rows),'of',len(rows),'turns',sum(t['turns'] for t in rows),'H5',sum(bool(t['trace']['h5']) for t in rows),'H4 updates',sum(len(t['updates']) for t in rows),flush=True)
        finally:release(task)
    await cl.close()
asyncio.run(main())
