from db import *
import gzip,re
# Replaying on fresh databases changes their UUID in SQL error messages.
# Map the one fresh UUID back to the original. The recorded response may quote
# the original error verbatim (3B 3_0010). Such text is retained unchanged.
uid=re.compile(r"dbbench_[0-9a-f]{8}_[0-9a-f]{4}_[0-9a-f]{4}_[0-9a-f]{4}_[0-9a-f]{12}\b")
def equal(x,y):
    if x==y:return True
    def encode(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False)
    u,v=map(encode,(x,y))
    a,b=map(lambda t:set(uid.findall(t)),(u,v))
    return len(b)==len(a-b)==1 and u.replace(next(iter(a-b)),next(iter(b)))==v

async def replay(files):
    verify()
    sem=asyncio.Semaphore(4)
    for arm in ('0011','0111','0010','0110'):
        rows=[p for p in files if p.name.endswith(arm+'.json.gz')]
        task=make(arm)
        async def one(p):
            async with sem:
                old=json.load(gzip.open(p))
                async def provider(req,j):
                    assert equal(req,old['calls'][j]['request']),(p,j)
                    return old['calls'][j]['response']
                new=await episode(task,old['model'],arm,old['idx'],provider)
                if not equal(new,old):
                    raise ValueError((p,[k for k in old if old[k]!=new.get(k)]))
                return int(new!=old)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                diffs=await asyncio.gather(*(one(p) for p in rows),return_exceptions=True)
            for diff in diffs:
                if isinstance(diff,BaseException): raise diff
        finally:release(task)
        print('matched',arm,len(rows),'UUID-only differences',sum(diffs))
if __name__=='__main__':
    files=sorted((ROOT/sys.argv[1]).glob('*/*.json.gz'))
    assert files
    asyncio.run(replay(files))
