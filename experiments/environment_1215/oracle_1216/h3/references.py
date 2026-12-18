"""Extra frozen Life-Harness comparisons. Do not reinterpret these as single H3 toggles."""
from switch import *
import gzip,asyncio,contextlib,io,json
from verify import fake,commit,sql
from db import make,release,MODELS
from check_data import dataset,load
from replay import equal
alt_scope=scope.copy()
text=source.replace('assert not t[\'trace\'][\'h2\']','assert arm[0]=="1"')
assert text!=source
exec(compile(text,'<ref_111x>','exec'),alt_scope)
async def reference(task,model,code,idx,provider):
    assert code in ('R1111','R1110')
    token=keys.set('111')
    try:
        r=await alt_scope['episode'](task,model,code[1:],idx,provider)
        r['mask']=code
        return r
    finally:keys.reset(token)
async def check():
    rows=load(HERE/'dev.jsonl')
    for code in ('R1110','R1111'):
        task=make(code[1:]); task.dataset=dataset(rows)
        try:
            for mask in [0,1]:
                upstream.DBBenchHarness=Split if mask else DBBenchHarness
                batch=[]
                for i in range(0,48,8):
                    entry=rows[i]
                    y=entry['entry']['label']
                    with contextlib.redirect_stdout(io.StringIO()):
                        t=await reference(task,MODELS[i//8%2],code,i,fake([sql(entry['oracle']),commit(y)]))
                    assert t['correct'] and t['turns']==2
                    batch.append(t)
                if not mask:base=batch
                else:assert equal(base,batch)
            print('PASS',code,'6/6 references, same as unmodified adapter')
        finally:release(task)
if __name__=='__main__':asyncio.run(check())
