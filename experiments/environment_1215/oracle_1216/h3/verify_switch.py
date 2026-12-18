from switch import *
from db import MODELS,OLD,make,release,verify
from replay import equal
from verify import commit,fake,sql
import json,asyncio,contextlib,io,gzip,itertools
async def check():
    verify()
    fixed=json.load(gzip.open(B/'fixed.json.gz'))
    def records(h5,enabled):return [t for t in fixed if t['arm']=='0'+enabled+'1'+h5]
    for h5 in ['0','1']:
        task=make('011'+h5)
        try:
            off=records(h5,'0')
            on=records(h5,'1')
            assert len(on)==len(off)==23
            async def trial(i,mask):
                a,b=off[i],on[i]
                async def provider(req,j):
                    left,right=[t['calls'][j]['request'] for t in (a,b)]
                    expect=copy.deepcopy(left)
                    if mask[0]=='1': expect['tools']=right['tools']
                    for k in [0,1]:
                        if mask[k+1]=='1':expect['messages'][k]=right['messages'][k]
                    assert equal(req,expect),(i,mask,h5,j)
                    return a['calls'][j]['response']
                rec=await run(task,a['model'],mask,a['idx'],provider,h5)
                assert rec['correct']==a['correct']==b['correct']
                for key in ['turns','sql','updates','status','context']:
                    assert equal(rec[key],a[key]),(key,i)
                for key in ['h2','h4','h5']:
                    assert rec['trace'][key]==a['trace'][key]
                if mask in ['111','000']:
                    rec.pop('mask')
                    ref=b if mask=='111' else a
                    rec['arm']=ref['arm']
                    assert equal(rec,ref),[k for k in rec if not equal(rec[k],ref.get(k))]
                return rec['turns']
            cnt=[]
            with contextlib.redirect_stdout(io.StringIO()):
                for i in range(len(on)):
                    results=await asyncio.gather(*(trial(i,format(j,'03b')) for j in range(8)),return_exceptions=True)
                    for r in results:
                        if isinstance(r,BaseException):raise r
                    cnt+=results
            print('PASS H5',h5,len(cnt),'paired cases',sum(cnt),'requests',len(on)*2,'full/off exact records')
        finally:release(task)
if __name__=='__main__':asyncio.run(check())
