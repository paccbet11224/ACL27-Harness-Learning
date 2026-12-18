from db import *
import gzip
from collections import Counter
def fake(commands):
    async def provider(req,j):
        name,arg=commands[j]
        msg=dict(role='assistant',content='')
        if name=='text': msg['content']=arg
        else:
            msg['tool_calls']=[dict(id=f'mock_{j}',type='function',function=dict(name=name,arguments=json.dumps(arg)))]
        return dict(id=f'fixed{j}',model=req['model'],created=1,object='chat.completion',choices=[dict(index=0,message=msg,finish_reason='stop')])
    return provider
def sql(q):return ('execute_sql',dict(query=q))
def commit(a):return ('commit_final_answer',dict(answers=a))
async def main():
    verify()
    rows=list(map(json.loads,DATA.read_text().splitlines()))
    cases=[]
    for i,kind in OLD[:10]:
        r=rows[i]
        if i in [100,200]:
            cases.append((i,[sql(r['label'][0]),commit(['done'])],1))
            cases.append((i,[sql('SELECT 1'),commit(['done'])],0))
        else:
            cases.append((i,[sql('SELECT 1'),commit(r['label'])],1))
            cases.append((i,[sql('SELECT 1'),commit(['unrelated result'])],0))
    cases+=[(0,[('text','no tool'),sql('SELECT nonexistentColumn'),sql('SELECT 1'),commit(rows[0]['label'])],1)]
    cases+=[(0,[('text','no tool')]*15,0)]
    cases+=[(0,[sql("SELECT 'MySQL'"),commit(rows[0]['label'])],1)]
    out=[]
    for arm in ('0010','0110','0011','0111'):
        task=make(arm)
        try:
            for i,cmd,y in cases:
                with contextlib.redirect_stdout(io.StringIO()):
                    t=await episode(task,MODELS[(len(out)%len(cases))%2],arm,i,fake(cmd))
                assert t['correct']==y and t['turns']==len(cmd),(i,arm,t['status'],t['correct'],y)
                assert t['trace']['h5'] or arm[3]=='0'
                assert t['updates']==[s for s in t['sql'] if s[0]<len(cmd)],(i,t['updates'],t['sql'])
                if len(cmd)==4:assert '1054' in t['sql'][0][2]
                out.append(t)
        finally:release(task)
        print(arm,len(cases),'verified',flush=True)
    for group in zip(*(out[i:i+len(cases)] for i in range(0,len(out),len(cases)))):
        a,b,c,d=group
        for t in group:
            assert (t['sql'],t['updates'],t['trace']['h4'])==(a['sql'],a['updates'],a['trace']['h4'])
        for reqs in zip(*(t['calls'] for t in group)):
            u,v,w,x=[r['request'] for r in reqs]
            assert u['tools']==w['tools']==TOOLS and v['tools']==x['tools']!=TOOLS
            us,vs,ws,xs=[r['messages'] for r in (u,v,w,x)]
            assert us[1:]==ws[1:] and vs[1:]==xs[1:] and us[2:]==vs[2:]
            assert us[1]!=vs[1] and us[1]['content'].split('Question:')[-1]==vs[1]['content'].split('Question:')[-1]
            base,aug,cold,both=[r[0]['content'] for r in (us,vs,ws,xs)]
            assert aug.startswith(base) and aug!=base and cold.startswith(base) and cold!=base and both==aug+cold[len(base):]
    with gzip.open(ROOT/'fixed.json.gz','wt') as f:json.dump(out,f)
    print('PASS',len(out),'episodes',sum(t['turns'] for t in out),'turns',sum(len(t['updates']) for t in out),'H4 updates',Counter(t['status'] for t in out))
if __name__=="__main__":asyncio.run(main())
