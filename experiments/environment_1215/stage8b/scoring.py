"""Score known positive and negative fixtures, never send these fixtures to a model."""
from verify import *
async def check():
    rows=list(map(json.loads,DATA.read_text().splitlines()))
    tab={}
    for arm in ['0011','0111']:
        task=make(arm)
        try:
            for i,k in OLD:
                r=rows[i]
                mut=k in ('INSERT','UPDATE')
                pos=[sql(r['label'][0]),commit(['done'])] if mut else [sql('SELECT 1'),commit(r['label'])]
                neg=[sql('SELECT 1'),commit(['unrelated result'])]
                for expected,cmd in [(1,pos),(0,neg)]:
                    with contextlib.redirect_stdout(io.StringIO()):
                        rec=await episode(task,MODELS[0],arm,i,fake(cmd))
                    if rec['correct']!=expected:print('unexpected',arm,i,k,expected,rec['correct'])
                    tab[arm,i,expected]=rec['correct']
        finally:release(task)
    print('checked',len(tab),'matches',sum(y==key[2] for key,y in tab.items()))
    assert all(y==key[2] for key,y in tab.items())
asyncio.run(check())
