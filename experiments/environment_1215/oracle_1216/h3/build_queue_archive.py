"""Generate rolling jobs bounded by semaphore. Only scheduling changes."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'inference_transport.py').read_text()
a=s.index('        for start in range(');b=s.index('    finally:',a)
s=s[:a]+'''        batch=[(i,k) for i in ids for k in masks]
        with contextlib.redirect_stdout(io.StringIO()):
            out=await asyncio.gather(*(one(i,k) for i,k in batch),return_exceptions=True)
        for rec in out:
            if isinstance(rec,BaseException):raise rec
            if mode=='probe':
                print('sql',len(rec['sql']),'tools',sum(bool(c['response']['choices'][0]['message'].get('tool_calls')) for c in rec['calls']),'turns',rec['turns'])
                assert any(c['response']['choices'][0]['message'].get('tool_calls') for c in rec['calls'])
'''+s[b:]
s=s.replace('mi=int(sys.argv[1])', '''mi=int(sys.argv[1])
MODELS.extend(['Llama-3.2-3B-Instruct','Qwen3-8B'])
if mi==3:
    MODELS[1]=MODELS[3]''')
(p/'inference_queue.py').write_text(s)
