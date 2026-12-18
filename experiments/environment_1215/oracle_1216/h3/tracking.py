"""Read-only progress. No evaluation fields accessed."""
import time,sys
from pathlib import Path
def track():
    for _ in range(int(sys.argv[1])):
        folders=[Path('runs/msq4cuda/confirm'+str(rep))/'Qwen2.5-3B-Instruct' for rep in (1,2,3)]
        done=[len(list(f.glob('*.json.gz'))) for f in folders]
        faults=sum(len(list(f.glob('*.fault.gz'))) for f in folders)
        jobs=[q.read_text().strip().splitlines() for q in [Path('transition.log'),Path('half.1.6846.log')]]
        step=' '.join(z[-1] if z else 'active' for z in jobs)
        print(time.strftime('%H:%M:%S'),13824+sum(done),done,faults,step,flush=True)
        if faults!=285 or 'FAILED' in step or 'FINISH' in step or 'CHECK' in step or 'Error' in step or done==[768]*3:return
        time.sleep(60)
track()
