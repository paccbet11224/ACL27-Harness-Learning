from pathlib import Path
import gzip,json,re,sys
import pandas as pd
base=Path(__file__).resolve().parent
def repeat(x):
    # repeated window of 16 characters, fraction outside first occurrences
    if len(x)<16:return 0
    return 1-len({x[i:i+16] for i in range(len(x)-15)})/(len(x)-15)
def report(name='dev'):
    rows=[]
    for p in (base/'runs/msq4cuda'/name).glob('*/*.json.gz'):
        r=json.load(gzip.open(p))
        for turn,call in enumerate(r['calls'],1):
            q=call['response']['choices'][0];u=call['response']['usage'];m=q['message']
            full=u['completion_tokens']>=1024
            if not full and q['finish_reason']!='length':continue
            txt=(m.get('content') or '')+json.dumps(m.get('tool_calls',[]),ensure_ascii=False)
            rows.append(dict(model=r['model'],idx=r['idx'],mask=r['mask'],turn=turn,stop=q['finish_reason'],full=int(full),output=u['completion_tokens'],tools=len(m.get('tool_calls') or []),repeated=round(repeat(txt),4),outcome=r['status'],y=r['correct']))
    if not rows:return
    f=pd.DataFrame(rows)
    f.to_csv(base/(name+'_limits.csv'),index=False)
    print(f.groupby(['model','stop','outcome']).agg(n=('full','size'),full=('full','sum'),median16=('repeated','median'),tools=('tools','sum'),won=('y','sum')).round(3))
if __name__=='__main__':report(*sys.argv[1:])
