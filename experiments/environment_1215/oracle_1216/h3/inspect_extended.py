from pathlib import Path
import ast,json,sys,gzip,collections,itertools,copy,contextlib,io
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
src=here.parents[2]/'pilot_1214/vendor/external_audit/DBBench/src/server/tasks/dbbench/result_processor.py'
node=next(s for s in ast.parse(src.read_text()).body if isinstance(s,ast.ClassDef) and s.name=='DBResultProcessor')
scope={'Database':object,'eval':ast.literal_eval}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),scope)
judge=scope['DBResultProcessor']
def unbox(s):
    if isinstance(s,str) and s.strip().startswith('(') and s.strip().endswith(')'):
        try:
            x=ast.literal_eval(s)
            if isinstance(x,tuple) and len(x)==1 and isinstance(x[0],(int,float,str)):return str(x[0])
        except (SyntaxError,ValueError):pass
    return s
def submission(t):
    if t['status']!='completed':return None
    action=t['calls'][-1]['response']['choices'][0]['message']
    for fix in t['trace']['h2']:
        if fix['turn']==t['turns']:action=fix['after']
    calls=action.get('tool_calls') or []
    for tc in calls:
        fn=tc['function']
        if fn['name']=='commit_final_answer':
            try:return json.loads(fn['arguments'])['answers']
            except Exception:continue
def inspect(p,data):
    r=json.load(gzip.open(p));idx=r['idx'];mask=r['mask']
    assert p.name==f'{idx}_{mask}.json.gz' and p.parent.name==r['model']
    ref=mask.startswith('R')
    bits='111' if ref else mask
    overflow=r['status']=='context exceeded'
    if not overflow:assert len(r['calls'])==r['turns'] and len(r['trace']['h3'])==bits.count('1')
    if not overflow:assert (ref or not r['trace']['h2']) and len(r['trace']['h5'])<=int(mask[-1] if ref else '1')
    assert r['updates']==[q for q in r['sql'] if overflow or q[0]<r['turns']],(p,'H4 update')
    inp=r['calls'][0]['request']
    ans=data[idx]
    question=inp['messages'][1]['content']
    assert question.endswith('Question: '+ans['description']+'\n')
    assert ('[SCHEMA HINT]' in question)==(bits[2]=='1')
    assert ('This database is MySQL.' in inp['messages'][0]['content'])==(bits[1]=='1')
    assert r['status'] in ('completed','task limit reached','context exceeded')
    xs=[c['response']['choices'][0] for c in r['calls']]
    native=sum(bool(c['message'].get('tool_calls')) for c in xs)
    y=r['correct']
    submitted=submission(r)
    normalized=y
    if isinstance(submitted,list) and ans['type'][0] not in ('INSERT','UPDATE','DELETE'):
        with contextlib.redirect_stdout(io.StringIO()):
            raw=judge.compare_results(submitted,ans['label'],ans['type'][0])
            assert raw==bool(y),(p,submitted,y)
            normalized=int(judge.compare_results(list(map(unbox,submitted)),ans['label'],ans['type'][0]))
    return dict(model=r['model'],idx=idx,mask=mask,y=y,normalized=normalized,h2=len(r.get('trace',{}).get('h2',[])),rechecked=int(isinstance(submitted,list)),turns=r['turns'],sql=len(r['sql']),native=native,clip=sum(c['finish_reason']=='length' for c in xs),overflow=int(overflow),limit=int(r['turns']==15 and r['status']!='completed'),submitted=int(submitted is not None),prompt=r['prompt'],completion=r['completion'],elapsed=round(r['elapsed'],3)),inp
def analyze(folder,phase,ids,masks):
    data=[json.loads(l) for l in (here.parent.parent/'stage8b/standard.jsonl').read_text().splitlines()] if phase=='old' else [json.loads(l)['entry'] for l in (here/'dev.jsonl').read_text().splitlines()]
    rows=[];ins={}
    for p in sorted((folder/phase).glob('*/*.json.gz')):
        if p.name.split('_')[-1].split('.')[0] not in masks:continue
        if p.parent.name not in allowed:continue
        if 'pilot' in sys.argv and int(p.name.split('_')[0]) not in ids:continue
        if 'dev' in sys.argv and p.parent.name=='Llama-3.2-3B-Instruct':continue
        row,inp=inspect(p,data)
        rows.append(row)
        ins[row['model'],row['idx'],row['mask']]=inp
    df=pd.DataFrame(rows)
    assert len(df)==len(ins)
    expected=set(itertools.product(sorted(df.model.unique()),ids,masks))
    print(phase,'n',len(df),'missing',len(expected-set(ins)))
    for (m,i,k),item in ins.items():
        for l in masks:
            if (m,i,l) not in ins or l==k:continue
            if k.startswith('R') or l.startswith('R'):
                if sorted([k,l])==['111','R1111']:assert item==ins[m,i,l]
                continue
            x,y=[copy.deepcopy(t) for t in [item,ins[m,i,l]]]
            for j in range(3):
                if k[j]==l[j]:continue
                if not j:assert x.pop('tools')!=y.pop('tools')
                else:
                    assert x['messages'][j-1].pop('content')!=y['messages'][j-1].pop('content')
            assert x==y,(m,i,k,l)
    df.to_csv(here/(phase+'.csv'),index=False)
    print(df.groupby(['model','mask'])[['y','normalized','turns','sql','native','clip','overflow','limit','submitted','completion']].sum().to_string())
    if expected==set(ins):
        for metric in ['y','normalized']:
            v=df.groupby(['model','mask'])[metric].mean().unstack()
            print(metric,'best personal, shared, gap',np.round(np.array([v.max(axis=1).mean(),v.mean().max(),v.max(axis=1).mean()-v.mean().max()])*100,3))
    return df
if __name__=='__main__':
    phase=sys.argv[1]
    ids=[0,17,34,51,68,76,85,92,100,200,2,103] if phase=='old' else range(0,48,8 if phase=='pilot' else 1)
    masks=['100','101'] if phase=='old' else ['000','100','001','101','011','111']
    allowed=['Qwen2.5-3B-Instruct','Qwen3-4B']
    if phase!='old':allowed.extend(['Llama-3.2-3B-Instruct','Qwen3-8B','Hermes-3-Llama-3.1-8B'])
    if 'refs' in sys.argv:masks+=['R1110','R1111']
    analyze(here/'runs/msq4cuda','old' if phase=='old' else 'dev',ids,masks)
