"""Post hoc one-column result match. Kept separate from the official answer score."""
from inspect_extended import *
from decimal import Decimal
from analysis import matrix,gap
from pathlib import Path
s=(here/'check_data.py').read_text()
exec(s[s.index('def result('):s.index('def same(')].replace('return [x[0] for x in node(ast.parse(raw,mode=\'eval\').body)]',"""v=node(ast.parse(raw,mode='eval').body)
    if not (isinstance(v,list) and v and all(isinstance(t,list) and len(t)==1 and type(t[0]) in (str,int,float) for t in v)):raise ValueError()
    return [str(t[0]) for t in v]"""))
def hit(call,entry):
    try:
        v=result(call[2])
        with contextlib.redirect_stdout(io.StringIO()):return int(judge.compare_results(v,entry['label'],'other'))
    except (ValueError,TypeError,IndexError,SyntaxError,ArithmeticError,RecursionError):return 0
def apply(task,directory,df):
    rows=[]
    for row in df.itertuples():
        p=directory/row.model/f'{row.idx}_{row.mask}.json.gz'
        r=json.load(gzip.open(p))
        flags=[hit(q,task[row.idx]) for q in r['sql']]
        last=flags[-1] if flags else 0
        rows.append(dict(model=row.model,idx=row.idx,mask=row.mask,y=row.y,last=last,any_hit=max(flags,default=0),both=row.y*last,lost=last*(1-row.y),without=row.y*(1-last)))
    return pd.DataFrame(rows)
if __name__=='__main__':
    assert result("[(Decimal('44'),)]")==['44.0']
    t=pd.read_csv(here/'dev.csv',dtype={'mask':str})
    a=apply([json.loads(l)['entry'] for l in (here/'dev.jsonl').read_text().splitlines()],here/'runs/msq4cuda/dev',t)
    a.to_csv(here/'query_scores.csv',index=False)
    d=a.groupby(['model','mask'])[['y','last','both','lost','without','any_hit']].sum()
    d.to_csv(here/'query_matrix.csv')
    print(d.to_string())
    if len(a)==1536:
        for key in ['y','last','both','any_hit']:
            s=matrix(a,y=key).mean(2)
            print(key,'best shared, best by model, gap',np.round(np.array([s.mean(0).max(),s.max(1).mean(),gap(s)])*100,2))
