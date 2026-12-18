"""Descriptive comparisons on the existing SQL panel. Python 3, no dependencies."""
from pathlib import Path
import csv
from statistics import mean
from itertools import combinations
from collections import defaultdict

here = Path(__file__).resolve().parent
data = here.parent / 'environment_1215/oracle_1216/h3'
def read(name):
    with (data / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (here / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()})

core = ['000','100','001','101','011','111']
all_masks = core + ['R1110','R1111']
models = ['Qwen2.5-3B-Instruct','Qwen3-4B','Qwen3-8B','Hermes-3-Llama-3.1-8B']
edges = [(a,b,'TSC'[next(i for i in range(3) if a[i]!=b[i])])
         for a,b in combinations(core,2) if sum(x!=y for x,y in zip(a,b))==1]
assert len(edges)==7 and all(a<b for a,b,_ in edges)
def panel(name,n):
    vals=defaultdict(dict)
    for r in read(name):
        k=r['model'],r['mask']
        assert r['idx'] not in vals[k]
        vals[k][r['idx']]=int(r['y'])
    assert len(vals)==32 and all(len(x)==n for x in vals.values())
    return vals

dev=panel('dev.csv',48)
runs=[panel(f'confirm{i}.csv',96) for i in [1,2,3]]
def rate(p,k):return 100*mean(p[k].values())
D={k:rate(dev,k) for k in dev}
H={k:mean(rate(p,k) for p in runs) for k in dev}
for r in read('holdout_matrix.csv'):
    for a in all_masks:
        assert abs(H[r[''],a]-float(r[a]))<1e-8
out=[]
for a,b,j in edges:
    for m in models:
        def counts(p):
            left,right=p[m,a],p[m,b]
            assert left.keys()==right.keys()
            return (sum(left[i]<right[i] for i in left),sum(left[i]>right[i] for i in left))
        pairs=[counts(p) for p in runs]
        win,loss=map(sum,zip(*pairs))
        assert abs((win-loss)*100/288-(H[m,b]-H[m,a]))<1e-7
        best=max(H[m,a],H[m,b])
        out.append(dict(edge=a+'->'+b,bit=j,model=m,dev_pp=D[m,b]-D[m,a],
                 rep1_pp=rate(runs[0],(m,b))-rate(runs[0],(m,a)),
                 rep2_pp=rate(runs[1],(m,b))-rate(runs[1],(m,a)),
                 rep3_pp=rate(runs[2],(m,b))-rate(runs[2],(m,a)),
                 mean_pp=H[m,b]-H[m,a],wrong_to_right=win,right_to_wrong=loss,
                 gap_to_best6_pp=max(H[m,h] for h in core)-best,
                 gap_to_best8_pp=max(H[m,h] for h in all_masks)-best))
write('edges.csv',out)
# Only j can vary per model. Everything else is shared. Choose background and
# per-model options on dev only. Break all ties by the order of core above.
def shared(s,h):return mean(s[m,h] for m in models)
def split(s,a,b):return mean(max(s[m,a],s[m,b]) for m in models)
sd=max(core,key=lambda h:shared(D,h))
sh=max(core,key=lambda h:shared(H,h))
print('Best shared dev -> test',sd,shared(H,sd),'best shared test',sh,shared(H,sh))
print('Top six oracle',mean(max(H[m,h] for h in core) for m in models))
rows=[]
for j in 'TSC':
    opts=[(a,b) for a,b,x in edges if x==j]
    a,b=max(opts,key=lambda t:split(D,*t))
    policy={m:max([a,b],key=lambda h:D[m,h]) for m in models}
    acc=mean(H[m,policy[m]] for m in models)
    c,d=max(opts,key=lambda t:split(H,*t))
    oracle=split(H,c,d)
    rows.append(dict(bit=j,dev_edge=a+'->'+b,dev_choices=' / '.join(policy.values()),
        test_accuracy_pct=acc,delta_vs_dev_shared_pp=acc-shared(H,sd),
        posthoc_edge=c+'->'+d,posthoc_accuracy_pct=oracle,
        delta_vs_test_shared_pp=oracle-shared(H,sh)))
write('one_switch.csv',rows)

# Post hoc trace diagnostics. "Same" requires the same full SQL text(s)
# and raw database outputs in order. Keep missing submissions in totals.
import gzip, json, re
def trace(i,m,h,q):
    path = data / 'runs/msq4cuda' / f'confirm{i}' / m / f'{q}_{h}.json.gz'
    with gzip.open(path) as fp:
        t=json.load(fp)
    assert t['correct']==runs[i-1][m,h][str(q)] and t['idx']==q and t['mask']==h and t['model']==m
    sql=[(s[1],s[2]) for s in t['sql']]
    ans=None
    if t['status']=='completed':
        for tool in (t['calls'][-1]['response']['choices'][0]['message'].get('tool_calls') or []):
            if tool['function']['name']=='commit_final_answer':
                try:ans=json.loads(tool['function']['arguments'])['answers']
                except (KeyError,TypeError,ValueError):continue
                break
    return sql,ans,t['correct']

diag=[]
for a,b in [('001','101'),('101','111'),('100','101')]:
    for m in models:
        for tag,y0 in [('wrong_to_right',0),('right_to_wrong',1)]:
            n=same_all=same_last=both=embedded=0
            for i in (1,2,3):
                for q in range(96):
                    if runs[i-1][m,a][str(q)]!=y0 or runs[i-1][m,b][str(q)]==y0:continue
                    n+=1
                    l,r=[trace(i,m,h,q) for h in (a,b)]
                    if not l[0] or not r[0] or l[0][-1][1]!=r[0][-1][1]:continue
                    same_last+=1
                    if l[0]!=r[0]:continue
                    same_all+=1
                    bad,good=(l[1],r[1]) if y0==0 else (r[1],l[1])
                    if not (isinstance(bad,list) and isinstance(good,list)):continue
                    both+=1
                    if len(bad)==len(good)==1:
                        v,s=str(good[0]).strip(),str(bad[0])
                        if v and len(re.findall(r'[A-Za-z]+',s))>=4 and re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',s):
                            embedded+=1
            diag.append(dict(edge=a+'->'+b,model=m,transition=tag,episodes=n,
                         same_last_output=same_last,same_sql_and_outputs=same_all,
                         also_both_submitted=both,also_answer_inside_prose=embedded))
write('traces.csv',diag)
