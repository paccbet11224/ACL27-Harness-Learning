"""A self-contained offline view of the two estimands. All toy controls reweight actual rows."""
from pathlib import Path
import json,sys,math
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'h3'))
from paired import *
from validation import choices
k,h=choices(json.loads((root/'choices.json').read_text())['eight'])
z=np.array([load_effects(pd.read_csv(root/f'confirm{r}_all.csv',dtype={'mask':str}),k,h) for r in [1,2,3]]).mean(0)
groups=np.r_[np.arange(96)//16,np.arange(384)//64]
values=[(z[:,groups==i].mean(1)*100).tolist() for i in range(6)]
var=[float(z[:,groups==i].mean(0).var(ddof=1)*10000/80) for i in range(6)]
v=pd.read_csv(root/'holdout_matrix.csv',index_col=0)
data=dict(labels=ops,models=['Qwen2.5-3B','Qwen3-4B','Qwen3-8B','Hermes-3-8B'],arms=plus,x=v.values.tolist(),k=k.tolist(),w=natural.tolist(),z=values,var=var)
tpl=base/'view_template.html'
(base/'oracle.html').write_text(tpl.read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False)))
