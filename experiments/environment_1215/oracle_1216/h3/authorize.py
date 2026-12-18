from pathlib import Path
import pandas as pd, numpy as np,sys
k=int(sys.argv[1])
model=['Qwen2.5-3B-Instruct','Qwen3-4B','Llama-3.2-3B-Instruct','Qwen3-8B','Hermes-3-Llama-3.1-8B'][k]
v=pd.read_csv('dev.csv',dtype={'mask':str})
v=v[v.model==model]
assert set(v.idx)==set(range(0,48,8))
assert len(v)==48 and v.groupby('idx')['mask'].nunique().min()==8
assert (v.rechecked==v.submitted).all()
assert not ((v.y>0)&(v.submitted==0)).any()
assert (v.native>0).any()
print(model,len(v),'episodes. Native, SQL, rechecked, overflow, turn limit, clipped calls, total prompt, output, episode-seconds')
print(v[['native','sql','submitted','overflow','limit','clip','prompt','completion','elapsed']].sum().round().astype(int).values.tolist())
print('elapsed projection based on 8 concurrent slots, 42 extra tasks, without database startup (min)',round(v.elapsed.sum()/8*7/60,1))
