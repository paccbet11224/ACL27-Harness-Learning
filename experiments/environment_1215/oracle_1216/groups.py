import pandas as pd,json,hashlib,glob,csv,collections
from pathlib import Path
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'alf.csv',keep_default_na=False)
x['life_idx']=pd.to_numeric(x.life_idx,errors='coerce')
old={}
for d,paths in [('historical','profile_1214/alfout/alf_*.jsonl'),('pilot','pilot_1214/out/alf_*.jsonl')]:
    old[d]={json.loads(line)['idx'] for f in p.parents[1].glob(paths) for line in f.read_text().splitlines()}
old['qualification']=set(x[x.q_used!=''].life_idx.astype(int))
old['reference']=set(pd.read_csv(p.parent/'stage7/episodes.csv').idx)
roles=json.load(open(p.parents[1]/'qualification_1215/alf.json'))
old['reserved']={r['idx'] for r in roles if r['split']=='blind'}
print('ALF per source', {k:len(v) for k,v in old.items()})
union=set.union(*(v for k,v in old.items() if k!='reserved'))
print('ALF observed union',len(union),'reserved overlap',len(old['reserved']&union),'reserved scenes',x[x.life_idx.isin(old['reserved'])].scene.nunique())
assert len(x)==5234 and x.pddl.nunique()==len(x) and x.instance.nunique()==len(x)
print('solvability metadata',x.solvable.value_counts().to_dict())
train=x[(x.split=='train')&(x.solvable=='True')].copy()
print('training, scenes',len(train),train.scene.nunique())
eng=pd.read_csv(p/'sample.txt',header=None).iloc[:,0].tolist()
exclude=set(train[train.path.isin(eng)].scene)
train['role']=train.scene.map(lambda k:'engineering' if k in exclude else ('development' if int(hashlib.sha256(('o1216|scene|'+str(k)).encode()).hexdigest(),16)%2 else 'reserve'))
train['key']=train.path.map(lambda v:hashlib.sha256(('o1216|alf|'+v).encode()).hexdigest())
print(train.groupby('role').agg({'scene':'nunique','template':'nunique','pddl':'size'}))
print(train.groupby(['kind','role']).size().unstack().to_string())
print('role assignment uses scene IDs, not template split')
train[['path','kind','high','low','template','scene','role','key']].to_csv(p/'alf_groups.csv',index=False)
for a in ['development','reserve']:
    z=train[train.role==a]
    print(a,'scenes overlapping valid_unseen',len(set(z.scene)&set(x[x.split=='valid_unseen'].scene)))
dev=train[train.role=='development'];reserve=train[train.role=='reserve']
print('both scene and template new',sum(~reserve.template.isin(dev.template)),reserve[~reserve.template.isin(dev.template)].scene.nunique())
j=pd.DataFrame([json.loads(l[6:]) for l in open(p/'expert.log')])
assert len(j)==18 and j.reproduced.all()
print(j.groupby(j.path.str.split('/').str[1])[['won','won50','reproduced']].sum())
