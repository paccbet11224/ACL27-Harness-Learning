import json,hashlib,gzip,csv
from collections import Counter
from pathlib import Path
from legacy import pick_stratified_tasks
def read(p):
    return list(map(json.loads,(gzip.open(p,'rt') if str(p).endswith('.gz') else open(p))))
std=read('standard.jsonl')
dev=read('dev.jsonl')
def sig(row):
    return hashlib.sha256(json.dumps(row['table']['table_info'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
hist={i for i,k in pick_stratified_tasks(Path('standard.jsonl'))}
pilot={r['idx'] for r in read('../../pilot_1214/out/db_Qwen3-8B.jsonl')}
q=json.load(open('../../qualification_1215/db.json'))
used={r['idx'] for r in q if r['split']=='dev'}|{q[-1]['idx']}
old=hist|pilot|used
assert len(old)==81
print('historical / pilot / qualification dev+smoke',len(hist),len(pilot),len(used))
print('dev split overlap with standard',len(set(map(sig,dev))&set(map(sig,std))))
seen={sig(std[i]) for i in old}
out=[]
for i,r in enumerate(std):
    if i in old or sig(r) in seen:continue
    out.append(dict(idx=i,kind=r['type'][0],table_hash=sig(r)))
    seen.add(sig(r))
print('remaining after observed use and exact table de-duplication',len(out),Counter(t['kind'] for t in out))
with open('pool.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=out[0])
    writer.writeheader();writer.writerows(out)
# Prior role assignment does not establish execution. Preserve the old blind pool separately.
role={t['idx']:t['split'] for t in q}
print('candidate roles',Counter((role.get(r['idx'],'none'),r['kind']) for r in out))
print('not assigned to earlier blind set',sum(role.get(r['idx'])!='blind' for r in out))
print('never assigned in qualification',sum(r['idx'] not in role for r in out))
