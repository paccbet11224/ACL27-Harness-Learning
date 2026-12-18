import glob, json, os
total=0
for p in sorted(glob.glob('out/*.jsonl')):
    if 'smoke' in p or 'native' in p:continue
    rows=list(map(json.loads,open(p)));n=len(rows)
    print(p[4:-6],n,'ok',sum(x['success'] for x in rows),'context',sum(x['context_hits'] for x in rows),'seconds',round(sum(x['seconds'] for x in rows)/max(1,n),1))
    total+=n
print(total,'/ 1920')
