"""Run under harness_pilot on the legacy machine. Export metadata, never the solutions."""
import json, hashlib, csv, gzip, sys, re, collections
from pathlib import Path
base = Path('profile1214/data/alfworld')
std = [e for v in json.loads((base/'new_std.json').read_text()).values() for e in v]
assert len(std)==109
listed={}
for name in ['new_std','dev','standard','train_valid']:
    txt=(base/(name+'.json')).read_text()
    listed[name] = set(re.findall('json_2.1.1/[^"]+?game.tw-pddl',txt))
used=collections.defaultdict(set)
qual=Path('qualification1215')
for p in sorted((qual/'out').glob('*.jsonl.gz')):
    b=p.name.split('_')[0]
    if b not in ('alf','db'):continue
    with gzip.open(p,'rt') as f:
        for l in f:
            r=json.loads(l)
            used[b,r['split']].add(r['idx'])
print({str(k):sorted(v) for k,v in used.items()},file=sys.stderr)
for name in ('alf','db'):
    rows=json.loads((qual/(name+'.json')).read_text())
    print(name,collections.Counter(r['split'] for r in rows),file=sys.stderr)
    print(name,'blind used',sum(r['split']=='blind' and any(r['idx'] in v for (b,s),v in used.items() if b==name) for r in rows),file=sys.stderr)
w=csv.writer(sys.stdout)
w.writerow('path split template scene instance kind solvable high low pddl bytes life_idx roles q_used'.split())
for p in sorted((base/'json_2.1.1').glob('*/*/*/game.tw-pddl')):
    path=str(p.relative_to(base))
    _,sp,tmpl,inst,_=path.split('/')
    j=json.loads(p.read_bytes())
    d=json.loads(p.with_name('traj_data.json').read_bytes())
    digest=lambda b:hashlib.sha256(b).hexdigest()
    scene=int(d['scene']['scene_num'])
    assert str(scene)==tmpl.split('-')[-1]
    strip=re.sub(r'\(problem [^)]*\)','(problem)',j['pddl_problem'])
    i=std.index(path) if path in std else ''
    w.writerow([path,sp,tmpl.rsplit('-',1)[0],scene,inst,d['task_type'],j.get('solvable'),len(d['plan']['high_pddl']),len(d['plan']['low_actions']),digest(strip.encode()),digest(p.read_bytes()),i,'|'.join(k for k,v in listed.items() if path in v),'|'.join(s for (b,s),v in used.items() if b=='alf' and i in v)])
