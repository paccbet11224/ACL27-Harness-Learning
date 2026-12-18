"""Read-only comparisons of pinned upstream archives. No upstream code is imported."""
import csv,hashlib,json,sys,tarfile,io,zipfile,re
from pathlib import Path
from collections import Counter

here=Path(__file__).resolve().parent
src=Path(sys.argv[1])
a=json.loads((src/'agent.json').read_bytes())
l=json.loads((src/'lh.json').read_bytes())
assert a['sha']=='8f5b3fe5d8a32f9b59d20370823bef2a2c86928c' and not a['truncated']
assert l['sha']=='4844bbb09e78e3d4c86eeb44309e6d61a31881fa' and not l['truncated']
def blob(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def blobs(tree):
    return {e['path']:e['sha'] for e in tree['tree'] if e['type']=='blob'}
A,L=blobs(a),blobs(l)
for name in 'alfworld_run.py workflow.py reasoning_modules.py planning_modules.py module_map.py base_config.yaml run.sh memory_modules.py utils.py'.split():
    assert blob((src/name).read_bytes())==A['tasks/alfworld/'+name]
print('AgentSquare',a['sha'],'verified 9 source files')
index='AgentBench/data/alfworld/new_std.json'
data=(here.parent/'reference/repo'/index).read_bytes()
assert L[index]==blob(data)
paths=[p for v in json.loads(data).values() for p in v]
assert len(set(paths))==len(paths)==109
print('Life-Harness',l['sha'],'verified index')
search=re.compile(rb'agent[ _-]?square|sf[ _-]?tot\b|selfreflectivetot',re.I)
hits=[]
seen=set()
with tarfile.open(src/'all.tar.gz','r|gz') as archive:
    for member in archive:
        if not member.isfile(): continue
        name=member.name.split('/',1)[-1]
        raw=archive.extractfile(member).read()
        assert blob(raw)==L[name],name
        seen.add(name)
        if search.search(raw): hits.append(name)
        if name=='AgentBench/data/alfworld/json_2.1.1_tw-pddl.zip':
            with zipfile.ZipFile(io.BytesIO(raw)) as games:
                names=games.namelist()
                print('sample zip path',names[0])
                result=[]
                for idx,p in enumerate(paths):
                    match=[k for k in names if k.endswith(p) or k.endswith('/'.join(p.split('/')[1:]))]
                    assert len(match)==1, (idx,match)
                    lh=blob(games.read(match[0]))
                    ag=A['tasks/alfworld/'+p]
                    result.append([idx,p,lh,ag,int(lh==ag)])
print('read',len(seen),'files, not scanned',sorted(L.keys()-seen)[:12],'matches',hits)
print('game byte identity',Counter(r[-1] for r in result))
with (here/'games.csv').open('w') as out:
    w=csv.writer(out);w.writerow(['idx','path','life_git_blob','agentsquare_git_blob','identical']);w.writerows(result)
