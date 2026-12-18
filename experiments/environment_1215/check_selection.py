"""Offline audit of existing runs only. No model requests."""
from collections import Counter
from pathlib import Path
import json
from statistics import mean

root = Path(__file__).resolve().parent.parent
games = json.loads((root/'pilot_1214/vendor/profile1214/data/alfworld/new_std.json').read_text())
items = [(k, f) for k, files in games.items() for f in files]
def scene(i):
    return items[i][1].split('/')[2].split('-')[-1]
def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

arms = [format(n, '04b') for n in range(16)]
on = [a for a in arms if a[2] == '1']
models = ['Qwen2.5-3B-Instruct','Qwen3-8B','Qwen3-14B-AWQ']
print('new_std',len(items),Counter(scene(i) for i in range(len(items))))
scores = {}
goals = {}
for m in models:
    rows = records(root/f'profile_1214/alfout/alf_{m}.jsonl')
    d = {(r['arm'].removeprefix('C_'),r['idx']):r for r in rows}
    ids = sorted({r['idx'] for r in rows})
    assert len(rows) == len(d) == 320 and len(ids) == 20
    for r in rows:
        i = r['idx']
        assert r['model'] == m and (r['kind'],r['game']) == items[i]
        assert goals.setdefault(i,r['goal_hash']) == r['goal_hash']
    assert set(ids) == set(goals)
    def wins(a, subset=ids):
        return sum(d[a,i]['success'] for i in subset)
    scores[m] = {a:wins(a)/len(ids) for a in arms}
    print(m, 'wins/20', {a:wins(a) for a in arms})
    print('H4 on, items varying in success',sum(len({d[a,i]['success'] for a in on}) > 1 for i in ids))
    print('zero native calls by (scene,H3)',Counter((scene(i),a[1]) for (a,i),r in d.items() if r['tool_calls']==0))
    print('Full zero-call IDs', [i for i in ids if not d['1111',i]['tool_calls']])
    print('Full vs H3 off, excluding scene 308 for sensitivity only', [wins(a,[i for i in ids if scene(i)!='308']) for a in ('1111','1011')])
    print('H2 paired gains and losses with H4 alone',Counter(d['1010',i]['success']-d['0010',i]['success'] for i in ids))
for panel in [models[:2],models]:
    pooled = {a:mean(scores[m][a] for m in panel) for a in arms}
    individual = mean(max(scores[m].values()) for m in panel)
    print(panel, 'best shared',max(pooled,key=pooled.get),'gap (pp)',round(100*(individual-max(pooled.values())),3))
pilot = {r['idx'] for r in records(root/'pilot_1214/out/alf_Qwen3-8B.jsonl')}
queue = json.loads((root/'qualification_1215/alf.json').read_text())
assert not pilot.intersection(goals) and len(pilot)==20
assert sorted([*pilot,*goals,*[r['idx'] for r in queue]]) == list(range(len(items)))
print('separate legacy allocations',len(goals),len(pilot),Counter(r['split'] for r in queue))
print('Profile diagnostic IDs by scene', {s:[i for i in ids if scene(i)==s] for s in sorted(set(map(scene,ids)))})
