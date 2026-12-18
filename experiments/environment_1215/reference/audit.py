import json,hashlib,glob,gzip,csv
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):return [json.loads(s) for s in p.read_text().splitlines()]
models=['Qwen2.5-3B-Instruct','Qwen3-8B']
ids=[0,10,25,57,71,92]
expected={(m,i,a) for m in models for i in ids for a in ['0000','1111']}
def key(r):return r['model'],r['idx'],r['arm'][-4:]
h=read(root/'history.jsonl')
assert len(h)==24 and {key(r) for r in h}==expected
assert len(set(r['kind'] for r in h))==6 and all(r['success']==int(r['won']) for r in h)
assert len(json.loads((root/'smoke.json').read_text())['reset_step_close'])==6
for line in (root/'official.sha256').read_text().splitlines():
    sha,name=line.split()
    assert sha==hashlib.sha256((root/'repo/AgentBench'/name).read_bytes()).hexdigest()
raw=[r for p in sorted((root.parent.parent/'profile_1214/alfout').glob('alf_Q*.jsonl')) for r in read(p)]
hist={key(r):r for r in raw}
assert len(hist)==len(raw)==960
pairs=[(r,hist[m,i,a[:-1]+'0']) for (m,i,a),r in hist.items() if a[-1]=='1']
assert all(not r['hooks']['h5'] for r,s in pairs)
print('history',len(h),'actions',sum(r['steps_executed'] for r in h))
print('H5 toggle pairs, differing outcomes, differing action lists',len(pairs),sum(r['success']!=s['success'] for r,s in pairs),sum(r['actions']!=s['actions'] for r,s in pairs))
probe=read(root/'probe_h5.jsonl')
assert len(probe)==10 and all(r['h5_same'] for r in probe)
print('H5 fixed output controls',len(probe),sum(r['turns'] for r in probe))
if not (root/'runs.sha256').exists():print('pending fresh generation');raise SystemExit
rep=[r for m in models for r in read(root/'runs'/m/'replay.jsonl')]
assert len(rep)==24 and {key(r) for r in rep}==expected
rows=[]; seen=set()
for r in rep:
    m,i,a=key(r)
    if a=='1111':assert r['h5_same']
    old=hist[m,i,a]
    d=json.load(gzip.open(root/'runs'/m/f'{i}_{a}.json.gz'))
    assert key(d)==(m,i,a) and d['kind']==old['kind']
    assert d['success']==r['success'] and d['status']==r['status']
    assert hashlib.sha256(d['init'].encode()).hexdigest()==old['goal_hash']
    ts=d['turns']
    assert r['turns']==len(ts) and 0<len(ts)<=50
    acts=[]
    for j,t in enumerate(ts,1):
        q=t['request']; res=t['response']
        assert q['model']==res['model']==m and q['temperature']==0 and q['max_tokens']==192 and q['seed']==1214
        if m.startswith('Qwen3'):assert q['chat_template_kwargs']==dict(enable_thinking=False)
        assert res['id'] not in seen
        seen.add(res['id'])
        assert res['usage']['completion_tokens']==len(t['raw']['tokens'])
        if 'env' in t:
            assert t['env']['round']==j
            acts.append(t['env']['action'])
    assert len(acts)==r['actions']
    assert not d['hooks']['h5']
    if a=='0000':assert not d['events'] and not any(d['hooks'].values())
    else:assert sum(e['method']=='h5' for e in d['events'])==1
    rows.append(dict(model=m,idx=i,kind=d['kind'],arm=a,success=d['success'],historical=old['success'],turns=len(ts),old_turns=old['steps'],actions=len(acts),same_actions=int(acts==old['actions']),same_status=int(d['status']==old['status']),**{k:len(v) for k,v in d['hooks'].items()}))
with (root/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('fixed replies',len(rows),'turns',len(seen))
for m in models:
    for a in ('0000','1111'):
        v=[r for r in rows if r['model']==m and r['arm']==a]
        print(m,a,'new vs old, same actions',*[sum(r[k] for r in v) for k in ('success','historical','same_actions')],'outcome differences',[r['idx'] for r in v if r['success']!=r['historical']])
changes=[r for r in rows if r['success']!=r['historical']]
report=['# 第④项 · 新生成轨迹验收','',
    f"24 条轨迹、{len(seen)} 轮固定回复回放通过。12 条 Full 另做 H5 关闭对照，逐轮可观察行为一致。新推理与历史相比，{24-len(changes)}/24 条成败一致。",'',
    '| 模型 | 配置 | 新成功数 | 旧成功数 | 动作序列相同 | 成败变化的题号 |',
    '|---|---|---:|---:|---:|---|']
for m in models:
    for a in ('0000','1111'):
        sub=[r for r in rows if r['model']==m and r['arm']==a]
        diff='、'.join(str(r['idx']) for r in sub if r in changes) or '无'
        report.append(f"| {m} | {'Base' if a=='0000' else 'Full'} | "+' | '.join(f"{sum(r[k] for r in sub)}/6" for k in ['success','historical','same_actions'])+f' | {diff} |')
if (root/'review.md').exists():
    report.extend(['',(root/'review.md').read_text().strip()])
report+=['','[逐题结果](comparison.csv) · [实验设置](README.md)']
(root/'report.md').write_text('\n'.join(report)+'\n')
