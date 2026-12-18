from design import *
assert len(set(arms))==23
for i in range(10):
    for a in [mixed,zero]:
        x,y=pair(a,i)
        assert x[i]=='0' and y[i]=='1' and flip(x,i)==y and x in arms and y in arms
    def check(arm):
        h=[('go',str(n),True) for n in range(7)]
        return render(arm,'grid','target','here','choose',h,10,'turn','rule')
    assert check(flip(zero,i))[1]==[names[i]]
    assert check(flip(zero,i))[0]!=check(zero)[0]
    assert check(full)[1]==names
assert len(models)==6
print('PASS: 10 toggles, 20 matched contrasts, 23 unique arms')
for b in ('grid','db','alf'):
    v=json.loads((P/f'{b}.json').read_text())
    assert len({x['idx'] for x in v})==len(v)
    assert sum(x['split']=='dev' for x in v)==20 and sum(x['split']=='blind' for x in v)>=20
    if b=='grid':assert len({x['layout'] for x in v})==len(v)
    else:
        past={json.loads(line)['idx'] for line in open(P.parent/f'pilot_1214/out/{b}_Qwen3-8B.jsonl')}
        f=P.parent/'profile_1214'/('alfout/alf_Qwen3-8B.jsonl' if b=='alf' else 'raw/results_dbbench/db_Qwen3-8B.jsonl')
        past.update(json.loads(line)['idx' if b=='alf' else 'task_idx'] for line in open(f))
        assert not past.intersection(x['idx'] for x in v)
print('PASS: split, prior ID exclusion and layout checks')
