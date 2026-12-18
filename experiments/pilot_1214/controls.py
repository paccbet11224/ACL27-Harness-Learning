from analyze import *
main=panel('db')
pairs=[]
for m in models[1:3]:
    native=pd.DataFrame(map(json.loads,(root/'out'/f'native_db_{m}.jsonl').open()))
    assert len(native)==20 and native.idx.nunique()==10 and set(native.arm)=={'0000','1111'}
    assert native.kind.nunique()==10 and native.model.eq(m).all()
    p=native.merge(main[main.model==m],on=['model','arm','idx','kind','goal_hash'],validate='one_to_one',suffixes=('_native','_text'))
    assert len(p)==20
    for x in ['native','text']:p['ncalls_'+x]=p['calls_'+x].apply(len)
    pairs.append(p)
p=pd.concat(pairs)
cols=['model','arm','idx','kind']+[x+'_'+y for x in ['score','steps','status','ncalls','prompt_tokens','completion_tokens'] for y in ['native','text']]
p[cols].to_csv('db_control.csv',index=False)
print(p.groupby(['model','arm'])[['score_native','score_text','steps_native','steps_text']].mean().to_string())
