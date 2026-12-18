from design import *
import gzip,sys
def read(split):
    seen=set()
    for f in sorted((P/'out').glob('*_'+split+'.jsonl.gz')):
        b=f.name.split('_')[0]
        pool={x['idx']:x for x in json.loads((P/f'{b}.json').read_text()) if x['split']==split}
        for r in map(json.loads,gzip.open(f,'rt')):
            m,a,i=r['model'],r['arm'],r['idx']
            assert a in arms and m in models and r['bench']==b and r['split']==split
            assert f.name==f'{b}_{m}_{split}.jsonl.gz'
            assert all(r[k]==v for k,v in pool[i].items())
            key=(b,m,i,a)
            assert key not in seen,key
            seen.add(key)
            assert r['success'] in [0,1] and r['steps']>0
            log=r.pop('trace')
            assert len(log)==r['steps']
            assert all('result' in x and x['pt']>0 and x['ct']>0 for x in log)
            for k in ['pt','ct']:assert r[k]==sum(x[k] for x in log)
            for n,c,t in zip(names,a,r.pop('fires'),strict=True):
                assert t==sum(n in x['fire'] for x in log) and (c=='1' or t==0)
                r['fire_'+n]=t
            r['failed_steps']=sum(x['failed'] for x in log)
            r['parsed_steps']=sum(x.get('parsed',True) for x in log)
            r['caps']=sum(x['finish']=='length' for x in log) if b=='db' else 0
            yield r
if __name__=='__main__':
    from collections import Counter
    for split in ['smoke','dev','blind']:
        print(split,Counter((x['bench'],x['model']) for x in read(split)))
