"""Derive held-out data validation and runner from exact development code."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
def check(p):
    src=(root/p).read_text()
    assert hashlib.sha256(src.encode()).hexdigest()+'  '+p in (root/'extended.sha256').read_text().splitlines()
    return src
s=check('check_data.py').replace("'candidates.jsonl'","'confirmation_pool.jsonl'").replace("'eligibility.json'","'holdout_eligibility.json'").replace("'dev.jsonl'","'confirm.jsonl'")
s=s.replace('len(ok)>=8','len(ok)>=16').replace('take+=ok[:8]','take+=ok[:16]')
(root/'confirm_check.py').write_text(s)
s=check('expanded.py')
s=s[:s.index('mode=sys.argv[2]')]+"""rep=int(sys.argv[2])
assert rep in (1,2,3) and mi in (0,1,3,4)
mode='dev'
ref=os.environ.get('REFERENCE','')
assert ref in ('','R1110','R1111')
destination=HERE/'runs'/os.environ['ENGINE']/('confirm'+str(rep))/model
destination.mkdir(parents=True,exist_ok=True)
ids=list(range(96))
shard=os.environ.get('PART','all')
if shard!='all':
    assert shard in ('0','1') and mi==0
    ids=[i for i in ids if (i+i//16+rep)%2==int(shard)]
    assert len(ids)==48
masks=['000','100','001','101','011','111']
"""+s[s.index('if ref:masks=[ref]'):]
s=s.replace("HERE/'dev.jsonl'","HERE/'confirm.jsonl'").replace("batch=[(i,k) for i in ids for k in masks]","""batch=[(i,k) for i in ids for k in masks]
        import random
        random.Random(12160+rep).shuffle(batch)""")
(root/'confirm.py').write_text(s)
