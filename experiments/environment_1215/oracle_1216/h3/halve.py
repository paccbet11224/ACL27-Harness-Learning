"""Partition only unscheduled final repetition, part 0. No change to any records."""
from pathlib import Path
from hashlib import sha256
d=Path(__file__).parent
s=(d/'locked.py').read_text()
assert sha256(s.encode()).hexdigest()+'  locked.py' in (d/'runtime.sha256').read_text().splitlines()
line='        random.Random(12160+rep).shuffle(batch)'
assert s.count(line)==1
s=s.replace(line,line+"""
        assert mi==0 and rep==3 and shard=='0'
        side=int(os.environ['SIDE'])
        batch=[(i,k) for i,k in batch if (i//2)%2==side]
        assert len(batch)==24*len(masks)""")
(d/'half.py').write_text(s)
orig={i for i in range(96) if (i+i//16+3)%2==0}
side0={i for i in orig if (i//2)%2==0}
side1=orig-side0
for a in [side0,side1]:assert all(sum(i//16==k for i in a)==4 for k in range(6))
print(len(side0),len(side1),sorted(side1))
