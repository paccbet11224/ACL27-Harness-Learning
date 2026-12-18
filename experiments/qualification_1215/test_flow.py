"""Test decisions on in-memory fixtures only. Never touch experiment outputs."""
from tempfile import TemporaryDirectory
import qualify as q
from design import *
import numpy as np
def fixture(positive):
    def fake(split):
        for b in q.benches:
            for j,m in enumerate(models):
                for a in arms:
                    threshold=5
                    if positive:
                        threshold+=sum((1 if (j+i)%2 else -1)*int(bit)*3 for i,bit in enumerate(a))
                        if a==flip(zero,j):threshold=19
                    for pos,i in enumerate(q.idxs(b,split,20 if split=='dev' else (48 if b=='alf' else 100) if positive else 20)):
                        row=dict(model=m,bench=b,idx=i,arm=a,success=int(pos%20<threshold),steps=1,pt=4,ct=1,backend='fixture',failed_steps=0,parsed_steps=1,caps=0)
                        yield {**row,**{'fire_'+n:0 for n in names}}
    with TemporaryDirectory() as tmp:
        q.P=Path(tmp)
        for b in q.benches:(q.P/f'{b}.json').write_bytes((P/f'{b}.json').read_bytes())
        q.read=fake
        q.screen();q.freeze();q.evaluate()
        result=list(q.csv.DictReader((q.P/'summary.csv').open()))
        assert all((r['passed']=='True')==positive for r in result)
fixture(False)
fixture(True)
print('PASS: negative and positive synthetic controls')
