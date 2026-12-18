"""Subdivide balanced dev batches. Each title and all its configurations stay together."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
src=(root/'expanded.py').read_text()
assert hashlib.sha256(src.encode()).hexdigest()=='41b96dac01d6a3a15279e67971dac55fd8fd73526c499f4d0d84953008a1e4f6'
src=src.replace("if ref:masks=[ref]", """if ref:masks=[ref]
assert mode=='dev' and mi==0
part=int(os.environ['PART'])
assert part in (0,1)
ids=[j for j in ids if j%8 and (j%8+j//8)%2==part]
assert len(ids)==21""")
(root/'subdev.py').write_text(src)
execfile=(root/'execute.sh').read_text().replace('expanded.py','subdev.py').replace('gpu$mi.$phase','gpu$mi.$phase.$PART')
(root/'subdev.sh').write_text(execfile)
p={j for j in range(0,48,8)}
for part in [0,1]:
    ids=list(range(48))
    exec(src[src.index('ids=[j for j in ids'):src.index('class Exceeded')])
    assert not p.intersection(ids);p.update(ids)
    print(part,ids)
assert p==set(range(48))
