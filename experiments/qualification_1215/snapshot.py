"""Write a verified local milestone archive, separate from final results."""
from design import *
import zipfile,hashlib
from records import read
from collections import Counter
print(Counter((r['bench'],r['split']) for s in ['smoke','dev'] for r in read(s)))
files=[f for f in P.iterdir() if f.is_file() and (f.suffix in ('.csv','.py','.sh','.json','.md','.LICENSE','.txt') or f.name in ('py','weightcheck.log','verify.log')) and f.name!='sync.sh']
files+=list((P/'out').glob('*.gz'))+list((P/'db_v1').glob('*'))
name=P.parent/'qualification_1215_interim.zip'
with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(files):z.write(f,f.relative_to(P.parent))
with zipfile.ZipFile(name) as z:assert z.testzip() is None
print(hashlib.sha256(name.read_bytes()).hexdigest(),name)
