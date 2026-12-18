"""Append a fixed-choices comparison to improve paired precision before inference."""
from pathlib import Path
root=Path(__file__).resolve().parent
f=root.parent/'sql/holdout.py'
f.with_name('broad_pool.py').write_text(f.read_text().replace('==40','==120'))
s=(root/'confirm_check.py').read_text().replace('take=[]','take=[];extras=[]').replace('len(ok)>=16','len(ok)>=80').replace('take+=ok[:16]','take+=ok[:16];extras+=ok[16:80]').replace('for r in take:', 'for r in take+extras:')
(root/'broad_check.py').write_text(s)
s=(root/'confirm.py').read_text()
s=s.replace('if ref:masks=[ref]',"""if ref:masks=[ref]
fixed={1:'011',3:'001',4:'101'}""")
s=s.replace('        import random',"""        if mi in fixed:
            more=[fixed[mi]] if not ref else (['R1110'] if ref=='R1110' else [])
            batch.extend((i,k) for i in range(96,480) for k in more)
        import random""")
(root/'locked.py').write_text(s)
