from pathlib import Path
import zipfile,hashlib
d=Path(__file__).resolve().parent
z=d.parent/'pilot_1214_results.zip'
files=[p for p in sorted(d.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.') and p.name not in ('preview.png','MANIFEST.sha256')]
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=d/'MANIFEST.sha256'
manifest.write_text(''.join(f'{hashfile(p)}  {p.relative_to(d)}\n' for p in files))
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as f:
    for p in files+[manifest]:f.write(p,p.relative_to(d.parent))
with zipfile.ZipFile(z) as f:assert not f.testzip()
Path(str(z)+'.sha256').write_text(f'{hashfile(z)}  {z.name}\n')
print(z,len(files),z.stat().st_size)
