from pathlib import Path
import hashlib,concurrent.futures,requests,time,os
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**22),b''):h.update(chunk)
    return h.hexdigest()
def get(line):
    hx,name=line.split()
    p=Path(name);p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        assert sha(p)==hx,name
        return
    tmp=p.with_suffix(p.suffix+'.part')
    for i in range(4):
        try:
            url='https://www.modelscope.cn/models/Qwen/Qwen3-4B/resolve/master/'+p.name
            with requests.get(url,stream=True,timeout=(10,60)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for b in r.iter_content(2**20):f.write(b)
            assert sha(tmp)==hx
            os.replace(tmp,p)
            print(name,'OK',flush=True)
            return
        except Exception as e:print(name,type(e).__name__,flush=True);time.sleep(3)
    raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:
    list(p.map(get,Path('stage8b/q4.sha256').read_text().splitlines()))
print('VERIFIED')
