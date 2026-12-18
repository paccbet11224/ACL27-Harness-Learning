"""Build extended launcher separately; the original scripts remain untouched."""
from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'inference.py').read_text()
s=s.replace('from switch import *','from switch import *\nfrom references import reference')
s=s.replace("'Llama-3.2-3B-Instruct','Qwen3-8B'","'Llama-3.2-3B-Instruct','Qwen3-8B','Hermes-3-Llama-3.1-8B'")
s=s.replace('mode=sys.argv[2]',"""mode=sys.argv[2]
ref=os.environ.get('REFERENCE','')
assert ref in ('','R1110','R1111')
if ref:assert mode in ('dev','pilot')""")
s=s.replace("class Exceeded(BaseException):","if ref:masks=[ref]\nclass Exceeded(BaseException):")
s=s.replace("task=make('0111')","task=make(ref[1:] if ref else '0111')")
s=s.replace("rec=await run(task,model,mask,i,provider)","rec=await (reference if ref else run)(task,model,mask,i,provider)")
(root/'expanded.py').write_text(s)
