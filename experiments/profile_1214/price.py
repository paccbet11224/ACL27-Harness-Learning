"""No-network upper budget reference and real pilot input tokenization."""
from warmstart import *
from tempfile import TemporaryDirectory
import tiktoken
enc=tiktoken.get_encoding("o200k_base")
def count(text): return len(enc.encode_ordinary(text))
out={}
for bits in ('0000','1110'):
    root=Path('alfout/smoke')/bits/'run'
    ev=loop.load_evaluator(root)
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        f=tmp/'candidate.py'; f.write_text(plugin(bits))
        check=loop.preflight(f,'alfworld',root,ev)
        source=root/'alfworld/evals/baseline'
        loop.evidence.build_pack(source,tmp/'host',tmp/'evidence',seed=1214,max_cases=12,initial_chars=24000,total_chars=80000)
        text=loop.proposal_prompt('alfworld','FINAL',80000)+plugin(bits)
        text+=''.join((S/'alfworld'/k).read_text() for k in ['DESIGN_GUIDE.md','protocol.py'])
        text+=''.join(p.read_text() for p in (tmp/'evidence').rglob('*.json'))
        out[bits]=dict(check=check,solver=json.load(open(source/'summary.json')),one_case_input=count(text),seed_tokens=count(plugin(bits)))
out['reference']={}
for model,ip,op in [('gpt-6.2-sol',2,10),('gpt-5.6-sol',5,30)]:
    usd=(50000*ip+4000*op)/1e6
    out['reference'][model]={f'{n}_proposals_cny':round(n*7*usd,3) for n in [1,4,12,72,216]}
print(json.dumps(out,indent=2))
