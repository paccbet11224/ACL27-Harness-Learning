"""Build a native Life-Harness AgentBench baseline from a four-bit switch profile. No external calls."""
import argparse,json,sys,hashlib,importlib.util,shutil,os
from pathlib import Path
E=Path(__file__).resolve().parent/'vendor/evolution'
S=E/'reproduction/agentbench_source'
sys.path.insert(0,str(E))
import agentbench_loop as loop
def plugin(bits):
    assert len(bits)==4 and set(bits)<={'0','1'}
    if bits=='0000':
        return (S/'alfworld/protocol.py').read_text()+'\n    h2_active = False\n'
    src=(S/'alfworld/baseline.py').read_text()
    assert hashlib.sha256(src.encode()).hexdigest()==json.load(open(S/'manifest.json'))['starting_candidate']['alfworld']
    # Native evaluator always calls every hook. Redirect inactive hooks to identity functions.
    src=src.replace('class Harness:', 'class Harness:\n    h2_active = '+str(bits[0]=='1'))
    for i,(bit,sig,val) in enumerate(zip(bits,['message, history','tools','messages, remaining','messages'],['message','tools','[]','[]']),2):
        if bit=='0':
            header=f'    def h{i}(self, {sig}):'
            assert src.count(header)==1
            src=src.replace(header,header+'\n        return '+val+'\n\n    def inactive_h'+str(i)+'(self, '+sig+'):')
    return src
def prepare(root,bits,model,port,n=1,rounds=1):
    root=Path(root).resolve()
    src=root/'input'
    if not src.exists():shutil.copytree(S,src,ignore=shutil.ignore_patterns('__pycache__'))
    man=json.loads((S/'manifest.json').read_text())
    ids=man['alfworld']['indices']
    assert 0<n<=len(ids)-10
    man['agent']=dict(model=model,url=f'http://127.0.0.1:{port}/v1/chat/completions',temperature=0,max_tokens=192,seed=1214)
    if model.startswith('Qwen3'):man['agent']['chat_template_kwargs']={'enable_thinking':False}
    man['concurrency_per_dataset']=1
    man['alfworld']['indices']=ids[:n]
    man['proposer_model']='gpt-6.2-sol'
    man['starting_candidate']['alfworld']=hashlib.sha256(plugin(bits).encode()).hexdigest()
    man['initial_bits']=bits
    for dest,data in [(src/'manifest.json',json.dumps(man,indent=2)),(root/'seed.py',plugin(bits)),(root/'holdout.json',json.dumps(ids[-10:]))]:
        if (root/'run/protocol.json').exists() and dest.read_text()!=data:raise ValueError('changed experiment, use a new directory')
        dest.write_text(data)
    args=loop.parser().parse_args(['--source',str(src),'--domain','alfworld','--run-dir',str(root/'run'),'--baseline',str(root/'seed.py'),'--rounds',str(rounds),'--screen-size',str(min(n,8)),'--retrieval-batches','0','--proposer-model','gpt-6.2-sol','--heldout-indices',str(root/'holdout.json'),'--prepare-only'])
    protocol=loop.prepare(args)
    assert protocol['baseline_hash']==man['starting_candidate']['alfworld']
    return args
def selftest():
    import tempfile
    from copy import deepcopy
    with tempfile.TemporaryDirectory() as tmp:
        args=prepare(Path(tmp)/'test','1110','Qwen3-8B',18615)
        ev=loop.load_evaluator(args.run_dir)
        original=ev.validate_plugin(S/'alfworld/baseline.py')
        msg=[dict(role='user',content='Your task is to: put a pencil in/on shelf.')]
        tools=[{'type':'function','function':{'name':'take_action','description':'Take an action.'}}]
        for a in range(16):
            bits=f'{a:04b}'
            path=Path(tmp)/('seed_'+bits+'.py');path.write_text(plugin(bits))
            impl=ev.validate_plugin(path).Harness()
            full=original.Harness()
            assert impl.h2_active==bool(a&8)
            for j,method,inp,identity in [(1,'h3',[tools],tools),(3,'h5',[msg],[]),(2,'h4',[msg,49],[]),(0,'h2',[{'role':'assistant','content':''},msg],{'role':'assistant','content':''})]:
                expected=getattr(full,method)(*deepcopy(inp)) if bits[j]=='1' else identity
                assert getattr(impl,method)(*deepcopy(inp))==expected
        print('All 16 seeds passed native validation and hook equivalence checks')
if __name__=='__main__':
    if sys.argv[1:] == ['test']:selftest()
    else:
        root,bits,model,port,n,rounds=sys.argv[1:]
        print(prepare(root,bits,model,int(port),int(n),int(rounds)).run_dir)
