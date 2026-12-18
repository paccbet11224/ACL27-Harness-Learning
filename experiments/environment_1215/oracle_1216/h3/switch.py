"""Only changes H3 rendering, one isolated setting per asynchronous episode."""
from pathlib import Path
import contextvars,sys,copy
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]/'stage8b'
sys.path.insert(0,str(B))
import db
from db import DBBenchHarness,track
from src.server.tasks.dbbench import task as upstream
assert upstream.DBBenchHarness is DBBenchHarness
keys=contextvars.ContextVar('h3-switch')
class Split(DBBenchHarness):
    def h3(self,tools):
        return super().h3(tools) if keys.get()[0]=='1' else tools
    def h3_message(self,msg):
        role=msg['role']
        if role=='system' and keys.get()[1]=='0':return msg
        if role=='user' and keys.get()[2]=='0':return msg
        return super().h3_message(msg)
upstream.DBBenchHarness=Split
# All-off and mixed interventions use the official H3-enabled code path.
# Validate each trace against the number of applied edits instead of a hard-coded three.
import ast,inspect
source=inspect.getsource(db.episode)
assert source.count('3*int(arm[1])')==1
scope={**vars(db),'keys':keys}
exec(compile(source.replace('3*int(arm[1])','keys.get().count("1")'),'<episode_with_count>','exec'),scope)
async def run(task,model,mask,idx,provider,h5='1'):
    assert len(mask)==3 and set(mask)<=set('01')
    token=keys.set(mask)
    try:
        rec=await scope['episode'](task,model,'011'+h5,idx,provider)
        rec['mask']=mask
        return rec
    finally: keys.reset(token)
# Restrict parsing of bracketed answers to literals in the isolated run.
import src.server.tasks.dbbench.result_processor as rp
rp.eval=ast.literal_eval
