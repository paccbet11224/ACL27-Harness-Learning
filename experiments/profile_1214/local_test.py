"""Check evidence separation, strict acceptance and accounting on synthetic matrices without inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import local_loop as l
import numpy as np,pandas as pd
models=['Qwen2.5-3B-Instruct','Qwen3-8B','Qwen3-14B-AWQ']
x=np.random.default_rng(12).integers(0,2,(3,16,20)).astype(float)
def mock_scores():
    return 'example',models,x,np.ones_like(x),[(np.arange(10),np.arange(10,20))]*20
def mock_table():
    return {(m,a):[dict(kind='secret_test' if t>=10 else 'development',success=x[i,a,t],steps=1,tool_calls=1,actions=[],hooks={},prompt_tokens=1) for t in range(20)] for i,m in enumerate(models) for a in range(16)}
def mock_reply(text):
    assert 'secret_test' not in text
    return dict(reply='4',usage=dict(total_tokens=9))
l.alf=mock_scores;l.table=mock_table;l.get_reply=mock_reply
with TemporaryDirectory() as td:
    os.chdir(td)
    l.run()
    d=pd.read_csv("local_rounds.csv")
    assert (d.solver_tokens==d.episodes).all()
    assert (d[d.stage==0].episodes==7+d[d.stage==0].probe).all()
    assert (d.local_tokens==9*d.stage).all()
    assert (d[d.stage==3].episodes<=(d[d.stage==3].probe+28)).all()
    print('unit checks passed')
