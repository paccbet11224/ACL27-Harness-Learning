"""Isolated evaluator sanity test. Synthetic requests only. No data saved."""
from dbadapter import *
class Stub:
    def __init__(self):self.log=[];self.h=[]
    def ask(self,goal,state,acts,hint,rule,cap):
        assert 'CREATE TABLE' in state and 'Question:' in goal
        text='SQL: SHOW TABLES' if not self.log else 'FINAL: ["not a result"]'
        self.log.append(dict(action=text))
        return text
    def observed(self,a,v,bad):self.h.append((a,v,bad))
    def record(self,ok,status):
        assert not ok and len(self.h)==2 and all(x['parsed'] for x in self.log)
        assert 'error' not in self.h[0][1].lower()
        return status
print(play(Stub(),json.load(open(P/'db.json'))[-1]))
