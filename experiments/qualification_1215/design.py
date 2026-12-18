import random,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
models=(P/'models.txt').read_text().split()
names='short ledger recall loop goal budget subgoal recovery advice contract'.split()
zero='0'*10
full='1'*10
bits=random.Random(1215).sample(range(10),5)
mixed=''.join(str(int(i in bits)) for i in range(10))
def flip(a,i): return a[:i]+str(1-int(a[i]))+a[i+1:]
def pair(a,i):return sorted([a,flip(a,i)],key=lambda x:x[i])
arms=[zero,full,mixed]+[flip(a,i) for a in (zero,mixed) for i in range(10)]
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def render(a,b,goal,state,menu,h,limit,hint,rule,window=2,repeat=2):
    # History entries: attempted action, observed response, failed/no-progress flag.
    flags=dict(zip(names,map(int,a),strict=True))
    fired=[]
    def fire(k,condition=True):
        if flags[k] and condition:
            fired.append(k)
            return True
        return False
    w=window if fire('short',len(h)>window) else 6
    parts=['Goal: '+goal]
    if h: parts.append('Recent steps:\n'+'\n'.join(x[:220]+' -> '+y[:220] for x,y,_ in h[-w:]))
    if fire('ledger',bool(h)):parts.append('Actions so far: '+' | '.join(x[:70] for x,_,_ in h[-16:]))
    if fire('recall',len(h)>w):parts.append('Earlier observation: '+h[-w-1][1][:240])
    parts.append('Now: '+state[:920])
    if fire('loop',len(h)>=repeat and len(set(x for x,_,_ in h[-repeat:]))==1):
        parts.append('Repeated action: '+h[-1][0][:120]+'. Choose an alternative.')
    if fire('goal'):parts.append('Remember the goal: '+goal)
    if fire('budget'):parts.append(f'{limit-len(h)} moves left.')
    if fire('subgoal'):parts.append('Silently identify the first unmet subgoal before choosing.')
    if fire('recovery',h and h[-1][2]):parts.append('Last attempt failed. Correct its cause before retrying.')
    if fire('advice',bool(hint)):parts.append('Suggestion: '+hint)
    if fire('contract'):parts.append(rule)
    parts.append(menu)
    return '\n'.join(parts),fired
