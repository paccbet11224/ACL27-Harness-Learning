from common import *
from scienceworld import ScienceWorldEnv
from difflib import get_close_matches
tasks=['find-animal','find-plant','use-thermometer','chemistry-mix-paint-secondary-color','lifespan-longest-lived','inclined-plane-determine-angle','test-conductivity','boil','grow-plant','power-component']
sample=[(t,2*j+k,v+k) for j,(t,v) in enumerate(zip(tasks,[225,225,405,27,93,126,675,21,93,15])) for k in range(2)]
local=threading.local();envs=[]
def episode(a,s):
    kind,i,v=s
    if not hasattr(local,'env'):
        local.env=ScienceWorldEnv(envStepLimit=20)
        envs.append(local.env)
    e=local.env
    e.load(kind,v,'easy')
    assert v in e.get_variations_test()
    ob,info=e.reset()
    goal=info['taskDesc']
    c=Chat()
    h2,h3,h4,h5=[x=='1' for x in a]
    pre='You control an agent in ScienceWorld. Complete the task in at most 20 actions.\n'+goal+'\n'
    pre+='Actions: '+', '.join(e.get_possible_actions())+'.\n'
    if h3:pre+='Use exact object names. Example syntax: teleport to kitchen, pick up cup, focus on cup, move cup to box, use thermometer on water.\n'
    if h5:pre+='Plan the subtasks in order. Locate missing supplies by visiting plausible rooms. Collect tools before use. Focus on requested objects in the stated order, then finish any placement.\n'
    log=[];scores=[];history=[];repairs=0;warnings=0;invalid=0
    for step in range(20):
        valid=sorted(set(info['valid']))
        view=info['look'][:2300]+'\n'+info['inv'][:400]
        prompt=pre+'\n'.join(history[-6:])+'\nCurrent room and inventory:\n'+view+'\nTravel options: '+', '.join(t for t in valid if t.startswith('teleport '))+'\n'
        if h4 and step:
            prompt+='Remaining actions: '+str(20-step)+'. Visited by teleport: '+str(sorted(set(t for t in log if t.startswith('teleport'))))+'. '
            if log[-1] in log[:-1] or "don't know" in ob.lower() or 'ambiguous' in ob.lower():
                prompt+='Possible stall. Change your action or choose a different room. ';warnings+=1
            prompt+='Recheck what the task asks you to do next.\n'
        raw=c.ask(prompt+'Return only ONE command on one line, no commentary.\nCommand:',32)
        act=raw.lower()
        if h2 and act not in valid:
            norm=re.sub(r'^(action|command):\s*','',act).rstrip('.')
            matches=get_close_matches(norm,[t for t in valid if t.split()[:1]==norm.split()[:1]],n=1,cutoff=.84)
            act=matches[0] if matches else norm
            repairs+=int(act!=raw.lower())
        ob,_,done,info=e.step(act)
        invalid+=int("don't know" in ob.lower() or "don't understand" in ob.lower() or not act)
        scores.append(info['score']);log.append(act)
        history.append('Action: '+act+'\nResult: '+ob[:450])
        if done or (len(log)>=4 and len(set(log[-3:]))==1 and act not in ('wait','wait1')):break
    return c.record(i,kind,goal,scores[-1],scores[-1]==100,variation=v,actions=log,scores=scores,peak=max([0]+scores),repairs=repairs,warnings=warnings,invalid=invalid,status='done' if done else 'budget' if len(log)==20 else 'loop')
try:run('sci',sample,episode,10)
finally:
    for env in envs:env.close()
