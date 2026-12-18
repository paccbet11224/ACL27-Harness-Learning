"""Single-switch first-difference tests with scripted, non-scoring session inputs."""
import json
from copy import deepcopy
from types import SimpleNamespace as NS

from adapter import bridge
from branches import HISTORY, TOOLS, call, action
from replay import Session
from src.server.tasks.alfworld.utils import process_action


class Driver(Session):
    def sync_action(self):
        self.public = deepcopy(self.history)
        msg = deepcopy(self.message)
        self.inject(msg)
        return NS(messages=[msg])


def trace(key, keys, turns):
    driver = Driver(deepcopy(TOOLS))
    wrapper, audit = bridge(driver, driver.tools, 6 if key == 'U' else 50, keys)
    wrapper.inject(deepcopy(HISTORY[0]))
    log = [('tools', driver.tools[0]['function']['description'])]
    choices = ['go to desk 1','look','inventory']
    for n in range(1,turns+1):
        if n == 2 and key in 'AN' and hasattr(wrapper, 'harness'):
            # Both arms use the same precondition at this boundary.
            wrapper.harness.runtime._subgoal_idx = 1 if key == 'A' else 2
        raw = {'B':'take mug 3 from counter 2', 'V':'go to desk 2'}.get(key,'look')
        driver.message = dict(role='assistant',content=raw) if key == 'R' else call(raw,str(n))
        out = wrapper.sync_action()
        log.append((f'request-{n}',driver.public))
        msg = out.messages[0]
        chosen = None
        if msg.get('tool_calls'):
            chosen = action(msg)
            if not getattr(wrapper,'h2_prevalidated_actions',False):
                chosen = process_action(chosen, choices)
        log.append((f'action-{n}',chosen))
        if chosen is not None:
            if key == 'A':
                choices = ['take mug 1 from desk 1','look']
            wrapper.inject(dict(role='tool', tool_call_id=msg['tool_calls'][0]['id'],
                                content='You see a desk. AVAILABLE ACTIONS: ' + '\n'.join(choices)))
    return log


def main():
    for key, base, count, field in [
            ('T','',1,'tools'), ('R','',1,'action-1'), ('V','',1,'action-1'),
            ('B','V',2,'action-2'), ('E','U',2,'request-2'), ('N','U',2,'request-2'),
            ('A','U',2,'request-2'), ('L','V',3,'request-3'), ('U','V',2,'request-2'),
            ('F','VL',3,'action-3')]:
        off = trace(key,base,count)
        on = trace(key,base+key,count)
        delta = [(f,a,b) for (f,a), (g,b) in zip(off,on,strict=True) if a != b]
        assert len(delta) == 1 and delta[0][0] == field, (key,delta)
        _, a, b = delta[0]
        if field.startswith('request'):
            assert b[:-1] == a and b[-1]['role'] == 'user'
            a, b = None, b[-1]['content']
        elif field == 'tools':
            assert b.startswith(a) and 'Always call' in b
        else:
            assert (a,b) == {'R':(None,'look'), 'V':('go to desk 1','go to desk 2'),
                             'B':('take mug 3 from counter 2',None), 'F':('look','go to desk 1')}[key]
        print(json.dumps(dict(switch=key, fixed=base, first=field, off=a, on=b), ensure_ascii=False))


if __name__ == '__main__':
    main()
