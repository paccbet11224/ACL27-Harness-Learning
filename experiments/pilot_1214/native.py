# Reuse the same 20 items, environment, API endpoint and hook configuration.
from alf import *
class Native(Chat):
    def sync_action(self):
        req=dict(model=model,temperature=0,max_tokens=192,tools=self.tools,messages=self.history,seed=1214,truncate_prompt_tokens=12096)
        if model.startswith('Qwen3'):req['chat_template_kwargs']={'enable_thinking':False}
        while (root/('cool_'+port)).exists():time.sleep(1)
        r=native_request(req)
        if r.status_code!=200:raise RuntimeError(r.text[:450])
        d=r.json();self.pt+=d['usage']['prompt_tokens'];self.ct+=d['usage']['completion_tokens']
        self.cut+=int(d['usage']['prompt_tokens']>=12096)
        msg={k:v for k,v in d['choices'][0]['message'].items() if k in ('role','content','tool_calls') and v is not None}
        self.raw.append(json.dumps([t['function'] for t in msg.get('tool_calls',[])]) if msg.get('tool_calls') else msg.get('content',''))
        self.inject(msg)
        return NS(messages=[msg])
import alf
alf.Session=Native
arms[:]=['0000','1111']
run('native',sample,episode,8)
