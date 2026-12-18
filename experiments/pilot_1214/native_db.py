from db import *
import db
class NativeDB(Chat):
    async def action(self):
        msgs=[]
        for m in self.history:
            if m['role']=='user' and msgs and msgs[-1]['role']=='user':
                msgs[-1]['content']+='\n\n'+m['content']
            else:msgs.append(deepcopy(m))
        kw=dict(model=model,temperature=0,max_tokens=192,tools=self.tools,messages=msgs,seed=1214,truncate_prompt_tokens=12096)
        if model.startswith('Qwen3'):kw['chat_template_kwargs']={'enable_thinking':False}
        r=await asyncio.to_thread(native_request,kw)
        if r.status_code!=200:raise RuntimeError(r.text[:450])
        d=r.json();self.pt+=d['usage']['prompt_tokens'];self.ct+=d['usage']['completion_tokens']
        self.cut+=int(d['usage']['prompt_tokens']>=12096)
        msg={k:v for k,v in d['choices'][0]['message'].items() if k in ('role','content','tool_calls') and v is not None}
        msg.setdefault('content','')
        self.raw.append(json.dumps([t['function'] for t in msg.get('tool_calls',[])]) if msg.get('tool_calls') else msg.get('content',''))
        self.inject(msg)
        return NS(messages=[msg])
db.Session=NativeDB
arms[:]=['0000','1111']
run('native_db',sample[::2],episode,10)
