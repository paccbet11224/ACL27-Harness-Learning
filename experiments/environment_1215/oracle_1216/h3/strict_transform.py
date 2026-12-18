from pathlib import Path
d=Path(__file__).resolve().parent
s=(d/'inference_queue.py').read_text().replace("class BadRequest(BaseException):","class Exceeded(BaseException):\n    pass\nclass BadRequest(BaseException):")
s=s.replace('                    record=dict(message=', '''                    if getattr(e,'status_code',None)==400 and 'exceeds the available context size' in str(e):
                        raise Exceeded(copy.deepcopy(state))
                    record=dict(message=''')
s=s.replace('            except BadRequest as e:', '''            except Exceeded as e:
                rec=e.args[0]
                assert len(rec['calls'])>0
                usage=[c['response']['usage'] for c in rec['calls']]
                rec.update(mask=mask,status="context exceeded",correct=0,turns=len(usage),
                    prompt=sum(c['prompt_tokens'] for c in usage),completion=sum(c['completion_tokens'] for c in usage))
            except BadRequest as e:''')
(d/'inference.py').write_text(s)
