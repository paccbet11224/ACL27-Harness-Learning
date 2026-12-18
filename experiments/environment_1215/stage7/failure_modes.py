"""Per-episode accounting. Descriptive diagnostics only, no change to the scoring rule."""
import json
import gzip
from collections import Counter
from analyze import HERE, write
import re


def diagnose(d):
    c=Counter()
    events=d['events']
    history=[]
    for j,t in enumerate(d['turns'],1):
        calls=t['response']['choices'][0]['message'].get('tool_calls') or []
        raw=t['raw']['text']
        if not calls and '<tool_call>' in raw:
            for value in re.findall(r'<tool_call>(.*?)</tool_call>',raw,re.S):
                try:
                    parsed=json.loads(value)
                except ValueError:
                    continue
                if isinstance(parsed,dict) and parsed.get('name')=='take_action' and isinstance(parsed.get('arguments'),dict):
                    c['valid_tag_unparsed']+=1
        c['truncated']+=t['raw']['reason']=='length'
        c['native']+=bool(calls)
        block=any(e['component']=='B' and e['turn']==j and e['applied'] for e in events)
        rescue=any(e['component']=='R' and e['turn']==j and e['rescued'] for e in events)
        c['rescue']+=rescue
        if block:
            assert 'env' not in t
            c['blocked']+=1
        elif 'env' not in t:
            c['invalid_call' if calls else 'no_call']+=1
        else:
            step=t['env']
            act=step['action']
            c['executed']+=1
            c['unlisted']+=act not in step['admissible_commands']
            c['empty']+=not act.strip()
            c['no_effect']+='Nothing happens' in step['observation']
            c['repeated_action']+=act in history
            history.append(act)
    assert d['rounds']==sum(c[k] for k in ('blocked','invalid_call','no_call','executed'))
    assert c['rescue']==d['rescued']
    out={k:d[k] for k in ('model','idx','arm','success','rounds')}
    return out|{k:c[k] for k in ('executed','blocked','no_call','invalid_call','native','rescue','unlisted','empty','no_effect','repeated_action','valid_tag_unparsed','truncated')}


if __name__=='__main__':
    rows=[diagnose(json.load(gzip.open(p))) for p in sorted((HERE/'runs').glob('*/*.json.gz'))]
    write('diagnostics',rows)
    print('valid unparsed',sum(r['valid_tag_unparsed'] for r in rows),'truncated',sum(r['truncated'] for r in rows))
    for m in sorted({r['model'] for r in rows}):
        for a in ['ref','minusE','minusN','minusA','minusR','minusT']:
            subset=[r for r in rows if r['arm']==a and r['model']==m]
            print(m,a,'blocked, no call, invalid call, unlisted incl empty, empty, rescued',*(sum(r[k] for r in subset) for k in ('blocked','no_call','invalid_call','unlisted','empty','rescue')))
