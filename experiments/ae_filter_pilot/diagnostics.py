"""Descriptive, post-evaluation diagnostics; never changes a policy or primary test."""
import json
import numpy as np
from common import ROOT, rows, save
from analyze import load_records

records={r['id']:r for r in load_records('test')}
tasks={r['id']:r for r in rows(ROOT/'data/test_inputs.jsonl')}
gold=json.loads((ROOT/'data/test_gold.json').read_text())
scored=json.loads((ROOT/'results/test_scored.json').read_text())
coverage={True:[],False:[]}
for s in scored:
    r=records[s['id']];t=tasks[s['id']]
    supporting_titles={x[0] for x in gold[s['id']]['supporting_facts']}
    kept_titles={t['context'][i][0] for i in r['kept']}
    complete=supporting_titles <= kept_titles
    coverage[complete].append(s['delta'])
groups={str(k):dict(n=len(v),mean_filter_gain=float(np.mean(v)) if v else None,
                    beneficial=sum(x>0 for x in v),harmful=sum(x<0 for x in v),
                    tied=sum(x==0 for x in v)) for k,v in coverage.items()}
cases=[]
for label,key,descending in [('filter_improvement','delta',True),('filter_harm','delta',False),
                              ('AE_improvement','primary_difference',True),('AE_harm','primary_difference',False)]:
    ordered=sorted(scored,key=lambda x:((-x[key] if descending else x[key]),x['id']))
    chosen=ordered[0]
    if chosen[key]==0 or (descending and chosen[key]<0) or (not descending and chosen[key]>0):
        continue
    r=records[chosen['id']];t=tasks[chosen['id']]
    cases.append(dict(label=label,id=chosen['id'],question=t['question'],answer=gold[chosen['id']]['answer'],
                      h0=r['branches']['h0']['text'],hF=r['branches']['hF']['text'],
                      f1_h0=chosen['f1_h0'],f1_hF=chosen['f1_hF'],ae=r['features']['ae'],
                      decisions=chosen['decisions'],kept_paragraph_titles=[t['context'][i][0] for i in r['kept']]))
correlations={}
delta=np.array([s['delta'] for s in scored])
for feature in ['ae','mass_context','mass_kept','bm25_kept_share','context_tokens']:
    x=np.array([s['features'][feature] for s in scored])
    correlations[feature]=float(np.corrcoef(x,delta)[0,1]) if x.std()>0 and delta.std()>0 else None
save(ROOT/'results/descriptive_diagnostics.json',dict(
    status='post-evaluation descriptive; gold supporting facts used only here; cases selected retrospectively',
    gold_support_title_coverage=groups,correlations_with_filter_gain=correlations,cases=cases))
print(json.dumps(dict(gold_support_title_coverage=groups,correlations=correlations,cases=cases),ensure_ascii=False,indent=2))
