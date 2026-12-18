"""Check completeness, protocol integrity, and reproducibility after inference."""
import json
import numpy as np
from common import ROOT, CFG, rows, save, sha
from analyze import load_records, score, bootstrap_mean

protocol=json.loads((ROOT/'protocol_frozen.json').read_text())
for file,digest in protocol['sha256'].items():
    assert sha(ROOT/file)==digest, file
frozen=json.loads((ROOT/'frozen_selectors.json').read_text())
assert frozen['analysis_code_sha256']==sha(ROOT/'analyze.py')
stats={}
file_hashes={}
for split,count in [('train',100),('test',200)]:
    records=load_records(split)
    assert len(records)==count
    for i,r in enumerate(records):
        assert set(r['branches'])=={'h0','hF'}
        assert r['config_sha256']==sha(ROOT/'config.json')
        assert r['code_sha256']==sha(ROOT/'run_experiment.py')
        path=ROOT/'results'/split/f'{r["id"]}.json'
        pre=json.loads(path.with_name(path.stem+'.pre.json').read_text())
        assert pre['features']==r['features'] and pre['kept']==r['kept']
        assert set(r['features'])==set(CFG['base_features']+[CFG['ae_feature']])
        assert all(np.isfinite(v) for v in r['features'].values())
        assert r['branch_order']==(['h0','hF'] if i%2==0 else ['hF','h0'])
        for branch in r['branches'].values():
            assert branch['output_tokens']==len(branch['token_ids'])
            assert 0<branch['input_tokens']<=CFG['max_input_tokens']
        file_hashes[str(path.relative_to(ROOT))]=sha(path)
    stats[split]=dict(questions=count,branches=2*count)
smoke=load_records('smoke')
train={r['id']:r for r in load_records('train')}
feature_max_abs_difference=max(abs(value-train[r['id']]['features'][key])
                               for r in smoke for key,value in r['features'].items())
assert feature_max_abs_difference < 1e-12
assert all(r['features']['ae']==train[r['id']]['features']['ae'] for r in smoke)
assert all(r['kept']==train[r['id']]['kept'] for r in smoke)
assert all(r['branches'][h]['token_ids']==train[r['id']]['branches'][h]['token_ids']
           for r in smoke for h in ['h0','hF'])
test=load_records('test')
decisions=json.loads((ROOT/'results/test_decisions_before_scoring.json').read_text())
gold=json.loads((ROOT/'data/test_gold.json').read_text())
f1,em=score(test,gold)
a=np.array([decisions[r['id']]['choice']['B_AE'] for r in test])
b=np.array([decisions[r['id']]['choice']['B'] for r in test])
delta=f1[np.arange(len(test)),a]-f1[np.arange(len(test)),b]
summary=json.loads((ROOT/'results/summary.json').read_text())
idx=np.random.default_rng(CFG['seed']).integers(len(test),size=(CFG['bootstrap_samples'],len(test)))
assert bootstrap_mean(delta,idx)==summary['contrasts']['primary_B_AE_minus_B']
save(ROOT/'results/audit.json',dict(passed=True,counts=stats,
                                   repeated_20_questions_same_ae_kept_and_token_ids=True,
                                   repeated_feature_max_abs_difference=feature_max_abs_difference,
                                   repetition_note='BM25 set summation order produces floating-point differences <1e-12; AE, selections and token IDs match exactly',
                                   frozen_hashes_verified=True,primary_recomputed=True))
save(ROOT/'results/raw_output_hashes.json',file_hashes)
print('PASS: 300 questions, 600 complete branches, frozen hashes, 20 exact AE/output repeats, BM25 differences <1e-12, recomputed primary contrast')
