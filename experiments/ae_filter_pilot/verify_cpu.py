"""Scientific checks for scoring, information separation and paired statistics."""
import numpy as np
from analyze import SCORER, bootstrap_mean
from common import CFG, ROOT, filter_context, render, rows, save, sha

assert SCORER["f1_score"]("The United States", "United States")[0] == 1
assert SCORER["f1_score"]("yes indeed", "yes")[0] == 0
assert SCORER["f1_score"]("", "answer")[0] == 0
assert SCORER["f1_score"]("alpha beta", "alpha gamma")[0] == .5
assert SCORER["exact_match_score"]("New-York", "NewYork")
train, test = [rows(ROOT / "data" / f"{split}_inputs.jsonl") for split in ["train", "test"]]
assert len(train) == 100 and len(test) == 200
assert not {r["id"] for r in train} & {r["id"] for r in test}
assert not {r["question"].lower().strip() for r in train} & {r["question"].lower().strip() for r in test}
for r in train + test:
    assert set(r) == {"id", "question", "context", "split"}
    kept, scores, features = filter_context(r)
    assert len(kept) == 4 and kept == sorted(kept)
    text, spans = render(r, kept)
    assert len(spans) == 4 and all(start < end <= len(text) for _, start, end in spans)
try:
    filter_context(dict(train[0], answer="forbidden"))
except AssertionError:
    pass
else:
    raise AssertionError("Gold field was accepted by blind filtering")
indices = np.random.default_rng(CFG["seed"]).integers(4, size=(1000, 4))
assert bootstrap_mean(np.zeros(4), indices) == dict(mean=0.0, ci95=[0.0, 0.0])
expected = {
    "train-00000-of-00002.parquet": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "train-00001-of-00002.parquet": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    "validation-00000-of-00001.parquet": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
}
for name, digest in expected.items():
    assert sha(ROOT / "data" / name) == digest
save(ROOT / "results" / "cpu_checks.json", dict(passed=True, checks=[
    "official answer scoring fixtures", "300 blind records; disjoint question IDs/text",
    "deterministic top4 filter; original order", "gold fields rejected", "paired identical-policy zero interval",
    "all 3 data file hashes match upstream LFS"], upstream_hashes=expected))
print("CPU scientific checks passed")
