"""Read-only diagnostics on development data. Run with Python 3.10+ and NumPy."""
import csv, json, subprocess, sys, re, hashlib
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
data = base.parents[1] / "profile_1214"
specs = {
    "DB": ("raw/results_dbbench", "task_type", "task_idx", "arm", "correct"),
    "ALF": ("alfout", "kind", "idx", "arm", "success"),
    "CMU": ("raw/results", "task", "instance_id", "harness", "progress_score"),
}

def panel(spec):
    directory, kind, item, arm, score = spec
    obs = {}
    for path in sorted((data / directory).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (r["model"], r[arm], (r[kind], r[item]))
            assert key not in obs
            obs[key] = (float(r[score]), int(r.get("api_errors", 0)) > 0)
    models = sorted({m for m,_,_ in obs})
    common = set.intersection(*[{(a,i) for model,a,i in obs if m==model} for m in models])
    arms,items = [sorted(set(vals)) for vals in zip(*common)]
    assert len(common) == len(arms)*len(items)
    v = np.array([[[obs[m,a,i] for i in items] for a in arms] for m in models])
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    return v[...,0], v[...,1], np.array([k for k,_ in items]), arms

def oracle(x):
    return x.max(-1).mean() - x.mean(-2).max(-1).mean()

def transfer(train,test):
    def evaluate(scores):
        ties = np.isclose(scores, scores.max(-1,keepdims=True), atol=1e-10, rtol=0)
        return ((ties*test).sum(-1)/ties.sum(-1)).mean(-1)
    return evaluate(train) - evaluate(train.mean(-2,keepdims=True))

def audit(name, spec, clean=False):
    x, errors, label, arms = panel(spec)
    if clean:
        keep = ~errors.any(axis=(1,2))
        x, errors = x[keep], errors[keep]
    m,h,n = x.shape
    groups = [np.flatnonzero(label==k) for k in sorted(set(label))]
    mean = x.mean(2)
    fixed = mean.mean(0)
    cross = sum(len(g)/n * transfer(np.delete(x,g,axis=2).mean(2),x[:,:,g].mean(2)) for g in groups)
    with (base.parent / 'stage8a/gaps.csv').open() as f:
        old = {r["group"]:float(r["gap_pp"]) for r in csv.DictReader(f) if r['bench']==name}
    if not clean and spec == specs[name]:
        assert abs(100*oracle(mean)-old["oracle"]) < .00051
        assert abs(100*cross-old["crossfit"]) < .00051
    # For each type, hold one distinct item out. Both sides retain original type weights.
    # Use identical splits across all cells. No repeated split is independent evidence.
    rng = np.random.default_rng(1216)
    pooled, typed = [], []
    for _ in range(100):
        dev = np.zeros((100,m,h))
        test = np.zeros_like(dev)
        per_type = np.zeros(100)
        for g in groups:
            vals = x[:,:,rng.choice(g,100)].transpose(2,0,1)
            rest = (x[:,:,g].sum(2)-vals)/(len(g)-1)
            dev += rest*(len(g)/n)
            test += vals*(len(g)/n)
            per_type += transfer(rest,vals)*(len(g)/n)
        pooled.extend(transfer(dev,test))
        typed.extend(per_type)
    typed_oracle = sum(len(g)/n * oracle(x[:,:,g].mean(2)) for g in groups)
    print(name,spec[-1], (m,h,n), "API affected",int(errors.sum()), "shared winners", [a for a,s in zip(arms,fixed) if np.isclose(s,fixed.max())])
    print("shared  personalized  gap  same-type-heldout  new-type-heldout  type-specific-gap  type-specific-heldout")
    print(" ".join(f"{100*s:.4f}" for s in [fixed.max(),mean.max(1).mean(),oracle(mean),np.mean(pooled),cross,typed_oracle,np.mean(typed)]))

def multiverse(path):
    # arXiv 2611.37957 Figure 19, p.65. Use printed absolute rates, never the rounded deltas.
    raw = subprocess.check_output(["pdftotext","-layout","-f","65","-l","65",str(path),"-"],text=True)
    print("MultiVerse PDF sha256", hashlib.sha256(Path(path).read_bytes()).hexdigest())
    rows = [s.split()[-25:] for s in raw.splitlines() if re.search(r'(?:\s+\d+\.\d){25}\s*$',s)]
    a = np.array(rows, float).reshape(13,5,5)
    assert np.allclose(a[:-1].mean(0), a[-1], atol=.11)
    assert np.allclose(a[:,1:].mean(1), a[:,0], atol=.11)
    grid = a[:-1].transpose(1,0,2)
    for k,v in zip(['Average','ST','IF','MT','MTIF'],grid):
        print(k,"shared, personal, gap pp", *(f"{s:.3f}" for s in [v.mean(0).max(), v.max(1).mean(),oracle(v)]))
    print('model+setting vs setting alone pp', round(oracle(grid[1:]),3))

if __name__ == "__main__":
    subprocess.run(["sha256sum","--quiet","-c","inputs.sha256"],cwd=base.parent/'stage8a',check=True)
    assert oracle(np.array([[1,0],[0,1]])) == .5
    assert oracle(np.array([[1,0],[1,0]])) == 0
    assert transfer(np.eye(2),1-np.eye(2)) == -.5
    for k,v in specs.items():
        audit(k,v)
    audit("DB",specs["DB"],clean=True)
    for metric in ["progress_score","strict_pass","cmu_score"]:
        for clean in [False, True]:
            if metric=="progress_score" and not clean:
                continue
            audit("CMU",(*specs["CMU"][:-1],metric),clean=clean)
    # MoHA, Table 2a. Initial and three frozen source configurations.
    planners = np.array([[66.2,77.3,71.6,67.7],[53.9,50.4,65.2,57.0],[22.8,41.9,35.5,51.1]])
    print("MoHA T2a shared, personal, gap pp", *(f"{s:.3f}" for s in [planners.mean(0).max(), planners.max(1).mean(),oracle(planners)]))
    if len(sys.argv)>1:
        multiverse(sys.argv[1])
