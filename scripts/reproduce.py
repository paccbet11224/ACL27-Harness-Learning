"""CPU-only handoff. Copy published inputs before running any legacy scripts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments"
BUILD = ROOT / "build"
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd


def verify():
    for line in (ROOT / "inputs.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        data = (ROOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Input changed: " + name)


def run(cwd, script, *args):
    log_name = Path(script).stem
    if log_name == "evaluate":
        log_name = cwd.name + "_" + log_name
    if "--mask" in args:
        log_name += "_masked"
    log = BUILD / (log_name + ".log")
    print("  ", script, *args, flush=True)
    with log.open("w") as f:
        task = subprocess.run(
            [sys.executable, script, *args], cwd=cwd, stdout=f, stderr=subprocess.STDOUT
        )
    if task.returncode:
        raise RuntimeError(f"{log}\n{log.read_text()[-1800:]}")


def panels(raw):
    def read(pattern):
        return pd.concat(pd.read_json(p, lines=True) for p in sorted(raw.glob(pattern)))

    rows = read("results/runs_*.jsonl")
    rows = (
        rows[rows.harness.str.match("H[0-5]_")]
        .groupby(["task", "instance_id"])
        .filter(lambda subset: len(subset) == 84)
    )
    assert (
        len(rows) == 3024
        and not rows.duplicated(["model", "task", "harness", "instance_id"]).any()
    )
    idx = ["model", "task", "harness", "instance_id"]
    rows = rows.sort_values(idx)
    x = rows.progress_score.to_numpy().reshape(14, 6, 6, 6)
    gains = x[:, :, 1:] - x[:, :, :1]
    cmu = gains.mean(-1).reshape(14, 30)
    names = rows.model.unique()
    columns = [
        f"{t}/{h}" for t in rows.task.unique() for h in rows.harness.unique()[1:]
    ]
    pd.DataFrame(cmu * 100, index=names, columns=columns).to_csv(BUILD / "cmu.csv")
    db = read("results_dbbench/db_*.jsonl")
    assert len(db) == 7680 and not db.duplicated(["model", "arm", "task_idx"]).any()
    assert (db.groupby(["model", "arm"]).size() == 40).all()
    table = db.groupby(["model", "arm"]).correct.mean().unstack()
    assert table.shape == (12, 16)
    (100 * table).to_csv(BUILD / "dbbench.csv")
    return gains, {
        "cmu_reversal_columns": int(((cmu.max(0) > 0.02) & (cmu.min(0) < -0.02)).sum()),
        "db_models_beating_full": int((table.max(axis=1) > table.C_1111).sum()),
    }


def svd(gains):
    """Slide 14. Repeat the original random draws in the same order."""

    def center(v):
        v = v - v.mean(-2, keepdims=True)
        return v - v.mean(-1, keepdims=True)

    def ratio(v):
        w = np.linalg.svd(v, compute_uv=False) ** 2
        return w.cumsum(-1) / w.sum(-1, keepdims=True)

    def ss(t):
        return (t * t).sum((-1, -2))

    from itertools import combinations

    rng = np.random.default_rng(1218)

    def permute(a):
        return np.take_along_axis(a, rng.random(a.shape).argsort(axis=1), 1)

    g = gains.mean(-1).reshape(14, 30)
    r = center(g)
    for name, matrix in [("raw", g), ("residual", r)]:
        q = np.concatenate(
            [ratio(center(permute(np.tile(matrix, (500, 1, 1))))) for _ in range(20)]
        )
        np.savetxt(BUILD / f"null_{name}.csv", q[:, :4], delimiter=",")
    opts = np.array(list(combinations(range(6), 3)))
    out = []
    for _ in range(20):
        idx = opts[rng.integers(20, size=(250, 6))]
        mask = (np.arange(6) == idx[..., None]).sum(-2) / 3
        a = center(np.einsum("mtci,bti->bmtc", gains, mask).reshape(-1, 14, 30))
        b = 2 * r - a
        u, s, v = np.linalg.svd(a, full_matrices=False)
        ar = (u[:, :, :3] * s[:, None, :3]) @ v[:, :3]
        bp = center(permute(b))
        proj = v[:, :3].transpose(0, 2, 1)
        out.append(
            np.stack(
                [ss(b @ proj) / ss(b), ss(bp @ proj) / ss(bp), 1 - ss(b - ar) / ss(b)],
                axis=1,
            )
        )
    frame = pd.DataFrame(
        np.concatenate(out), columns=["projection", "permuted", "prediction"]
    )
    frame.to_csv(BUILD / "split_half.csv", index=False)
    return {"rank3_pct": float(100 * ratio(r)[2]), **(frame.mean() * 100).to_dict()}


def cross_task(raw, full):
    dst = BUILD / "mf"
    dst.mkdir(exist_ok=True)
    if full:
        run(
            raw,
            "engine/analyze_phase1.py",
            "--results_dir",
            "results",
            "--out_dir",
            str(dst),
        )
        source = dst / "phase1_summary.json"
    else:
        source = raw / "analysis_phase1/phase1_summary.json"
    metrics = json.loads(source.read_text())["progress_score"]["splits"][
        "LOFO_strict_arch"
    ]["methods"]
    return {
        "mf_gain": 100 * metrics["Cross-Task MF (K=25)"]["top1_gain"],
        "mf_pop": 100 * metrics["Global Popularity"]["top1_gain"],
    }


def warm(p):
    for prefix in ["masked_", ""]:
        cache = p / (prefix + "proposal_cache")
        cache.mkdir(exist_ok=True)
        for key, response in json.loads(
            (p / (prefix + "replies.json")).read_text()
        ).items():
            (cache / (key + ".json")).write_text(json.dumps(response))
        run(p, "local_loop.py", *(["--mask"] if prefix else []))
    run(p, "warm_analysis.py")
    d = pd.read_csv(p / "masked_local_rounds.csv")
    assert len(d) == 1200 and (d.episodes == 7 * (1 + d.stage) + d.probe).all()
    y = d.groupby(["method", "episodes"]).acc.mean().unstack() * 100
    y.T.ffill().to_csv(BUILD / "warm.csv")
    return {
        f"{method}_{b}": float(y.loc[method, b])
        for method, b in [
            ("scratch", 7),
            ("scratch", 28),
            ("cap", 15),
            ("cap", 36),
            ("pop", 7),
        ]
    }


def sql(env):
    h = env / "oracle_1216/h3"
    for s in ["paired", "validation", "strata"]:
        run(h, s + ".py")
    data = (
        pd.read_csv(h / "paired.csv")
        .query("replicate == 'main'")
        .set_index("distribution")
    )
    scores = pd.read_csv(h / "holdout_matrix.csv", index_col=0)
    e = pd.read_csv(h / "holdout_edges.csv")
    assert len(e) == 42
    keep = e.dev_sign & e.confirm_sign
    repeat = (e[["on1", "on2", "on3", "off1", "off2", "off3"]] > 0).all(axis=1)
    for f in ["holdout_edges", "holdout_matrix", "paired", "paired_by_type"]:
        shutil.copyfile(h / (f + ".csv"), BUILD / (f + ".csv"))
    return {
        "gap_pp": float(scores.max(axis=1).mean() - scores.mean().max()),
        "balanced_pp": float(data.loc["balanced", "pp"]),
        "weighted_pp": float(data.loc["weighted", "pp"]),
        "reversal_dev": int(e.dev_sign.sum()),
        "reversal_retained": int(keep.sum()),
        "reversal_all_rounds": int((keep & repeat).sum()),
        "holm": int((e.holm < 0.05).sum()),
    }


def profile(env):
    p = env / "profile_1217"
    for name in ["predict", "score", "diagnostics"]:
        run(p, name + ".py")
    metrics = pd.read_csv(p / "metrics.csv", dtype={"probe": str})
    m = metrics.query("split == 'main' and probe == '111'").set_index("method")
    # The random row in metrics.csv is Monte Carlo. Use exact selection probabilities here.
    pchoice = pd.read_csv(p / "random_exact.csv", index_col=0).to_numpy()
    held = pd.read_csv(
        env / "oracle_1216/h3/holdout_matrix.csv", index_col=0
    ).to_numpy()
    assert np.allclose(pchoice.sum(1), 1)
    for f in ["metrics", "per_model", "predictions", "stability", "random_exact"]:
        shutil.copyfile(p / (f + ".csv"), BUILD / (f + ".csv"))
    return {
        "profile_pct": float(m.loc["profile", "acc"]),
        "global_pct": float(m.loc["global", "acc"]),
        "screen_pct": float((pchoice * held).sum(1).mean()),
    }


def selection(env):
    a = env / "a1_1217"
    for name in ["select_pairs", "evaluate", "verify", "diagnose"]:
        run(a, name + ".py")
    table = pd.read_csv(a / "summary.csv").query("scope == 'all'").set_index("method")
    d = pd.read_csv(a / "diagnosis.csv", index_col=0).loc["all"].set_index("method")
    for name in ["summary", "diagnosis", "pairs"]:
        shutil.copyfile(a / (name + ".csv"), BUILD / ("a1_" + name + ".csv"))
    return {
        "transfer_pct": float(table.loc["transfer", "acc"]),
        "selection_gain_pp": float(table.loc["random", "ours_minus_pp"]),
        "winner_pct": float(d.loc["transfer", "winner_share"]),
    }


def pilot(base):
    source = SRC / "pilot_1214"
    dst = base / source.name
    shutil.copytree(source / "out", dst / "out")
    for name in ["analyze.py", "controls.py"]:
        shutil.copyfile(source / name, dst / name)
        run(dst, name)
    files = sorted(dst.glob("*.csv"))
    assert len(files) == 8
    (BUILD / "pilot").mkdir(exist_ok=True)
    for actual in files:
        pd.testing.assert_frame_equal(
            pd.read_csv(actual),
            pd.read_csv(source / actual.name),
            check_exact=False,
            rtol=1e-8,
            atol=1e-9,
        )
        shutil.copyfile(actual, BUILD / "pilot" / actual.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="refit cross-task MF instead of reading the stored fit",
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable experiment assertions")
    verify()
    print("Inputs OK", flush=True)
    if args.verify_only:
        return
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        base = Path(tmp)
        env = base / "environment_1215"
        p = base / "profile_1214"
        for target in (env, p):
            shutil.copytree(
                SRC / target.name,
                target,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "runs",
                    "*.log",
                    "proposal_cache",
                    "masked_proposal_cache",
                    "data",
                ),
            )
        gains, out = panels(p / "raw")
        out.update(svd(gains))
        out.update(warm(p))
        out.update(profile(env))
        out.update(selection(env))
        out.update(sql(env))
        out.update(cross_task(p / "raw", args.full))
        if args.full:
            pilot(base)
            run(env / "oracle_1216/public", "evaluate.py")
            run(env / "oracle_1216", "build_view.py")
            shutil.copyfile(env / "oracle_1216/oracle.html", BUILD / "oracle.html")
    ref = json.loads((ROOT / "results/expected.json").read_text())
    assert out.keys() == ref.keys()
    for key, v in out.items():
        if abs(v - ref[key]) > 0.00051 or not np.isfinite(v):
            raise ValueError(f"{key} = {v} vs {ref[key]}")
    (BUILD / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    run(ROOT, "scripts/figures.py")
    print(
        f"PASS: {len(out)} checks; MF {'refit' if args.full else 'snapshot'}; see {BUILD}"
    )


if __name__ == "__main__":
    main()
