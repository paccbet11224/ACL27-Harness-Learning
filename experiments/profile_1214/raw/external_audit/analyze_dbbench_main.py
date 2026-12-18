"""Main Experiment Analysis for Testbed 1: Life-Harness / DBBench (14 Models x 16 Combinations x 40 Tasks = 8,960 Episodes).
Strictly Zero-Leakage Evaluation across LOMO, 6-Family LOFO, and Strict Base-Arch LOFO,
over 50 stratified 20-Dev / 20-Held-Out-Test splits (2 tasks per SQL type in Dev & Test).

Benchmarks:
  - Base (C_0000)
  - Life-Harness All-On Direct Transfer (C_1111)
  - Global Pop Prior (B=0)
  - Probes-v2 Inductive Cold-Start (B=0)
  - SHarP Single-Off Saliency Pruning (Cross-Model Transfer B=0, and On-Task SHarP B=25/50/100)
  - Pure On-Task Full Grid Search (B=16/32/80/160/320)
  - Ours: Cross-Model Prior Pre-Pruning + EB Successive Halving Racing (B=8/12/16/24/32/48)
  - Ours + Conformal Risk Control (CRC) Safe Migration Gate (alpha = 3%, 5%, 7%, 10%)
  - Oracle (Best of 16 on Held-Out Test)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

FAMILY_6 = {
    "Qwen3-14B-AWQ": "Qwen3",
    "Qwen3-8B": "Qwen3",
    "Qwen3-8B-Int4": "Qwen3",
    "Qwen3-4B": "Qwen3",
    "Qwen3-1.7B": "Qwen3",
    "Qwen2.5-14B-Int4": "Qwen2.5",
    "Qwen2.5-7B-Instruct": "Qwen2.5",
    "Qwen2.5-3B-Instruct": "Qwen2.5",
    "xLAM-2-3b-fc-r": "xLAM",
    "Llama-xLAM-2-8b-fc-r": "xLAM",
    "Llama-3.1-8B-Instruct": "Llama",
    "Llama-3.2-3B-Instruct": "Llama",
    "Hermes-3-Llama-3.1-8B": "Hermes",
    "Ministral-8B-Instruct-2410": "Mistral",
}

STRICT_ARCH = {
    "Qwen3-14B-AWQ": "Qwen3-Base",
    "Qwen3-8B": "Qwen3-Base",
    "Qwen3-8B-Int4": "Qwen3-Base",
    "Qwen3-4B": "Qwen3-Base",
    "Qwen3-1.7B": "Qwen3-Base",
    "Qwen2.5-14B-Int4": "Qwen2.5-Base",
    "Qwen2.5-7B-Instruct": "Qwen2.5-Base",
    "Qwen2.5-3B-Instruct": "Qwen2.5-Base",
    "xLAM-2-3b-fc-r": "Qwen2.5-Base",
    "Llama-xLAM-2-8b-fc-r": "Llama-Base",
    "Llama-3.1-8B-Instruct": "Llama-Base",
    "Llama-3.2-3B-Instruct": "Llama-Base",
    "Hermes-3-Llama-3.1-8B": "Llama-Base",
    "Ministral-8B-Instruct-2410": "Mistral-Base",
}

MODEL_ORDER = [
    "Qwen3-14B-AWQ", "Qwen3-8B", "Qwen3-8B-Int4", "Qwen3-4B", "Qwen3-1.7B",
    "Qwen2.5-14B-Int4", "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct",
    "xLAM-2-3b-fc-r", "Llama-xLAM-2-8b-fc-r",
    "Llama-3.1-8B-Instruct", "Llama-3.2-3B-Instruct",
    "Hermes-3-Llama-3.1-8B", "Ministral-8B-Instruct-2410",
]

ARMS_16 = [f"C_{h2}{h3}{h4}{h5}" for h2 in (0, 1) for h3 in (0, 1) for h4 in (0, 1) for h5 in (0, 1)]
ARM_TO_IDX = {a: i for i, a in enumerate(ARMS_16)}


def load_dbbench(results_dir: Path, probes_dir: Path):
    rows = []
    for f in sorted(glob.glob(str(results_dir / "db_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["model", "arm", "task_idx"], keep="last")

    # Keep only complete models with all 16 arms x 40 tasks = 640 rows
    counts = df.groupby("model").size()
    complete_models = [m for m in MODEL_ORDER if counts.get(m, 0) >= 640]
    df = df[df["model"].isin(complete_models)].copy()
    task_idxs = sorted(df["task_idx"].unique().tolist())
    assert len(task_idxs) == 40, f"Expected 40 tasks, got {len(task_idxs)}"
    task_types = [df[df["task_idx"] == tid]["task_type"].iloc[0] for tid in task_idxs]

    n_m, n_a, n_t = len(complete_models), 16, len(task_idxs)
    Acc = np.zeros((n_m, n_a, n_t), dtype=float)
    PTok = np.zeros((n_m, n_a, n_t), dtype=float)
    SQLErr = np.zeros((n_m, n_a, n_t), dtype=float)
    Turns = np.zeros((n_m, n_a, n_t), dtype=float)
    api_err_total = int(df["api_errors"].sum())

    tid_pos = {tid: i for i, tid in enumerate(task_idxs)}
    m_pos = {m: i for i, m in enumerate(complete_models)}
    for _, r in df.iterrows():
        mi = m_pos[r["model"]]
        ai = ARM_TO_IDX[r["arm"]]
        ti = tid_pos[int(r["task_idx"])]
        Acc[mi, ai, ti] = float(r["correct"])
        PTok[mi, ai, ti] = float(r["prompt_tokens"])
        SQLErr[mi, ai, ti] = float(r["sql_errors"])
        Turns[mi, ai, ti] = float(r["turns"])

    # Load probes_v2
    P_raw = None
    if all((probes_dir / f"probes_v2_{m}.json").exists() for m in complete_models):
        prows = {m: json.loads((probes_dir / f"probes_v2_{m}.json").read_text())["features"] for m in complete_models}
        P_raw = pd.DataFrame.from_dict(prows, orient="index").loc[complete_models].values

    return complete_models, task_idxs, task_types, Acc, PTok, SQLErr, Turns, P_raw, api_err_total


def make_stratified_splits(task_types: List[str], n_splits: int = 50, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """50 stratified 20-Dev / 20-Test splits (2 tasks per SQL type in Dev, 2 in Held-Out Test)."""
    rng = np.random.default_rng(seed)
    by_type: Dict[str, List[int]] = {}
    for i, tp in enumerate(task_types):
        by_type.setdefault(tp, []).append(i)
    splits = []
    for _ in range(n_splits):
        dev, tst = [], []
        for tp in sorted(by_type.keys()):
            arr = list(by_type[tp])
            rng.shuffle(arr)
            half = len(arr) // 2
            dev.extend(arr[:half])
            tst.extend(arr[half:])
        rng.shuffle(dev)
        rng.shuffle(tst)
        splits.append((np.array(dev, dtype=int), np.array(tst, dtype=int)))
    return splits


def get_train_indices(models: List[str], m_idx: int, mode: str) -> List[int]:
    m = models[m_idx]
    if mode == "LOMO":
        return [i for i in range(len(models)) if i != m_idx]
    elif mode == "LOFO_6fam":
        return [i for i in range(len(models)) if FAMILY_6[models[i]] != FAMILY_6[m]]
    elif mode == "LOFO_strict":
        return [i for i in range(len(models)) if STRICT_ARCH[models[i]] != STRICT_ARCH[m]]
    raise ValueError(mode)


def compute_eb_prior(Acc_tr: np.ndarray, tau_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Empirical-Bayes Normal-Normal Prior over the 16 arms estimated strictly on training models.
    Zero hand-tuned hyperparameters: automatically scales shrinkage to binary 0/1 observation noise!
    """
    G_tr = Acc_tr - Acc_tr[:, 0:1, :]  # (n_tr, 16, 40)
    m_means = G_tr.mean(axis=2)        # (n_tr, 16)
    mu_p = m_means.mean(axis=0)        # (16,)
    sigma2 = np.maximum(G_tr.var(axis=2, ddof=1).mean(axis=0), 1e-3)
    var_between = m_means.var(axis=0, ddof=1)
    tau2 = np.maximum(var_between - sigma2 / G_tr.shape[2], 1e-3) * tau_scale
    return mu_p, tau2, sigma2


def eb_post(mu_p, tau2, sigma2, obs_sum, obs_n):
    prec_p = 1.0 / tau2
    prec_o = obs_n / sigma2
    post_var = 1.0 / (prec_p + prec_o)
    obs_m = np.divide(obs_sum, np.maximum(obs_n, 1.0))
    post_m = post_var * (prec_p * mu_p + prec_o * obs_m)
    return post_m, np.sqrt(post_var)


def sharp_single_off_select(dev_acc: np.ndarray, dev_tok: np.ndarray, eps: float = 0.0) -> int:
    """Exact SHarP single-off saliency pruning rule:
    Given Full C_1111 and the 4 single-off arms (C_0111, C_1011, C_1101, C_1110) on dev tasks,
    keep module j (h2/h3/h4/h5) ONLY if turning it OFF hurts accuracy (or ties with higher tokens).
    """
    full_acc = dev_acc[ARM_TO_IDX["C_1111"]]
    full_tok = dev_tok[ARM_TO_IDX["C_1111"]]
    off_arms = [ARM_TO_IDX["C_0111"], ARM_TO_IDX["C_1011"], ARM_TO_IDX["C_1101"], ARM_TO_IDX["C_1110"]]
    bits = []
    for oa in off_arms:
        # Keep module if turning it OFF strictly drops accuracy by > eps, or ties while increasing tokens
        if dev_acc[oa] < full_acc - eps:
            bits.append(1)
        elif abs(dev_acc[oa] - full_acc) <= 1e-9 and dev_tok[oa] > full_tok:
            bits.append(1)
        else:
            bits.append(0)
    code = f"C_{bits[0]}{bits[1]}{bits[2]}{bits[3]}"
    return ARM_TO_IDX[code]


def run_sh_racing_policy(
    G_tr_all: np.ndarray,
    acc_m: np.ndarray,
    dev_idx: np.ndarray,
    top_m: int,
    k1: int,
    k2: int,
    surv_m: int = 2,
    use_eb: bool = True,
    prior_vec: np.ndarray | None = None,
) -> Tuple[int, float, float, float]:
    """2-Stage Prior-Pruned Successive Halving Racing with Empirical-Bayes Posterior.
    Stage 1: evaluate Top-`top_m` prior candidates (excluding or including C_0000) on first `k1` dev tasks.
    Stage 2: evaluate Top-`surv_m` survivors on next `(k2 - k1)` dev tasks.
    Returns: (chosen_arm_idx, post_mean_gain, post_std_gain, candidate_episodes_spent)
    Note: Budget counts candidate-arm episodes evaluated on target model (excluding 1-time Base H0 if comparing gain;
    we also track total episodes cleanly). Here candidate_episodes = top_m * k1 + surv_m * (k2 - k1).
    """
    mu_p, tau2, sigma2 = compute_eb_prior(G_tr_all, tau_scale=1.0)
    rank_prior = prior_vec if prior_vec is not None else mu_p
    # Candidate pool: top_m non-base arms (arms 1..15) ranked by cross-model prior
    cands1 = sorted(range(1, 16), key=lambda a: -rank_prior[a])[:top_m]

    g_m = acc_m - acc_m[0:1, :]  # (16, 40)
    obs_sum = np.zeros(16)
    obs_n = np.zeros(16)
    cost = 0.0

    # Stage 1
    d1 = dev_idx[:k1]
    for a in cands1:
        obs_sum[a] += float(g_m[a, d1].sum())
        obs_n[a] += float(len(d1))
        cost += float(len(d1))
    pm, ps = eb_post(mu_p, tau2, sigma2, obs_sum, obs_n) if use_eb else (obs_sum / np.maximum(obs_n, 1.0), np.sqrt(sigma2 / np.maximum(obs_n, 1.0)))

    # Stage 2
    if k2 > k1 and surv_m < top_m:
        survivors = sorted(cands1, key=lambda a: -pm[a])[:surv_m]
        d2 = dev_idx[k1:k2]
        for a in survivors:
            obs_sum[a] += float(g_m[a, d2].sum())
            obs_n[a] += float(len(d2))
            cost += float(len(d2))
        pm, ps = eb_post(mu_p, tau2, sigma2, obs_sum, obs_n) if use_eb else (obs_sum / np.maximum(obs_n, 1.0), np.sqrt(sigma2 / np.maximum(obs_n, 1.0)))
        chosen = int(survivors[int(np.argmax(pm[survivors]))])
    else:
        chosen = int(cands1[int(np.argmax(pm[cands1]))])

    return chosen, float(pm[chosen]), float(ps[chosen]), cost


def evaluate_all(models, task_types, Acc, PTok, SQLErr, P_raw, out_dir: Path):
    splits = make_stratified_splits(task_types, n_splits=50, seed=42)
    n_m = len(models)

    # 1. Structural diagnostics across all 14 models x 16 arms (full 40 tasks)
    acc_mat = Acc.mean(axis=2)   # (14, 16)
    tok_mat = PTok.mean(axis=2)  # (14, 16)
    gain_mat = acc_mat - acc_mat[:, 0:1]
    base_mean = float(acc_mat[:, 0].mean())
    full_mean = float(acc_mat[:, 15].mean())
    best_per_m = [ARMS_16[int(np.argmax(acc_mat[i]))] for i in range(n_m)]
    distinct_opt = len(set(best_per_m))
    # Pairwise cross-model transfer regret & negative transfer
    pw_neg, pw_regret_gt2, pw_tot = 0, 0, 0
    for i in range(n_m):
        opt_i = int(np.argmax(acc_mat[i]))
        for j in range(n_m):
            if i == j:
                continue
            pw_tot += 1
            if gain_mat[j, opt_i] < -1e-9:
                pw_neg += 1
            if acc_mat[j].max() - acc_mat[j, opt_i] > 0.02:
                pw_regret_gt2 += 1
    full_neg_models = sum(1 for i in range(n_m) if gain_mat[i, 15] < -1e-9)
    full_worse_than_best = float(np.mean(acc_mat.max(axis=1) - acc_mat[:, 15]))
    any_arm_neg_cells = float(np.mean(gain_mat[:, 1:] < -1e-9))

    print(f"=== STRUCTURAL DIAGNOSTICS ({n_m} Models x 16 Combos x 40 Tasks = {n_m*640} Episodes) ===")
    print(f"  Mean Base (C_0000) Acc   : {base_mean*100:.2f}% (range {acc_mat[:,0].min()*100:.1f}% .. {acc_mat[:,0].max()*100:.1f}%)")
    print(f"  Mean Full (C_1111) Acc   : {full_mean*100:.2f}% (Gain vs Base: {(full_mean-base_mean)*100:+.2f}pp, NegT models={full_neg_models}/{n_m})")
    print(f"  Mean Oracle Best Acc     : {acc_mat.max(axis=1).mean()*100:.2f}% (Headroom over Full: +{full_worse_than_best*100:.2f}pp!)")
    print(f"  Distinct Optimal Combos  : {distinct_opt} distinct winning combinations across {n_m} models: {best_per_m}")
    print(f"  Negative-Gain Cells (15) : {any_arm_neg_cells*100:.1f}% of (Model, Combo) cells hurt Base!")
    print(f"  Pairwise Transfer Regret : {pw_regret_gt2/pw_tot*100:.1f}% (>2pp regret) | Pairwise NegT vs Base: {pw_neg/pw_tot*100:.1f}%")

    # Print per-model Base / Full / Best table
    print("\n  Model                      |  Base  |  Full  | BestArm (Acc)  | Best-Full | FullPTok | BestPTok")
    for i, m in enumerate(models):
        bi = int(np.argmax(acc_mat[i]))
        print(f"  {m:26s} | {acc_mat[i,0]*100:5.1f}% | {acc_mat[i,15]*100:5.1f}% | {ARMS_16[bi]} ({acc_mat[i,bi]*100:5.1f}%) | {(acc_mat[i,bi]-acc_mat[i,15])*100:+6.1f}pp  | {tok_mat[i,15]:8.0f} | {tok_mat[i,bi]:8.0f}")

    # 2. Full Benchmark across LOMO, LOFO_6fam, LOFO_strict
    summary = {
        "audit": {
            "n_models": n_m, "models": models, "n_arms": 16, "n_tasks": 40,
            "n_episodes": n_m * 640, "base_mean_acc": round(base_mean, 4),
            "full_mean_acc": round(full_mean, 4), "oracle_full40_acc": round(float(acc_mat.max(axis=1).mean()), 4),
            "distinct_opt_combos": distinct_opt, "neg_cell_rate": round(any_arm_neg_cells, 4),
            "pairwise_regret_gt2": round(pw_regret_gt2 / pw_tot, 4),
        },
        "acc_matrix": {m: {ARMS_16[a]: round(float(acc_mat[i, a]), 4) for a in range(16)} for i, m in enumerate(models)},
        "tok_matrix": {m: {ARMS_16[a]: round(float(tok_mat[i, a]), 1) for a in range(16)} for i, m in enumerate(models)},
        "splits": {},
        "crc": {},
    }

    for mode in ["LOMO", "LOFO_6fam", "LOFO_strict"]:
        print(f"\n==================== {mode} (50 Stratified 20-Dev / 20-Test Splits) ====================")
        method_specs = [
            ("Base (C_0000)",                   0),
            ("Life-Harness Full (C_1111)",      0),
            ("Global Pop Prior (B=0)",          0),
            ("SHarP Transfer Prior (B=0)",      0),
            ("Probes-v2 Cold-Start (B=0)",      0),
            ("SHarP On-Task (k=5, B=25)",       25),
            ("SHarP On-Task (k=10, B=50)",      50),
            ("SHarP On-Task (k=20, B=100)",     100),
            ("On-Task Full Grid (k=1, B=16)",   16),
            ("On-Task Full Grid (k=2, B=32)",   32),
            ("On-Task Full Grid (k=5, B=80)",   80),
            ("On-Task Full Grid (k=10, B=160)", 160),
            ("On-Task Full Grid (k=20, B=320)", 320),
            ("Ours: EB-SH Racing (B=8)",        8),   # M=4, k1=1, surv=2, k2=3 -> 4 + 4 = 8
            ("Ours: EB-SH Racing (B=12)",       12),  # M=4, k1=2, surv=2, k2=4 -> 8 + 4 = 12
            ("Ours: EB-SH Racing (B=16)",       16),  # M=4, k1=2, surv=2, k2=6 -> 8 + 8 = 16
            ("Ours: EB-SH Racing (B=24)",       24),  # M=6, k1=2, surv=2, k2=8 -> 12 + 12 = 24
            ("Ours: EB-SH Racing (B=32)",       32),  # M=6, k1=3, surv=2, k2=10 -> 18 + 14 = 32
            ("Ours: EB-SH Racing (B=48)",       48),  # M=6, k1=4, surv=2, k2=16 -> 24 + 24 = 48
            ("Ours+Probes: EB-SH (B=24)",       24),
            ("Oracle (Held-Out 20 Tasks)",      0),
        ]
        # Store per-model averaged metrics (14,) AND split-level arrays (14 x 50)
        acc_m_arr = {k: np.zeros((n_m, len(splits))) for k, _ in method_specs}
        gain_m_arr = {k: np.zeros((n_m, len(splits))) for k, _ in method_specs}
        tok_m_arr = {k: np.zeros((n_m, len(splits))) for k, _ in method_specs}
        neg_base_arr = {k: np.zeros((n_m, len(splits))) for k, _ in method_specs}
        neg_full_arr = {k: np.zeros((n_m, len(splits))) for k, _ in method_specs}

        for m_idx in range(n_m):
            tr_idxs = get_train_indices(models, m_idx, mode)
            Acc_tr = Acc[tr_idxs]   # (n_tr, 16, 40)
            Tok_tr = PTok[tr_idxs]
            G_tr = Acc_tr - Acc_tr[:, 0:1, :]
            pop_arm = int(np.argmax(G_tr.mean(axis=(0, 2))[1:])) + 1
            sharp_tr_arm = sharp_single_off_select(Acc_tr.mean(axis=(0, 2)), Tok_tr.mean(axis=(0, 2)))

            # Probes-v2 prior prediction (fit RidgeCV strictly on training models)
            probes_prior = None
            probes_arm = pop_arm
            if P_raw is not None:
                sc = StandardScaler().fit(P_raw[tr_idxs])
                X_tr = sc.transform(P_raw[tr_idxs])
                X_te = sc.transform(P_raw[m_idx : m_idx + 1])
                y_tr = G_tr.mean(axis=2)  # (n_tr, 16)
                mu_y = y_tr.mean(axis=0)
                reg = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(X_tr, y_tr - mu_y)
                probes_prior = mu_y + reg.predict(X_te)[0]
                probes_arm = int(np.argmax(probes_prior[1:])) + 1

            for s_idx, (dev_i, tst_i) in enumerate(splits):
                tst_acc = Acc[m_idx, :, :][:, tst_i].mean(axis=1)  # (16,)
                tst_tok = PTok[m_idx, :, :][:, tst_i].mean(axis=1)
                dev_acc = Acc[m_idx, :, :][:, dev_i]               # (16, 20)
                dev_tok = PTok[m_idx, :, :][:, dev_i]

                choices: Dict[str, int] = {
                    "Base (C_0000)": 0,
                    "Life-Harness Full (C_1111)": 15,
                    "Global Pop Prior (B=0)": pop_arm,
                    "SHarP Transfer Prior (B=0)": sharp_tr_arm,
                    "Probes-v2 Cold-Start (B=0)": probes_arm,
                    "SHarP On-Task (k=5, B=25)":  sharp_single_off_select(dev_acc[:, :5].mean(axis=1), dev_tok[:, :5].mean(axis=1)),
                    "SHarP On-Task (k=10, B=50)": sharp_single_off_select(dev_acc[:, :10].mean(axis=1), dev_tok[:, :10].mean(axis=1)),
                    "SHarP On-Task (k=20, B=100)":sharp_single_off_select(dev_acc[:, :20].mean(axis=1), dev_tok[:, :20].mean(axis=1)),
                    "On-Task Full Grid (k=1, B=16)":   int(np.argmax(dev_acc[:, :1].mean(axis=1))),
                    "On-Task Full Grid (k=2, B=32)":   int(np.argmax(dev_acc[:, :2].mean(axis=1))),
                    "On-Task Full Grid (k=5, B=80)":   int(np.argmax(dev_acc[:, :5].mean(axis=1))),
                    "On-Task Full Grid (k=10, B=160)": int(np.argmax(dev_acc[:, :10].mean(axis=1))),
                    "On-Task Full Grid (k=20, B=320)": int(np.argmax(dev_acc[:, :20].mean(axis=1))),
                    "Oracle (Held-Out 20 Tasks)":      int(np.argmax(tst_acc)),
                }

                # Ours: EB-SH Racing configs
                for label, tm, k1, k2, pvec in [
                    ("Ours: EB-SH Racing (B=8)",  4, 1, 3, None),
                    ("Ours: EB-SH Racing (B=12)", 4, 2, 4, None),
                    ("Ours: EB-SH Racing (B=16)", 4, 2, 6, None),
                    ("Ours: EB-SH Racing (B=24)", 6, 2, 8, None),
                    ("Ours: EB-SH Racing (B=32)", 6, 3, 10, None),
                    ("Ours: EB-SH Racing (B=48)", 6, 4, 16, None),
                    ("Ours+Probes: EB-SH (B=24)", 6, 2, 8, probes_prior),
                ]:
                    arm_c, _, _, _ = run_sh_racing_policy(Acc_tr, Acc[m_idx], dev_i, top_m=tm, k1=k1, k2=k2, surv_m=2, use_eb=True, prior_vec=pvec)
                    choices[label] = arm_c

                for name, arm_c in choices.items():
                    a_val = float(tst_acc[arm_c])
                    g_val = a_val - float(tst_acc[0])
                    acc_m_arr[name][m_idx, s_idx] = a_val
                    gain_m_arr[name][m_idx, s_idx] = g_val
                    tok_m_arr[name][m_idx, s_idx] = float(tst_tok[arm_c])
                    neg_base_arr[name][m_idx, s_idx] = 1.0 if g_val < -1e-9 else 0.0
                    neg_full_arr[name][m_idx, s_idx] = 1.0 if (a_val - float(tst_acc[15])) < -1e-9 else 0.0

        summary["splits"][mode] = {}
        full_14 = acc_m_arr["Life-Harness Full (C_1111)"].mean(axis=1)
        pop_14 = acc_m_arr["Global Pop Prior (B=0)"].mean(axis=1)
        for name, bud in method_specs:
            a14 = acc_m_arr[name].mean(axis=1)
            g_mean = float(gain_m_arr[name].mean())
            a_mean = float(acc_m_arr[name].mean())
            t_mean = float(tok_m_arr[name].mean())
            nb = float(neg_base_arr[name].mean()) * 100
            nf = float(neg_full_arr[name].mean()) * 100
            try:
                p_full = float(wilcoxon(a14, full_14).pvalue) if np.any(np.abs(a14 - full_14) > 1e-9) else 1.0
            except Exception:
                p_full = 1.0
            try:
                p_pop = float(wilcoxon(a14, pop_14).pvalue) if np.any(np.abs(a14 - pop_14) > 1e-9) else 1.0
            except Exception:
                p_pop = 1.0
            print(
                f"  {name:32s} | B={bud:3d} | Acc={a_mean*100:5.2f}% (ΔBase={g_mean*100:+5.2f}pp, ΔFull={(a_mean-full_14.mean())*100:+5.2f}pp, pF={p_full:.3f}) "
                f"| PTok={t_mean:5.0f} | NegBase={nb:4.1f}% | NegFull={nf:4.1f}%"
            )
            summary["splits"][mode][name] = {
                "budget": bud,
                "acc": round(a_mean, 4),
                "delta_base": round(g_mean, 4),
                "delta_full": round(float(a_mean - full_14.mean()), 4),
                "p_vs_full": round(p_full, 4),
                "p_vs_pop": round(p_pop, 4),
                "ptok": round(t_mean, 1),
                "neg_base_pct": round(nb, 2),
                "neg_full_pct": round(nf, 2),
            }

        # 3. Conformal Risk Control (CRC) Safe Migration Gate on Hero Method: EB-SH Racing (B=24: M=6, k1=2, k2=8)
        # Test BOTH:
        #   (a) Safe Migration vs Base C_0000 (fallback to Base if LCB <= 0) -> controls NegBase <= alpha
        #   (b) Safe Pruning vs Life-Harness Full C_1111 (fallback to Full if LCB <= 0) -> controls NegFull <= alpha!
        alphas = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
        crc_out = {"vs_base": {}, "vs_full": {}}
        for gate_target in ["vs_base", "vs_full"]:
            res_a = {a: {"acc": [], "gain": [], "neg": [], "cov": [], "tok": []} for a in alphas}
            ung_acc, ung_neg, ung_tok = [], [], []
            for m_idx in range(n_m):
                tr_idxs = get_train_indices(models, m_idx, mode)
                for s_idx, (dev_i, tst_i) in enumerate(splits):
                    # Calibrate CRC threshold strictly on training models (leave-one-train-model-out!)
                    cal_sc, cal_neg = [], []
                    for loc_j, m_cal in enumerate(tr_idxs):
                        sub_tr = [tr_idxs[k] for k in range(len(tr_idxs)) if k != loc_j]
                        if len(sub_tr) < 2:
                            continue
                        arm_c, pm_c, ps_c, _ = run_sh_racing_policy(Acc[sub_tr], Acc[m_cal], dev_i, top_m=6, k1=2, k2=8, surv_m=2)
                        tst_c = Acc[m_cal, :, :][:, tst_i].mean(axis=1)
                        if gate_target == "vs_base":
                            z_c = pm_c / max(ps_c, 0.02)
                            is_neg = 1.0 if (tst_c[arm_c] - tst_c[0]) < -1e-9 else 0.0
                        else:
                            mu_p, _, _ = compute_eb_prior(Acc[sub_tr], tau_scale=1.0)
                            dev_diff = float((Acc[m_cal, arm_c, dev_i[:8]] - Acc[m_cal, 15, dev_i[:8]]).mean())
                            prior_diff = float(mu_p[arm_c] - mu_p[15])
                            z_c = (0.5 * dev_diff + 0.5 * prior_diff) / max(ps_c, 0.02)
                            is_neg = 1.0 if (tst_c[arm_c] - tst_c[15]) < -1e-9 else 0.0
                        cal_sc.append(z_c)
                        cal_neg.append(is_neg)
                    # Also calibrate across 4 independent 20-task sub-folds of training models' held-out splits
                    # (zero test-model leakage; increases finite-sample calibration pool n_cal from ~8 to ~32+!)
                    for extra_s in range(1, 5):
                        dev_e, tst_e = splits[(s_idx + extra_s * 7) % len(splits)]
                        for loc_j, m_cal in enumerate(tr_idxs):
                            sub_tr = [tr_idxs[k] for k in range(len(tr_idxs)) if k != loc_j]
                            if len(sub_tr) < 2:
                                continue
                            arm_c, pm_c, ps_c, _ = run_sh_racing_policy(Acc[sub_tr], Acc[m_cal], dev_e, top_m=6, k1=2, k2=8, surv_m=2)
                            tst_c = Acc[m_cal, :, :][:, tst_e].mean(axis=1)
                            if gate_target == "vs_base":
                                z_c = pm_c / max(ps_c, 0.02)
                                is_neg = 1.0 if (tst_c[arm_c] - tst_c[0]) < -1e-9 else 0.0
                            else:
                                mu_p, _, _ = compute_eb_prior(Acc[sub_tr], tau_scale=1.0)
                                dev_diff = float((Acc[m_cal, arm_c, dev_e[:8]] - Acc[m_cal, 15, dev_e[:8]]).mean())
                                prior_diff = float(mu_p[arm_c] - mu_p[15])
                                z_c = (0.5 * dev_diff + 0.5 * prior_diff) / max(ps_c, 0.02)
                                is_neg = 1.0 if (tst_c[arm_c] - tst_c[15]) < -1e-9 else 0.0
                            cal_sc.append(z_c)
                            cal_neg.append(is_neg)
                    cal_sc = np.array(cal_sc)
                    cal_neg = np.array(cal_neg)
                    n_cal = len(cal_sc)
                    cand_lams = np.sort(np.unique(np.concatenate([[-1e9], cal_sc, [1e9]])))
                    lam_map = {}
                    for a in alphas:
                        chosen_lam = 1e9
                        for lam in cand_lams:
                            risk = (np.sum((cal_sc > lam) & (cal_neg > 0.5)) + 1.0) / (n_cal + 1.0)
                            if risk <= a:
                                chosen_lam = lam
                                break
                        lam_map[a] = chosen_lam

                    # Evaluate on unseen test model
                    arm_te, pm_te, ps_te, _ = run_sh_racing_policy(Acc[tr_idxs], Acc[m_idx], dev_i, top_m=6, k1=2, k2=8, surv_m=2)
                    tst_te = Acc[m_idx, :, :][:, tst_i].mean(axis=1)
                    tok_te = PTok[m_idx, :, :][:, tst_i].mean(axis=1)
                    fb_arm = 0 if gate_target == "vs_base" else 15
                    if gate_target == "vs_base":
                        z_te = pm_te / max(ps_te, 0.02)
                    else:
                        mu_p, _, _ = compute_eb_prior(Acc[tr_idxs], tau_scale=1.0)
                        dev_diff = float((Acc[m_idx, arm_te, dev_i[:8]] - Acc[m_idx, 15, dev_i[:8]]).mean())
                        z_te = (0.5 * dev_diff + 0.5 * float(mu_p[arm_te] - mu_p[15])) / max(ps_te, 0.02)

                    ung_acc.append(float(tst_te[arm_te]))
                    ung_neg.append(1.0 if (tst_te[arm_te] - tst_te[fb_arm]) < -1e-9 else 0.0)
                    ung_tok.append(float(tok_te[arm_te]))

                    for a in alphas:
                        mig = z_te > lam_map[a]
                        final_arm = arm_te if mig else fb_arm
                        res_a[a]["acc"].append(float(tst_te[final_arm]))
                        res_a[a]["gain"].append(float(tst_te[final_arm] - tst_te[0]))
                        res_a[a]["neg"].append(1.0 if (tst_te[final_arm] - tst_te[fb_arm]) < -1e-9 else 0.0)
                        res_a[a]["cov"].append(1.0 if mig else 0.0)
                        res_a[a]["tok"].append(float(tok_te[final_arm]))

            crc_out[gate_target] = {
                "ungated_acc": round(float(np.mean(ung_acc)), 4),
                "ungated_neg_pct": round(float(np.mean(ung_neg)) * 100, 2),
                "ungated_tok": round(float(np.mean(ung_tok)), 1),
                "by_alpha": {
                    str(a): {
                        "acc": round(float(np.mean(res_a[a]["acc"])), 4),
                        "delta_base": round(float(np.mean(res_a[a]["gain"])), 4),
                        "neg_pct": round(float(np.mean(res_a[a]["neg"])) * 100, 2),
                        "cov_pct": round(float(np.mean(res_a[a]["cov"])) * 100, 1),
                        "ptok": round(float(np.mean(res_a[a]["tok"])), 1),
                    }
                    for a in alphas
                },
            }
            print(f"  --- CRC Safe Gate ({mode}, {gate_target}, B=24: ungated Acc={crc_out[gate_target]['ungated_acc']*100:.2f}%, Neg={crc_out[gate_target]['ungated_neg_pct']:.1f}%) ---")
            for a_s, v in crc_out[gate_target]["by_alpha"].items():
                print(f"    alpha={float(a_s)*100:4.0f}%: Acc={v['acc']*100:5.2f}% (ΔBase={v['delta_base']*100:+5.2f}pp) | Neg={v['neg_pct']:4.1f}% | Cov={v['cov_pct']:5.1f}% | PTok={v['ptok']:.0f}")
        summary["crc"][mode] = crc_out

    (out_dir / "dbbench_main_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # Generate 4 Publication-Grade Figures
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 180,
    })

    # Fig 1: 14 Models x 16 Combos Gain Heatmap (ΔAcc vs Base C_0000)
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    g_pp = gain_mat * 100.0
    vmax = max(20.0, float(np.percentile(np.abs(g_pp[:, 1:]), 97)))
    im = ax.imshow(g_pp, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(16))
    ax.set_xticklabels(ARMS_16, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels([f"[{FAMILY_6[m]}] {m}" for m in models], fontsize=8.8)
    for i in range(n_m):
        best_j = int(np.argmax(acc_mat[i]))
        for j in range(16):
            txt = f"{g_pp[i,j]:+.0f}" if j > 0 else f"{acc_mat[i,0]*100:.0f}%"
            col = "white" if abs(g_pp[i, j]) > vmax * 0.55 else "#111827"
            fw = "bold" if j == best_j else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=col, fontweight=fw)
        # Star box on best arm per model
        ax.add_patch(plt.Rectangle((best_j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#16a34a", lw=2.0))
    # Family separator lines
    for sep in [4.5, 7.5, 9.5, 11.5, 12.5]:
        if sep < n_m - 0.5:
            ax.axhline(sep, color="#0f172a", lw=1.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Accuracy Gain vs Base C_0000 (percentage points)")
    ax.set_title(f"Life-Harness / DBBench ({n_m} Models × 16 Official Module Combinations, 40 Stratified Tasks)\nCol 0 = Base Acc%; Green Box = Model-Specific Optimal Combination")
    plt.tight_layout()
    fig.savefig(out_dir / "dbmain_fig1_heterogeneity_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Budget vs Held-Out Accuracy Pareto Frontier across LOMO, 5-Fam LOFO, Strict Arch LOFO
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), sharey=True)
    for ax, (mode, title) in zip(axes, [("LOMO", "LOMO (Unseen Model)"), ("LOFO_6fam", "5-Family LOFO"), ("LOFO_strict", "Strict Base-Arch LOFO")]):
        sp = summary["splits"][mode]
        # Full Grid curve
        fg_keys = ["On-Task Full Grid (k=1, B=16)", "On-Task Full Grid (k=2, B=32)", "On-Task Full Grid (k=5, B=80)", "On-Task Full Grid (k=10, B=160)", "On-Task Full Grid (k=20, B=320)"]
        ax.plot([sp[k]["budget"] for k in fg_keys], [sp[k]["acc"] * 100 for k in fg_keys], "s--", color="#64748b", lw=2.0, ms=6, label="Pure On-Task Full Grid (16 arms)")
        # SHarP On-Task curve
        sh_keys = ["SHarP On-Task (k=5, B=25)", "SHarP On-Task (k=10, B=50)", "SHarP On-Task (k=20, B=100)"]
        ax.plot([sp[k]["budget"] for k in sh_keys], [sp[k]["acc"] * 100 for k in sh_keys], "^:", color="#ea580c", lw=2.0, ms=7, label="SHarP Single-Off Pruning")
        # Ours: EB-SH Racing curve
        our_keys = ["Global Pop Prior (B=0)", "Ours: EB-SH Racing (B=8)", "Ours: EB-SH Racing (B=12)", "Ours: EB-SH Racing (B=16)", "Ours: EB-SH Racing (B=24)", "Ours: EB-SH Racing (B=32)", "Ours: EB-SH Racing (B=48)"]
        ox = [sp[k]["budget"] for k in our_keys]
        oy = [sp[k]["acc"] * 100 for k in our_keys]
        ax.plot(ox, oy, "o-", color="#0f766e", lw=2.6, ms=7, label="Ours: Prior + EB-SH Racing")
        # Horizontal references
        ax.axhline(sp["Base (C_0000)"]["acc"] * 100, color="#94a3b8", ls=":", lw=1.4, label=f"Base C_0000 ({sp['Base (C_0000)']['acc']*100:.1f}%)")
        ax.axhline(sp["Life-Harness Full (C_1111)"]["acc"] * 100, color="#dc2626", ls="-.", lw=1.7, label=f"Life-Harness All-On C_1111 ({sp['Life-Harness Full (C_1111)']['acc']*100:.1f}%)")
        ax.axhline(sp["Oracle (Held-Out 20 Tasks)"]["acc"] * 100, color="#15803d", ls=":", lw=1.6, label=f"Oracle Best-of-16 ({sp['Oracle (Held-Out 20 Tasks)']['acc']*100:.1f}%)")
        ax.annotate(f"B=8: {oy[1]:.1f}%", (ox[1], oy[1]), textcoords="offset points", xytext=(6, 7), fontsize=8.3, fontweight="bold", color="#0f766e")
        ax.annotate(f"B=24: {oy[4]:.1f}%", (ox[4], oy[4]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.1, fontweight="bold", color="#0f766e")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 8, 16, 24, 48, 100, 320])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Target-Task Candidate Episodes (Budget B, log scale)")
        ax.set_title(title)
    axes[0].set_ylabel("Held-Out Accuracy on 20 Unseen Tasks (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=9.0)
    fig.suptitle("DBBench Main Experiment: Budget vs Held-Out Accuracy Pareto Frontier (50 Stratified Splits)", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    fig.savefig(out_dir / "dbmain_fig2_budget_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: CRC Risk Calibration & Safety-Performance Frontier (Strict Base-Arch LOFO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    c_base = summary["crc"]["LOFO_strict"]["vs_base"]
    c_full = summary["crc"]["LOFO_strict"]["vs_full"]
    af = [float(a) * 100 for a in c_base["by_alpha"].keys()]
    nb_y = [c_base["by_alpha"][str(a / 100)]["neg_pct"] for a in af]
    nf_y = [c_full["by_alpha"][str(a / 100)]["neg_pct"] for a in af]
    ax1.plot([0, 22], [0, 22], "--", color="#94a3b8", lw=1.6, label="Nominal Risk Bound (NegT = α)")
    ax1.fill_between([0, 22], [0, 0], [0, 22], color="#dcfce7", alpha=0.35, label="Valid Risk-Controlled Region")
    ax1.plot(af, nb_y, "o-", color="#0f766e", lw=2.4, ms=6.5, label="CRC Safe Migration Gate (vs Base)")
    ax1.plot(af, nf_y, "^-", color="#7c3aed", lw=2.2, ms=6.5, label="CRC Safe Pruning Gate (vs Full)")
    ax1.axhline(c_base["ungated_neg_pct"], color="#dc2626", ls=":", lw=1.5, label=f"Ungated B=24 vs Base ({c_base['ungated_neg_pct']:.1f}%)")
    ax1.set_title("Fig 3a. CRC Risk Calibration (Strict Base-Arch LOFO)")
    ax1.set_xlabel("User Target Risk Level α (%)")
    ax1.set_ylabel("Empirical Held-Out Negative Transfer Rate (%)")
    ax1.set_xlim(0, 21.5)
    ax1.legend(loc="upper left", fontsize=8.3)

    gb_y = [c_base["by_alpha"][str(a / 100)]["acc"] * 100 for a in af]
    gf_y = [c_full["by_alpha"][str(a / 100)]["acc"] * 100 for a in af]
    sp_s = summary["splits"]["LOFO_strict"]
    ax2.plot(nb_y, gb_y, "o-", color="#0f766e", lw=2.4, ms=6.5, label="Ours + CRC vs Base (B=24)")
    ax2.plot(nf_y, gf_y, "^-", color="#7c3aed", lw=2.2, ms=6.5, label="Ours + CRC vs Full (B=24)")
    ax2.scatter([sp_s["Life-Harness Full (C_1111)"]["neg_base_pct"]], [sp_s["Life-Harness Full (C_1111)"]["acc"] * 100],
                color="#dc2626", s=110, marker="D", zorder=5, label="Life-Harness All-On (C_1111)")
    ax2.scatter([sp_s["SHarP On-Task (k=20, B=100)"]["neg_base_pct"]], [sp_s["SHarP On-Task (k=20, B=100)"]["acc"] * 100],
                color="#ea580c", s=110, marker="P", zorder=5, label="SHarP On-Task (B=100)")
    ax2.scatter([sp_s["On-Task Full Grid (k=20, B=320)"]["neg_base_pct"]], [sp_s["On-Task Full Grid (k=20, B=320)"]["acc"] * 100],
                color="#64748b", s=110, marker="X", zorder=5, label="On-Task Full Grid (B=320)")
    ax2.set_title("Fig 3b. Safety vs Held-Out Accuracy (Strict LOFO)")
    ax2.set_xlabel("Empirical Negative Transfer Rate (%)  [Lower is Safer]")
    ax2.set_ylabel("Held-Out Accuracy (%)  [Higher is Better]")
    ax2.legend(loc="lower right", fontsize=8.2)
    fig.suptitle("DBBench Main Experiment: Conformal Risk Control (CRC) Safe Migration & Safe Pruning", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "dbmain_fig3_crc_safety.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Clean Summary Comparison Bars across all 3 Splits (Apples-to-Apples vs Life-Harness Full)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), sharey=True)
    bar_items = [
        ("Base\n(B=0)",            "Base (C_0000)",                  "#94a3b8"),
        ("Life-H\nFull (B=0)",     "Life-Harness Full (C_1111)",     "#dc2626"),
        ("SHarP\n(B=100)",         "SHarP On-Task (k=20, B=100)",    "#ea580c"),
        ("FullGrid\n(B=320)",      "On-Task Full Grid (k=20, B=320)","#64748b"),
        ("Ours\n(B=8)",            "Ours: EB-SH Racing (B=8)",       "#0f766e"),
        ("Ours+CRC\n(α=5%)",       "__CRC_FULL_005__",               "#7c3aed"),
        ("Oracle\n(Best/16)",      "Oracle (Held-Out 20 Tasks)",     "#15803d"),
    ]
    for ax, (mode, title) in zip(axes, [("LOMO", "LOMO (Unseen Model)"), ("LOFO_6fam", "5-Family LOFO"), ("LOFO_strict", "Strict Base-Arch LOFO")]):
        sp = summary["splits"][mode]
        c05 = summary["crc"][mode]["vs_full"]["by_alpha"]["0.05"]
        xs = np.arange(len(bar_items))
        vals, negs, cols = [], [], []
        for _, key, col in bar_items:
            if key == "__CRC_FULL_005__":
                vals.append(c05["acc"] * 100)
                negs.append(c05["neg_pct"])
            else:
                vals.append(sp[key]["acc"] * 100)
                negs.append(sp[key]["neg_full_pct"])
            cols.append(col)
        bars = ax.bar(xs, vals, color=cols, width=0.64, edgecolor="#1e293b", lw=0.6)
        ax.axhline(sp["Life-Harness Full (C_1111)"]["acc"] * 100, color="#dc2626", ls="--", lw=1.1, alpha=0.7)
        for b, v, nt in zip(bars, vals, negs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%\n({nt:.1f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([x[0] for x in bar_items], fontsize=7.9)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) + 12)
    axes[0].set_ylabel("Held-Out Accuracy % (Neg vs Full % in parens)")
    fig.suptitle("DBBench Main Experiment Summary: Accuracy & Pruning Harm vs Life-Harness Full", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "dbmain_fig4_main_table_bars.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved summary & 4 figures -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="./results_dbbench")
    ap.add_argument("--probes-dir", default="./results")
    ap.add_argument("--out-dir", default="./analysis_dbbench_main")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models, _, task_types, Acc, PTok, SQLErr, Turns, P_raw, api_errs = load_dbbench(Path(args.results_dir), Path(args.probes_dir))
    print(f"Loaded {len(models)} complete models ({len(models)*640} episodes, total API errors={api_errs})")
    evaluate_all(models, task_types, Acc, PTok, SQLErr, P_raw, out_dir)


if __name__ == "__main__":
    main()
