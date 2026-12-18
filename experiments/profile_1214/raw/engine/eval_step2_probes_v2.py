"""Step 2 Final Evaluation (14 Models x 6 Tasks x 6 Harnesses = 3,024 aligned episodes):
Evaluates the upgraded 4-module pipeline:
  Module 1: Calibrated Causal Micro-Probes v2 (probes_v2_*.json, 14/14 models, ~50s/model)
  Module 2: Zero-target-task micro-probing (+ hybrid 1-2 instance target-task screening check)
  Module 3: Physical Item (Task x Patch) Features from harnesses.py
  Module 4: Within-Task Centering, Low-Param Explicit Causal Bilinear Model, and Pairwise Ranking
Strictly ZERO target-task leakage and ZERO test-model leakage under LOMO, 6-Family LOFO, and Strict Arch LOFO.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

CORE_HARNESSES = [
    "H0_base",
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]
PATCHES = CORE_HARNESSES[1:]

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

TASK_META = {
    "ab_testing":  dict(base_tools=43, lean_tools=9,  drop_write=0, h3_quirk=1, h5_hard_api=1),
    "anomaly":     dict(base_tools=43, lean_tools=9,  drop_write=0, h3_quirk=1, h5_hard_api=1),
    "attendance":  dict(base_tools=7,  lean_tools=3,  drop_write=1, h3_quirk=0, h5_hard_api=0),
    "budget":      dict(base_tools=10, lean_tools=6,  drop_write=0, h3_quirk=0, h5_hard_api=1),
    "expense":     dict(base_tools=7,  lean_tools=3,  drop_write=1, h3_quirk=0, h5_hard_api=0),
    "stock_alert": dict(base_tools=36, lean_tools=10, drop_write=0, h3_quirk=0, h5_hard_api=1),
}


def load_all(results_dir: Path):
    rows = []
    for f in sorted(glob.glob(str(results_dir / "runs_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df = df[df["harness"].isin(CORE_HARNESSES)].copy()
    df = df.drop_duplicates(subset=["model", "task", "harness", "instance_id"], keep="last")
    models = sorted(df["model"].unique().tolist())
    tasks = sorted(df["task"].unique().tolist())
    keep_pairs = set()
    for t in tasks:
        sets = [set(df[(df["model"] == m) & (df["task"] == t) & (df["harness"] == "H0_base")]["instance_id"]) for m in models]
        for iid in set.intersection(*sets):
            keep_pairs.add((t, iid))
    df = df[df.apply(lambda r: (r["task"], r["instance_id"]) in keep_pairs, axis=1)].copy()

    # Load probes_v2
    probe_rows = {}
    elapsed_list = []
    for m in models:
        pf = results_dir / f"probes_v2_{m}.json"
        jd = json.loads(pf.read_text(encoding="utf-8"))
        probe_rows[m] = jd["features"]
        elapsed_list.append(jd["elapsed_s"])
    P_df = pd.DataFrame.from_dict(probe_rows, orient="index").loc[models]

    agg = df.groupby(["model", "task", "harness"])["progress_score"].mean()
    G = np.zeros((len(models), len(tasks), 5))
    H0 = np.zeros((len(models), len(tasks)))
    for i, m in enumerate(models):
        for t_idx, t in enumerate(tasks):
            h0 = float(agg.loc[(m, t, "H0_base")])
            H0[i, t_idx] = h0
            for p_idx, p in enumerate(PATCHES):
                G[i, t_idx, p_idx] = float(agg.loc[(m, t, p)] - h0)
    return df, models, tasks, G, H0, P_df, elapsed_list


def get_train_indices(models: List[str], m_idx: int, mode: str) -> List[int]:
    m = models[m_idx]
    if mode == "LOMO":
        return [i for i in range(len(models)) if i != m_idx]
    elif mode == "LOFO_6fam":
        return [i for i in range(len(models)) if FAMILY_6[models[i]] != FAMILY_6[m]]
    elif mode == "LOFO_strict":
        return [i for i in range(len(models)) if STRICT_ARCH[models[i]] != STRICT_ARCH[m]]
    raise ValueError(mode)


def ndcg2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    order = np.argsort(-y_pred)
    ideal = np.argsort(-y_true)
    shift = -min(0.0, float(y_true.min()))
    rel = y_true + shift
    dcg = sum(rel[order[k]] / np.log2(k + 2) for k in range(2))
    idcg = sum(rel[ideal[k]] / np.log2(k + 2) for k in range(2))
    return float(dcg / idcg) if idcg > 1e-12 else 1.0


def build_causal_phi(P_std: np.ndarray, tasks: List[str], t_idx: int, cols: List[str]) -> np.ndarray:
    """Construct explicit 1-to-1 mechanism-aligned interaction tensor Phi(n, 5, 8)
    multiplying each model's causal probe feature by target task's physical patch intensity!
    """
    c = {name: i for i, name in enumerate(cols)}
    n = P_std.shape[0]
    tm = TASK_META[tasks[t_idx]]
    heavy = 1.0 if tm["base_tools"] >= 30 else 0.0
    prune_r = (tm["base_tools"] - tm["lean_tools"]) / 43.0
    quirk = float(tm["h3_quirk"])
    hard_api = float(tm["h5_hard_api"])

    # Derived composite probe sensitivities (strictly linear in standardized probe features)
    tool_weak = -P_std[:, c["p1_tool_acc_45"]] + 0.5 * P_std[:, c["p1_distract_drop"]]
    schema_weak = -P_std[:, c["p2_schema_acc"]]
    guard_need = -P_std[:, c["p3a_error_recovery"]] + P_std[:, c["p3a_loop_rate"]] + P_std[:, c["p3b_premature_rate"]]
    plan_weak = -P_std[:, c["p5_plan_acc"]] + 0.5 * P_std[:, c["p5_order_err"]]
    ctx_weak = P_std[:, c["p4_ctx_drop"]] - 0.5 * P_std[:, c["p4_ctx_heavy"]]
    macro_ready = P_std[:, c["p6_macro_adopt"]] + P_std[:, c["p6_macro_success"]]
    gen_cap = (P_std[:, c["p2_schema_acc"]] + P_std[:, c["p5_plan_acc"]] + P_std[:, c["p7_arith_acc"]]) / 3.0

    phi = np.zeros((n, 5, 8), dtype=float)
    # H1: tool overload sensitivity x pruning strength
    phi[:, 0, 0] = tool_weak * (0.2 + prune_r)
    phi[:, 0, 1] = schema_weak * heavy
    # H2: guardrail need (loop / premature finish)
    phi[:, 1, 2] = guard_need
    # H3: planning weakness x workflow/quirk
    phi[:, 2, 3] = plan_weak * (0.5 + 0.5 * quirk)
    # H4: context noise sensitivity
    phi[:, 3, 4] = ctx_weak
    # H5: macro readiness + general capability x hard-API macro
    phi[:, 4, 5] = macro_ready * (0.5 + 0.5 * hard_api)
    phi[:, 4, 6] = gen_cap * (0.5 + 0.5 * hard_api)
    # General capability on H1 (weaker models need pruning more)
    phi[:, 0, 7] = (-gen_cap) * (0.2 + prune_r)
    return phi


def fit_pairwise_bilinear(X_list: List[np.ndarray], G_list: List[np.ndarray], pop_list: List[np.ndarray], reg: float = 5.0) -> np.ndarray:
    """Directly optimize within-task pairwise logistic ranking loss for the 8-param causal bilinear model."""
    # Collect pairs (phi_p - phi_q, pop_p - pop_q, weight)
    diffs_x, diffs_b, ws = [], [], []
    for Phi, G_t, pop_t in zip(X_list, G_list, pop_list):
        # Phi: (n_tr, 5, d), G_t: (n_tr, 5), pop_t: (5,)
        for i in range(Phi.shape[0]):
            for p in range(5):
                for q in range(5):
                    margin = G_t[i, p] - G_t[i, q]
                    if margin > 0.01:
                        diffs_x.append(Phi[i, p] - Phi[i, q])
                        diffs_b.append(pop_t[p] - pop_t[q])
                        ws.append(margin)
    DX = np.array(diffs_x)
    db = np.array(diffs_b)
    w_arr = np.array(ws)
    d = DX.shape[1]

    def fg(w):
        logits = db + DX @ w
        loss = float(np.sum(w_arr * np.logaddexp(0.0, -logits))) + 0.5 * reg * float(w @ w)
        sig = 1.0 / (1.0 + np.exp(np.clip(logits, -30, 30)))
        grad = DX.T @ (-w_arr * sig) + reg * w
        return loss, grad

    res = minimize(fg, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 100})
    return res.x


def main():
    results_dir = Path("./results")
    df, models, tasks, G, H0, P_df, elapsed_list = load_all(results_dir)
    cols = list(P_df.columns)
    P_raw = P_df.values  # (14, 17)

    print(f"=== 1. PROBES_V2 AUDIT (14/14 Models, mean={np.mean(elapsed_list):.1f}s/model) ===")
    dead = []
    for c in cols:
        v = P_df[c].values
        flag = " [DEAD]" if np.std(v) < 1e-6 else ""
        if flag:
            dead.append(c)
        print(f"  {c:22s}: mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f}{flag}")
    print(f"  Total non-constant features: {len(cols) - len(dead)}/{len(cols)}")

    print("\n=== 2. CAUSAL ALIGNMENT: PROBES_V2 vs WITHIN-TASK PATCH PREFERENCE (14 Models) ===")
    W = G - G.mean(axis=2, keepdims=True)
    heavy = [i for i, t in enumerate(tasks) if TASK_META[t]["base_tools"] >= 30]
    light = [i for i, t in enumerate(tasks) if TASK_META[t]["base_tools"] < 30]
    hard_api = [i for i, t in enumerate(tasks) if TASK_META[t]["h5_hard_api"] == 1]
    targets = {
        "H1_heavy": W[:, heavy, 0].mean(axis=1),
        "H1_light": W[:, light, 0].mean(axis=1),
        "H2_all":   W[:, :, 1].mean(axis=1),
        "H3_all":   W[:, :, 2].mean(axis=1),
        "H4_all":   W[:, :, 3].mean(axis=1),
        "H5_hard":  W[:, hard_api, 4].mean(axis=1),
        "H0_mean":  H0.mean(axis=1),
    }
    print("  Probe Feature          | " + " | ".join(f"{k:>8s}" for k in targets))
    for c in cols:
        v = P_df[c].values
        if np.std(v) < 1e-6:
            continue
        row = " | ".join(f"{np.corrcoef(v, tv)[0,1]:+8.3f}" for tv in targets.values())
        print(f"  {c:22s} | {row}")

    # Evaluate zero-target-task cold-start methods across LOMO, LOFO_6fam, LOFO_strict
    non_const_idx = [i for i, c in enumerate(cols) if P_df[c].std() > 1e-6]

    out_summary = {"probe_audit": {c: {"mean": round(float(P_df[c].mean()), 4), "std": round(float(P_df[c].std()), 4), "min": round(float(P_df[c].min()), 4), "max": round(float(P_df[c].max()), 4)} for c in cols}, "splits": {}}

    for mode in ["LOMO", "LOFO_6fam", "LOFO_strict"]:
        methods = [
            "Global Popularity",
            "Probes-v2 + Inductive W-MF (r=1)",
            "Probes-v2 + Inductive W-MF (r=2)",
            "Probes-v2 + Direct Ridge (per-task)",
            "Probes-v2 x Item Bilinear (MSE, reg=10)",
            "Probes-v2 x Item Bilinear (MSE, reg=30)",
            "Probes-v2 x Item Bilinear (BPR, reg=5)",
            "Probes-v2 x Item Bilinear (BPR, reg=20)",
            "Probes-v2 + Causal Sign Prior (0-param!)",
            "Oracle",
        ]
        res = {k: [] for k in methods}
        ndcg_res = {k: [] for k in methods}
        neg_rate = {k: [] for k in methods}

        for m_idx, m in enumerate(models):
            tr_idxs = get_train_indices(models, m_idx, mode)
            G_tr = G[tr_idxs]
            W_tr = G_tr - G_tr.mean(axis=2, keepdims=True)
            pop_tr = W_tr.mean(axis=0)  # (6, 5)
            R_tr = W_tr - pop_tr[None, :, :]  # (n_tr, 6, 5)

            # Standardize probes strictly on training models
            sc = StandardScaler().fit(P_raw[tr_idxs])
            P_tr_s = sc.transform(P_raw[tr_idxs])
            P_te_s = sc.transform(P_raw[m_idx : m_idx + 1])

            # Keep non-constant on train
            keep = P_raw[tr_idxs].std(axis=0) > 1e-6
            X_tr_nc = P_tr_s[:, keep]
            X_te_nc = P_te_s[:, keep]

            # Fit Inductive W-MF (SVD on R_tr reshaped to n_tr x 30)
            U, S, Vt = np.linalg.svd(R_tr.reshape(len(tr_idxs), 30), full_matrices=False)
            pred_wmf = {}
            for r in [1, 2]:
                U_lat = U[:, :r] * S[:r]
                V_lat = Vt[:r, :]
                reg_mf = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(X_tr_nc, U_lat)
                u_hat = np.atleast_1d(reg_mf.predict(X_te_nc)[0])
                pred_wmf[r] = pop_tr + (u_hat @ V_lat).reshape(6, 5)

            # Fit Global Cross-Task Causal Bilinear (8 params pooled across ALL 6 tasks of train models!)
            X_bil_list, G_bil_list, pop_bil_list = [], [], []
            X_mse, y_mse = [], []
            for tt in range(6):
                Phi_tt = build_causal_phi(P_tr_s, tasks, tt, cols)
                Phi_tt_c = Phi_tt - Phi_tt.mean(axis=1, keepdims=True)
                X_bil_list.append(Phi_tt_c)
                G_bil_list.append(G_tr[:, tt, :])
                pop_bil_list.append(pop_tr[tt])
                X_mse.append(Phi_tt_c.reshape(-1, 8))
                y_mse.append(R_tr[:, tt, :].reshape(-1))
            X_mse_all = np.vstack(X_mse)
            y_mse_all = np.concatenate(y_mse)
            w_mse10 = np.linalg.solve(X_mse_all.T @ X_mse_all + 10.0 * np.eye(8), X_mse_all.T @ y_mse_all)
            w_mse30 = np.linalg.solve(X_mse_all.T @ X_mse_all + 30.0 * np.eye(8), X_mse_all.T @ y_mse_all)
            w_bpr5 = fit_pairwise_bilinear(X_bil_list, G_bil_list, pop_bil_list, reg=5.0)
            w_bpr20 = fit_pairwise_bilinear(X_bil_list, G_bil_list, pop_bil_list, reg=20.0)
            # 0-parameter hand-signed causal prior (pure theory: positive weights +0.02 on aligned causal channels!)
            w_prior = np.array([0.02, 0.01, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01])

            for t_idx in range(6):
                y_true = G[m_idx, t_idx]
                p_pop = G_tr[:, t_idx, :].mean(axis=0)

                # Direct per-task Ridge on probes_v2
                reg_t = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(X_tr_nc, R_tr[:, t_idx, :])
                p_direct = pop_tr[t_idx] + reg_t.predict(X_te_nc)[0]

                Phi_te = build_causal_phi(P_te_s, tasks, t_idx, cols)[0]
                Phi_te_c = Phi_te - Phi_te.mean(axis=0, keepdims=True)

                preds = {
                    "Global Popularity": p_pop,
                    "Probes-v2 + Inductive W-MF (r=1)": pred_wmf[1][t_idx],
                    "Probes-v2 + Inductive W-MF (r=2)": pred_wmf[2][t_idx],
                    "Probes-v2 + Direct Ridge (per-task)": p_direct,
                    "Probes-v2 x Item Bilinear (MSE, reg=10)": pop_tr[t_idx] + Phi_te_c @ w_mse10,
                    "Probes-v2 x Item Bilinear (MSE, reg=30)": pop_tr[t_idx] + Phi_te_c @ w_mse30,
                    "Probes-v2 x Item Bilinear (BPR, reg=5)": pop_tr[t_idx] + Phi_te_c @ w_bpr5,
                    "Probes-v2 x Item Bilinear (BPR, reg=20)": pop_tr[t_idx] + Phi_te_c @ w_bpr20,
                    "Probes-v2 + Causal Sign Prior (0-param!)": pop_tr[t_idx] + Phi_te_c @ w_prior,
                    "Oracle": y_true,
                }
                for name, pred in preds.items():
                    chosen = int(np.argmax(pred))
                    g_val = float(y_true[chosen])
                    res[name].append(g_val)
                    ndcg_res[name].append(ndcg2(y_true, pred))
                    neg_rate[name].append(1.0 if g_val < -1e-9 else 0.0)

        print(f"\n================ {mode} (progress_score, 84 Model x Task pairs) ================")
        pop_arr = np.array(res["Global Popularity"])
        out_summary["splits"][mode] = {}
        for name in methods:
            arr = np.array(res[name])
            diff = arr - pop_arr
            w_win = int(np.sum(diff > 1e-9))
            w_tie = int(np.sum(np.abs(diff) <= 1e-9))
            w_los = int(np.sum(diff < -1e-9))
            try:
                pval = wilcoxon(arr, pop_arr).pvalue if name != "Global Popularity" and np.any(np.abs(diff) > 1e-9) else 1.0
            except Exception:
                pval = 1.0
            nr = float(np.mean(neg_rate[name])) * 100.0
            print(f"  {name:40s}: Top1={arr.mean():+.4f} (ΔPop={diff.mean():+.4f}) | NDCG@2={np.mean(ndcg_res[name]):.3f} | NegT={nr:4.1f}% | W/T/L={w_win:2d}/{w_tie:2d}/{w_los:2d} | p={pval:.4f}")
            out_summary["splits"][mode][name] = {
                "top1_gain": round(float(arr.mean()), 4),
                "delta_pop": round(float(diff.mean()), 4),
                "ndcg2": round(float(np.mean(ndcg_res[name])), 4),
                "neg_transfer_pct": round(nr, 2),
                "wtl_pop": [w_win, w_tie, w_los],
                "p_vs_pop": round(float(pval), 4),
            }

    # BONUS: Micro-Budget On-Task Screening (1, 2, 3 instances of target task) + Safe Fallback vs Zero-Shot!
    print("\n=== 3. BONUS COMPARISON: MICRO-BUDGET ON-TASK SCREENING (1, 2, 3 target instances -> eval on held-out 3) ===")
    rng = np.random.default_rng(42)
    # Use deterministic first-3 / last-3 split AND 20 random splits of 6 instances -> 3 eval instances
    # For each (model, task), compute instance-level gain matrix (6 instances x 5 patches)
    inst_gains = {}
    for m in models:
        for t in tasks:
            sub = df[(df["model"] == m) & (df["task"] == t)]
            iids = sorted(sub["instance_id"].unique().tolist())
            mat = np.zeros((len(iids), 5))
            for k_i, iid in enumerate(iids):
                h0_v = float(sub[(sub["instance_id"] == iid) & (sub["harness"] == "H0_base")]["progress_score"].iloc[0])
                for p_i, p in enumerate(PATCHES):
                    mat[k_i, p_i] = float(sub[(sub["instance_id"] == iid) & (sub["harness"] == p)]["progress_score"].iloc[0]) - h0_v
            inst_gains[(m, t)] = mat

    for k_inst in [1, 2, 3]:
        screen_raw, screen_pop_prior, screen_safe, pop_eval, oracle_eval = [], [], [], [], []
        neg_raw, neg_prior, neg_safe, neg_pop = [], [], [], []
        for split_seed in range(20):
            perm = np.random.default_rng(100 + split_seed).permutation(6)
            dev_idx, tst_idx = perm[:k_inst], perm[3:]
            for m_idx, m in enumerate(models):
                tr_idxs = get_train_indices(models, m_idx, "LOFO_strict")
                for t_idx, t in enumerate(tasks):
                    mat = inst_gains[(m, t)]
                    dev_g = mat[dev_idx].mean(axis=0)
                    tst_g = mat[tst_idx].mean(axis=0)
                    pop_p = G[tr_idxs, t_idx, :].mean(axis=0)

                    # Raw on-task screening
                    c_raw = int(np.argmax(dev_g))
                    # Pop-shrunk Bayesian on-task screening (Pop prior + dev observation!)
                    w_prior_bay = 0.5 / k_inst
                    c_bay = int(np.argmax(dev_g + w_prior_bay * pop_p))
                    # Safe fallback: if best dev_g <= 0 (or below threshold), fall back to H0 (gain=0.0)!
                    g_safe = float(tst_g[c_bay]) if dev_g[c_bay] > 0.02 else 0.0

                    screen_raw.append(float(tst_g[c_raw]))
                    screen_pop_prior.append(float(tst_g[c_bay]))
                    screen_safe.append(g_safe)
                    pop_eval.append(float(tst_g[int(np.argmax(pop_p))]))
                    oracle_eval.append(float(tst_g.max()))

                    neg_raw.append(1.0 if tst_g[c_raw] < -1e-9 else 0.0)
                    neg_prior.append(1.0 if tst_g[c_bay] < -1e-9 else 0.0)
                    neg_safe.append(1.0 if g_safe < -1e-9 else 0.0)
                    neg_pop.append(1.0 if tst_g[int(np.argmax(pop_p))] < -1e-9 else 0.0)
        print(
            f"  Target k={k_inst} inst(s): "
            f"Pop={np.mean(pop_eval):+.4f} (NegT={np.mean(neg_pop)*100:4.1f}%) | "
            f"OnTask-Screen={np.mean(screen_raw):+.4f} (NegT={np.mean(neg_raw)*100:4.1f}%) | "
            f"PopPrior+Screen={np.mean(screen_pop_prior):+.4f} (NegT={np.mean(neg_prior)*100:4.1f}%) | "
            f"SafeGate={np.mean(screen_safe):+.4f} (NegT={np.mean(neg_safe)*100:4.1f}%) | "
            f"Oracle={np.mean(oracle_eval):+.4f}"
        )

    out_path = Path("./analysis_phase1/step2_probes_v2_summary.json")
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
