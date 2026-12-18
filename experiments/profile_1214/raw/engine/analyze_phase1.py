"""Phase 1 ("最小生死验证") Statistical Evaluation & Publication-Grade Figure Generator.

Evaluates strictly aligned 14 Models x 6 Tasks x 6 Core Harnesses x 6 Instances = 3,024 episodes:
  1. Fig 1 (phase1_fig1_low_rank_spectrum.png):
     SVD cumulative explained variance of double-centered residual R vs 1,000x column-wise
     permutation null (side-by-side: progress_score & cmu_score), with Rank 1..4 p-values.
  2. Fig 2 (phase1_fig2_residual_clusters.png):
     Family-ordered heatmap of 14 x 30 double-centered residual R (progress_score) +
     summary subplots (per-task best atomic patch diversity, sign-reversal rate, negative transfer).
  3. Fig 3 (phase1_fig3_active_onboarding.png):
     Zero target-task leakage onboarding curve over probe budget K in {1,2,3,4,5,6,8,10,15,25}
     comparing D-Optimal Active Anchor + MF (Ours) vs Random Anchor + MF (50 seeds),
     Global Popularity (K=0), Base-Score (1D), H0 Telemetry + MF, and Oracle across
     LOMO, 6-Family LOFO, and Strict Base-Arch LOFO.
  4. Fig 4 (phase1_fig4_cross_task_transfer.png):
     Grouped bar chart across LOMO, 6-Family LOFO, and Strict Base-Arch LOFO comparing all 8
     methods with 95% paired bootstrap CIs, Wilcoxon signed-rank p-values, NDCG@2, Regret, and
     Win/Tie/Loss counts.
  5. phase1_summary.json:
     Complete audit stats, primary (progress_score) & secondary (cmu_score) results,
     84-pair & 14-model bootstrap CIs / Wilcoxon p-values, All-Qwen 3-arch sensitivity,
     hyperparameter sensitivity (nested CV, fixed r=2, fixed r=3, unscaled Vt), and per-family
     breakdowns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

CORE_HARNESSES = [
    "H0_base",
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]

ATOMIC_PATCHES = [
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]

PATCH_SHORT = {
    "H1_lean_tool": "H1",
    "H2_guardrail_hook": "H2",
    "H3_plan_skeleton": "H3",
    "H4_compact_context": "H4",
    "H5_macro_tool": "H5",
}

PATCH_LABELS = {
    "H1": "H1 Lean-Tool",
    "H2": "H2 Guardrail",
    "H3": "H3 Plan-Skel",
    "H4": "H4 Compact-Ctx",
    "H5": "H5 Macro-Tool",
}

EXPECTED_MODELS = [
    "Qwen3-14B-AWQ",
    "Qwen3-8B",
    "Qwen3-8B-Int4",
    "Qwen3-4B",
    "Qwen3-1.7B",
    "Qwen2.5-14B-Int4",
    "Qwen2.5-7B-Instruct",
    "Qwen2.5-3B-Instruct",
    "xLAM-2-3b-fc-r",
    "Llama-xLAM-2-8b-fc-r",
    "Llama-3.1-8B-Instruct",
    "Llama-3.2-3B-Instruct",
    "Hermes-3-Llama-3.1-8B",
    "Ministral-8B-Instruct-2410",
]

MODEL_FAMILY_6 = {
    "Qwen3-14B-AWQ": "Qwen3",
    "Qwen3-8B": "Qwen3",
    "Qwen3-8B-Int4": "Qwen3",
    "Qwen3-4B": "Qwen3",
    "Qwen3-1.7B": "Qwen3",
    "Qwen2.5-14B-Int4": "Qwen2.5",
    "Qwen2.5-7B-Instruct": "Qwen2.5",
    "Qwen2.5-3B-Instruct": "Qwen2.5",
    "Llama-3.1-8B-Instruct": "Llama",
    "Llama-3.2-3B-Instruct": "Llama",
    "Hermes-3-Llama-3.1-8B": "Hermes",
    "Ministral-8B-Instruct-2410": "Mistral",
    "Llama-xLAM-2-8b-fc-r": "xLAM",
    "xLAM-2-3b-fc-r": "xLAM",
}

MODEL_ARCH_STRICT = {
    "Qwen3-14B-AWQ": "Qwen3-Base",
    "Qwen3-8B": "Qwen3-Base",
    "Qwen3-8B-Int4": "Qwen3-Base",
    "Qwen3-4B": "Qwen3-Base",
    "Qwen3-1.7B": "Qwen3-Base",
    "Qwen2.5-14B-Int4": "Qwen2.5-Base",
    "Qwen2.5-7B-Instruct": "Qwen2.5-Base",
    "Qwen2.5-3B-Instruct": "Qwen2.5-Base",
    "xLAM-2-3b-fc-r": "Qwen2.5-Base",
    "Llama-3.1-8B-Instruct": "Llama-Base",
    "Llama-3.2-3B-Instruct": "Llama-Base",
    "Hermes-3-Llama-3.1-8B": "Llama-Base",
    "Llama-xLAM-2-8b-fc-r": "Llama-Base",
    "Ministral-8B-Instruct-2410": "Mistral-Base",
}

MODEL_ARCH_ALL_QWEN = {
    "Qwen3-14B-AWQ": "All-Qwen",
    "Qwen3-8B": "All-Qwen",
    "Qwen3-8B-Int4": "All-Qwen",
    "Qwen3-4B": "All-Qwen",
    "Qwen3-1.7B": "All-Qwen",
    "Qwen2.5-14B-Int4": "All-Qwen",
    "Qwen2.5-7B-Instruct": "All-Qwen",
    "Qwen2.5-3B-Instruct": "All-Qwen",
    "xLAM-2-3b-fc-r": "All-Qwen",
    "Llama-3.1-8B-Instruct": "Llama-Base",
    "Llama-3.2-3B-Instruct": "Llama-Base",
    "Hermes-3-Llama-3.1-8B": "Llama-Base",
    "Llama-xLAM-2-8b-fc-r": "Llama-Base",
    "Ministral-8B-Instruct-2410": "Mistral-Base",
}

K_BUDGETS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 25]
RANK_GRID = [1, 2, 3, 4]
REG_GRID = [0.01, 0.05, 0.2, 0.5, 1.0, 2.0]


# =============================================================================
# 1. Data Loading & Alignment
# =============================================================================
def load_aligned_phase1(results_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    rows = []
    files = sorted(results_dir.glob("runs_*.jsonl"))
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df_raw = pd.DataFrame(rows)
    raw_count = len(df_raw)

    # Filter strictly to 6 core harnesses & deduplicate keeping last
    df = df_raw[df_raw["harness"].isin(CORE_HARNESSES)].copy()
    df = df.drop_duplicates(subset=["model", "task", "harness", "instance_id"], keep="last")

    # Keep models with all 6 tasks & all 6 core harnesses
    all_tasks = sorted(df["task"].unique())
    valid_models = []
    for m, g in df.groupby("model"):
        if g["task"].nunique() == len(all_tasks) and g["harness"].nunique() == len(CORE_HARNESSES):
            valid_models.append(m)
    df = df[df["model"].isin(valid_models)].copy()

    # Intersect (task, instance_id) across all valid models AND all 6 core harnesses
    common_pairs = None
    for m in sorted(valid_models):
        gm = df[df["model"] == m]
        inst_counts = gm.groupby(["task", "instance_id"])["harness"].nunique()
        pairs = set(inst_counts[inst_counts == len(CORE_HARNESSES)].index.tolist())
        common_pairs = pairs if common_pairs is None else (common_pairs & pairs)

    common_pairs = common_pairs or set()
    mask = [(t, iid) in common_pairs for t, iid in zip(df["task"], df["instance_id"])]
    df = df[mask].copy()

    model_order = [m for m in EXPECTED_MODELS if m in valid_models] + [
        m for m in sorted(valid_models) if m not in EXPECTED_MODELS
    ]
    tasks = sorted(df["task"].unique())

    audit = {
        "n_files": len(files),
        "raw_rows_loaded": int(raw_count),
        "n_models": int(len(model_order)),
        "models": model_order,
        "n_tasks": int(len(tasks)),
        "tasks": tasks,
        "n_harnesses": int(df["harness"].nunique()),
        "harnesses": CORE_HARNESSES,
        "n_common_instances": int(len(common_pairs)),
        "instances_per_task": {
            t: int(sum(1 for tt, _ in common_pairs if tt == t)) for t in tasks
        },
        "n_aligned_episodes": int(len(df)),
        "total_api_errors": int(df["api_errors"].sum()) if "api_errors" in df.columns else 0,
        "stop_reason_counts": {str(k): int(v) for k, v in df["stop_reason"].value_counts().items()},
        "mean_latency_s": round(float(df["latency_s"].mean()), 3) if "latency_s" in df.columns else None,
        "mean_steps": round(float(df["steps"].mean()), 3) if "steps" in df.columns else None,
    }
    return df, audit


def build_gain_matrix(
    df: pd.DataFrame, model_order: List[str], tasks: List[str], metric: str = "progress_score"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg = df.groupby(["model", "task", "harness"])[metric].mean().unstack("harness")
    gain_cols, raw_cols = {}, {}
    for t in tasks:
        for p in ATOMIC_PATCHES:
            col = f"{t}:{PATCH_SHORT[p]}"
            gain_cols[col] = [float(agg.loc[(m, t), p] - agg.loc[(m, t), "H0_base"]) for m in model_order]
            raw_cols[col] = [float(agg.loc[(m, t), p]) for m in model_order]

    G = pd.DataFrame(gain_cols, index=model_order)
    G_raw = pd.DataFrame(raw_cols, index=model_order)
    H0 = pd.DataFrame(
        {t: [float(agg.loc[(m, t), "H0_base"]) for m in model_order] for t in tasks},
        index=model_order,
    )

    M = G.values.astype(float)
    mu = M.mean()
    R_vals = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + mu
    R = pd.DataFrame(R_vals, index=model_order, columns=G.columns)
    return G, R, G_raw, H0


def build_task_h0_telemetry(df: pd.DataFrame, model_order: List[str], tasks: List[str]) -> Dict[str, pd.DataFrame]:
    """Per-task H0_base telemetry dictionary: task -> DataFrame(index=models, cols=features).
    Allows strictly zero target-task leakage by concatenating ONLY the 5 source tasks' frames!
    """
    h0 = df[df["harness"] == "H0_base"].copy()
    h0["is_overflow"] = (h0["stop_reason"] == "context_overflow").astype(float)
    h0["is_loop_abort"] = (h0["stop_reason"] == "loop_abort").astype(float)
    h0["is_max_steps"] = (h0["stop_reason"] == "max_steps").astype(float)

    per_task = {}
    for t in tasks:
        rows = {}
        ht = h0[h0["task"] == t]
        for m in model_order:
            gm = ht[ht["model"] == m]
            rows[m] = {
                f"{t}_base_prog": float(gm["progress_score"].mean()),
                f"{t}_base_cmu": float(gm["cmu_score"].mean()),
                f"{t}_steps": float(gm["steps"].mean()),
                f"{t}_tool_calls": float(gm["tool_calls"].mean()),
                f"{t}_tool_err": float(gm["tool_errors"].mean()),
                f"{t}_malformed": float(gm["malformed_tool_calls"].mean()),
                f"{t}_dup_loop": float(gm["dup_loop_calls"].mean()),
                f"{t}_overflow": float(gm["is_overflow"].mean()),
                f"{t}_loop_abort": float(gm["is_loop_abort"].mean()),
                f"{t}_max_steps": float(gm["is_max_steps"].mean()),
                f"{t}_prompt_tok": float(gm["prompt_tokens"].mean()) / 10000.0,
            }
        per_task[t] = pd.DataFrame.from_dict(rows, orient="index").loc[model_order]
    return per_task


# =============================================================================
# 2. SVD Low-Rank Test & Structural Diagnostics
# =============================================================================
def svd_explained_var(mat: np.ndarray) -> np.ndarray:
    _, s, _ = np.linalg.svd(mat, full_matrices=False)
    var = s ** 2
    tot = var.sum()
    return np.cumsum(var) / tot if tot > 1e-12 else np.zeros_like(var)


def permutation_svd_test(R: pd.DataFrame, n_perm: int = 1000, seed: int = 42) -> Dict:
    mat = R.values.astype(float)
    cum_real = svd_explained_var(mat)
    max_r = min(mat.shape[0] - 1, mat.shape[1] - 1)
    cum_real = cum_real[:max_r]

    rng = np.random.RandomState(seed)
    null_curves = np.zeros((n_perm, max_r), dtype=float)
    for b in range(n_perm):
        perm = mat.copy()
        for c in range(perm.shape[1]):
            rng.shuffle(perm[:, c])
        perm = perm - perm.mean(axis=1, keepdims=True) - perm.mean(axis=0, keepdims=True) + perm.mean()
        null_curves[b] = svd_explained_var(perm)[:max_r]

    null_mean = null_curves.mean(axis=0)
    null_lo = np.percentile(null_curves, 5, axis=0)
    null_hi = np.percentile(null_curves, 95, axis=0)
    p_vals_emp = {}
    p_vals_raw = {}
    exceed_counts = {}
    for r in range(1, min(7, max_r + 1)):
        cnt = int(np.sum(null_curves[:, r - 1] >= cum_real[r - 1] - 1e-12))
        exceed_counts[f"rank{r}"] = cnt
        p_vals_emp[f"rank{r}"] = round(float((cnt + 1) / (n_perm + 1)), 4)
        p_vals_raw[f"rank{r}"] = round(float(cnt / n_perm), 4)

    return {
        "max_rank": int(max_r),
        "cum_var": [round(float(x), 4) for x in cum_real],
        "null_mean": [round(float(x), 4) for x in null_mean],
        "null_p05": [round(float(x), 4) for x in null_lo],
        "null_p95": [round(float(x), 4) for x in null_hi],
        "exceed_counts": exceed_counts,
        "p_values_empirical": p_vals_emp,
        "p_values_raw": p_vals_raw,
        "n_perm": int(n_perm),
    }


def compute_structural_diagnostics(G: pd.DataFrame, R: pd.DataFrame, tasks: List[str]) -> Dict:
    cols = list(G.columns)

    sign_rev_any = []
    sign_rev_002 = []
    col_stats = {}
    for c in cols:
        v = G[c].values
        has_pos = bool(np.any(v > 1e-9))
        has_neg = bool(np.any(v < -1e-9))
        has_pos_002 = bool(np.any(v > 0.02))
        has_neg_002 = bool(np.any(v < -0.02))
        if has_pos and has_neg:
            sign_rev_any.append(c)
        if has_pos_002 and has_neg_002:
            sign_rev_002.append(c)
        col_stats[c] = {
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std()), 4),
            "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4),
            "n_pos": int(np.sum(v > 1e-9)),
            "n_neg": int(np.sum(v < -1e-9)),
            "n_zero": int(np.sum(np.abs(v) <= 1e-9)),
        }

    per_task_best = {}
    per_task_best_counts = {}
    for t in tasks:
        tcols = [f"{t}:{PATCH_SHORT[p]}" for p in ATOMIC_PATCHES]
        best_map = {}
        counts = {PATCH_SHORT[p]: 0 for p in ATOMIC_PATCHES}
        for m in G.index:
            vals = G.loc[m, tcols].values
            best_patch = tcols[int(np.argmax(vals))].split(":")[1]
            best_map[m] = best_patch
            counts[best_patch] += 1
        per_task_best[t] = best_map
        per_task_best_counts[t] = counts

    neg_transfers = 0
    neg_transfers_002 = 0
    regrets = []
    total_pairs = 0
    cross_fam_neg = 0
    cross_fam_total = 0
    for t in tasks:
        tcols = [f"{t}:{PATCH_SHORT[p]}" for p in ATOMIC_PATCHES]
        for m_src in G.index:
            src_best_i = int(np.argmax(G.loc[m_src, tcols].values))
            for m_tgt in G.index:
                if m_src == m_tgt:
                    continue
                total_pairs += 1
                tgt_vals = G.loc[m_tgt, tcols].values
                transferred_gain = float(tgt_vals[src_best_i])
                tgt_best = float(np.max(tgt_vals))
                regrets.append(tgt_best - transferred_gain)
                if transferred_gain < -1e-9:
                    neg_transfers += 1
                if transferred_gain < -0.02:
                    neg_transfers_002 += 1
                if MODEL_FAMILY_6[m_src] != MODEL_FAMILY_6[m_tgt]:
                    cross_fam_total += 1
                    if transferred_gain < -1e-9:
                        cross_fam_neg += 1

    cross_task_corrs = {}
    for i, t1 in enumerate(tasks):
        for t2 in tasks[i + 1 :]:
            v1 = R[[f"{t1}:{PATCH_SHORT[p]}" for p in ATOMIC_PATCHES]].values.flatten()
            v2 = R[[f"{t2}:{PATCH_SHORT[p]}" for p in ATOMIC_PATCHES]].values.flatten()
            rho, pv = spearmanr(v1, v2) if np.std(v1) > 1e-8 and np.std(v2) > 1e-8 else (0.0, 1.0)
            cross_task_corrs[f"{t1}_vs_{t2}"] = {"spearman_rho": round(float(rho), 3), "p_value": round(float(pv), 4)}

    return {
        "n_cols": len(cols),
        "sign_reversal_any_count": len(sign_rev_any),
        "sign_reversal_any_rate": round(len(sign_rev_any) / len(cols), 4),
        "sign_reversal_002_count": len(sign_rev_002),
        "sign_reversal_002_rate": round(len(sign_rev_002) / len(cols), 4),
        "sign_reversal_002_cols": sign_rev_002,
        "per_task_best_atomic_patch": per_task_best,
        "per_task_best_counts": per_task_best_counts,
        "distinct_best_patches_per_task": {
            t: int(sum(1 for v in c.values() if v > 0)) for t, c in per_task_best_counts.items()
        },
        "pairwise_transfer_total": int(total_pairs),
        "pairwise_negative_transfer_rate": round(neg_transfers / total_pairs, 4),
        "pairwise_negative_transfer_002_rate": round(neg_transfers_002 / total_pairs, 4),
        "cross_family_negative_transfer_rate": round(cross_fam_neg / cross_fam_total, 4),
        "pairwise_transfer_mean_regret": round(float(np.mean(regrets)), 4),
        "pairwise_transfer_positive_regret_rate": round(float(np.mean(np.array(regrets) > 0.02)), 4),
        "column_stats": col_stats,
        "cross_task_residual_corrs": cross_task_corrs,
    }


# =============================================================================
# 3. Zero-Leakage Cold-Start & D-Optimal Active Anchor Onboarding MF
# =============================================================================
def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 2) -> float:
    rel = y_true - y_true.min() + 1e-6
    order_pred = np.argsort(-y_pred, kind="mergesort")[:k]
    order_ideal = np.argsort(-rel, kind="mergesort")[:k]
    dcg = sum(rel[idx] / np.log2(rank + 2) for rank, idx in enumerate(order_pred))
    idcg = sum(rel[idx] / np.log2(rank + 2) for rank, idx in enumerate(order_ideal))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def fit_mf_basis(G_tr: np.ndarray, scaled: bool = True) -> Dict:
    """Fit SVD basis strictly on training models G_tr (n_tr x 30)."""
    n_tr = G_tr.shape[0]
    col_bias = G_tr.mean(axis=0)
    row_bias = G_tr.mean(axis=1)
    mu = float(G_tr.mean())
    R_tr = G_tr - row_bias[:, None] - col_bias[None, :] + mu
    U, S, Vt = np.linalg.svd(R_tr, full_matrices=False)
    sigma_b = max(float(np.std(row_bias - mu)), 1e-4)
    return {
        "n_tr": n_tr,
        "col_bias": col_bias,
        "mu": mu,
        "U": U,
        "S": S,
        "Vt": Vt,
        "sigma_b": sigma_b,
        "scaled": scaled,
    }


def get_item_matrix(basis: Dict, rank: int) -> np.ndarray:
    r = min(rank, len(basis["S"]))
    if basis["scaled"]:
        scales = basis["S"][:r] / np.sqrt(basis["n_tr"])
        return basis["Vt"][:r, :].T * scales[None, :]
    return basis["Vt"][:r, :].T


def greedy_d_optimal_order(V_r: np.ndarray, candidate_idxs: List[int], reg: float) -> List[int]:
    """Greedy D-optimal anchor ordering maximizing log det(reg * I_r + sum_{j in S} v_j v_j^T)
    strictly over `candidate_idxs` (source-task columns only)."""
    r = V_r.shape[1]
    A_inv = np.eye(r, dtype=float) / max(reg, 1e-8)
    remaining = list(candidate_idxs)
    selected = []
    while remaining:
        V_cand = V_r[remaining]
        scores = np.einsum("ij,jk,ik->i", V_cand, A_inv, V_cand)
        best_pos = int(np.argmax(scores))
        best_idx = remaining.pop(best_pos)
        selected.append(best_idx)
        v = V_r[best_idx]
        Av = A_inv @ v
        denom = 1.0 + float(v @ Av)
        A_inv = A_inv - np.outer(Av, Av) / denom
    return selected


def predict_mf_from_anchors(
    basis: Dict,
    y_test_full: np.ndarray,
    anchor_idxs: List[int],
    target_idxs: List[int],
    rank: int,
    reg: float,
) -> np.ndarray:
    """Predict target_idxs gains using ONLY observed `anchor_idxs` from source tasks.
    Jointly regularizes scalar model offset + latent factor u_m via Empirical-Bayes ridge.
    """
    col_bias = basis["col_bias"]
    V_r = get_item_matrix(basis, rank)
    r = V_r.shape[1]
    sigma_b = basis["sigma_b"]

    y_obs = y_test_full[anchor_idxs] - col_bias[anchor_idxs]
    if basis["scaled"]:
        Phi_obs = np.column_stack([np.full(len(anchor_idxs), sigma_b), V_r[anchor_idxs]])
        lhs = Phi_obs.T @ Phi_obs + reg * np.eye(1 + r)
        rhs = Phi_obs.T @ y_obs
        theta = np.linalg.solve(lhs, rhs)
        delta_hat = sigma_b * theta[0]
        u_hat = theta[1:]
        return col_bias[target_idxs] + delta_hat + V_r[target_idxs] @ u_hat
    else:
        y_c = (y_obs - y_obs.mean()) if len(anchor_idxs) >= 2 else y_obs
        V_obs = V_r[anchor_idxs]
        u_hat = np.linalg.solve(V_obs.T @ V_obs + reg * np.eye(r), V_obs.T @ y_c)
        return col_bias[target_idxs] + V_r[target_idxs] @ u_hat


def predict_inductive_ridge_mf(
    X_tr: np.ndarray, G_tr_all: np.ndarray, X_te: np.ndarray, target_idxs: List[int], rank: int = 2
) -> np.ndarray:
    """Standardize non-constant features on train only, project into train Bias-MF latent space via RidgeCV.
    Strictly zero target-task columns in X_tr / X_te.
    """
    col_bias = G_tr_all.mean(axis=0)
    stds = X_tr.std(axis=0)
    keep = stds > 1e-8
    if not np.any(keep):
        return col_bias[target_idxs].copy()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[:, keep])
    X_te_s = scaler.transform(X_te[:, keep])

    mu_tr = G_tr_all.mean()
    R_tr = G_tr_all - G_tr_all.mean(axis=1, keepdims=True) - col_bias[None, :] + mu_tr
    U_tr, S_tr, Vt_tr = np.linalg.svd(R_tr, full_matrices=False)
    r = min(rank, len(S_tr))
    U_lat = U_tr[:, :r] * S_tr[:r]
    V_lat = Vt_tr[:r, :]

    mapper = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(X_tr_s, U_lat)
    u_hat = np.atleast_1d(mapper.predict(X_te_s)[0])
    return col_bias[target_idxs] + (u_hat @ V_lat[:, target_idxs])


def get_train_models(models: List[str], m_test: str, mode: str) -> List[str]:
    if mode == "LOMO":
        return [m for m in models if m != m_test]
    elif mode == "LOFO_6fam":
        fam = MODEL_FAMILY_6[m_test]
        return [m for m in models if MODEL_FAMILY_6[m] != fam]
    elif mode == "LOFO_strict_arch":
        arch = MODEL_ARCH_STRICT[m_test]
        return [m for m in models if MODEL_ARCH_STRICT[m] != arch]
    elif mode == "LOFO_all_qwen":
        arch = MODEL_ARCH_ALL_QWEN[m_test]
        return [m for m in models if MODEL_ARCH_ALL_QWEN[m] != arch]
    raise ValueError(f"Unknown split mode: {mode}")


def select_hyperparams_nested_cv(
    G_tr_df: pd.DataFrame,
    source_idxs: List[int],
    target_idxs: List[int],
    k_list: List[int],
    mode_anchor: str = "active",
    scaled: bool = True,
    n_inner_rand_seeds: int = 5,
) -> Dict[int, Tuple[int, float]]:
    """Strict nested train-only LOMO CV inside G_tr_df to select (rank, reg) for each K.
    Zero access to m_test! Vectorized over REG_GRID for ~25x speedup with identical math.
    """
    tr_models = list(G_tr_df.index)
    G_tr_vals = G_tr_df.values
    n_tr = len(tr_models)
    n_reg = len(REG_GRID)
    reg_arr = np.asarray(REG_GRID, dtype=float)

    inner_bases = []
    for i_val in range(n_tr):
        mask = np.ones(n_tr, dtype=bool)
        mask[i_val] = False
        inner_bases.append(fit_mf_basis(G_tr_vals[mask], scaled=scaled))

    if mode_anchor == "random":
        rng_in = np.random.RandomState(12345)
        inner_rand_orders = [
            [list(rng_in.permutation(source_idxs)) for _ in range(n_inner_rand_seeds)]
            for _ in range(n_tr)
        ]

    score_acc = {(r, reg, k): [0.0, 0.0] for r in RANK_GRID for reg in REG_GRID for k in k_list}

    for i_val in range(n_tr):
        basis = inner_bases[i_val]
        col_bias = basis["col_bias"]
        cb_tgt = col_bias[target_idxs]
        sigma_b = basis["sigma_b"]
        y_val_full = G_tr_vals[i_val]
        y_true = y_val_full[target_idxs]
        y_res_full = y_val_full - col_bias

        for r in RANK_GRID:
            V_r = get_item_matrix(basis, r)
            r_eff = V_r.shape[1]
            V_tgt = V_r[target_idxs]  # (5, r_eff)
            dim = 1 + r_eff
            eye_batch = reg_arr[:, None, None] * np.eye(dim)[None, :, :]  # (n_reg, dim, dim)

            if mode_anchor == "active":
                for reg in REG_GRID:
                    order = greedy_d_optimal_order(V_r, source_idxs, reg)
                    # Build Phi once for the full 25-anchor order
                    Phi_all = np.column_stack([np.full(len(order), sigma_b), V_r[order]])
                    y_all = y_res_full[order]
                    eye_r = reg * np.eye(dim)
                    for k in k_list:
                        Phi_k = Phi_all[:k]
                        y_k = y_all[:k]
                        theta = np.linalg.solve(Phi_k.T @ Phi_k + eye_r, Phi_k.T @ y_k)
                        pred = cb_tgt + sigma_b * theta[0] + V_tgt @ theta[1:]
                        acc = score_acc[(r, reg, k)]
                        acc[0] += float(y_true[int(np.argmax(pred))])
                        acc[1] -= float(np.mean((y_true - pred) ** 2))
            else:
                for ord_s in inner_rand_orders[i_val]:
                    Phi_all = np.column_stack([np.full(len(ord_s), sigma_b), V_r[ord_s]])
                    y_all = y_res_full[ord_s]
                    for k in k_list:
                        Phi_k = Phi_all[:k]
                        y_k = y_all[:k]
                        gram = Phi_k.T @ Phi_k  # (dim, dim)
                        rhs = Phi_k.T @ y_k     # (dim,)
                        # Solve for all 6 reg values at once: (n_reg, dim)
                        lhs_b = gram[None, :, :] + eye_batch
                        rhs_b = np.broadcast_to(rhs, (n_reg, dim))
                        thetas = np.linalg.solve(lhs_b, rhs_b[..., None])[..., 0]  # (n_reg, dim)
                        preds = cb_tgt[None, :] + sigma_b * thetas[:, 0:1] + thetas[:, 1:] @ V_tgt.T  # (n_reg, 5)
                        best_idxs = np.argmax(preds, axis=1)
                        top1s = y_true[best_idxs]
                        mses = np.mean((preds - y_true[None, :]) ** 2, axis=1)
                        for j_reg, reg in enumerate(REG_GRID):
                            acc = score_acc[(r, reg, k)]
                            acc[0] += float(top1s[j_reg]) / n_inner_rand_seeds
                            acc[1] -= float(mses[j_reg]) / n_inner_rand_seeds

    best_by_k: Dict[int, Tuple[int, float]] = {}
    for k in k_list:
        best_cfg = None
        best_tuple = None
        for r in RANK_GRID:
            for reg in REG_GRID:
                s0, s1 = score_acc[(r, reg, k)]
                tup = (round(s0, 9), round(s1, 9))
                if best_tuple is None or tup > best_tuple:
                    best_tuple = tup
                    best_cfg = (r, reg)
        best_by_k[k] = best_cfg
    return best_by_k


def evaluate_split_mode(
    G: pd.DataFrame,
    H0: pd.DataFrame,
    telem_by_task: Dict[str, pd.DataFrame],
    tasks: List[str],
    mode: str,
    n_rand_seeds: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Run strict zero-leakage evaluation for one split mode across all 14 models x 6 tasks."""
    models = list(G.index)
    cols = list(G.columns)

    cv_cache_active: Dict[Tuple[Tuple[str, ...], str], Dict[int, Tuple[int, float]]] = {}
    cv_cache_random: Dict[Tuple[Tuple[str, ...], str], Dict[int, Tuple[int, float]]] = {}

    bar_records = []
    curve_records = []
    hp_chosen_log = []

    for m_test in models:
        train_models = get_train_models(models, m_test, mode)
        tr_key = tuple(train_models)
        G_tr_df = G.loc[train_models]
        G_tr = G_tr_df.values
        G_te = G.loc[m_test].values
        basis_scaled = fit_mf_basis(G_tr, scaled=True)
        basis_unscaled = fit_mf_basis(G_tr, scaled=False)
        col_bias = basis_scaled["col_bias"]

        for t_idx, t in enumerate(tasks):
            target_idxs = [i for i, c in enumerate(cols) if c.startswith(f"{t}:")]
            source_idxs = [i for i, c in enumerate(cols) if not c.startswith(f"{t}:")]
            source_tasks = [st for st in tasks if st != t]

            y_true = G_te[target_idxs]
            oracle_best = float(np.max(y_true))
            rand_mean = float(np.mean(y_true))
            rand_ndcg2 = float(
                np.mean([ndcg_at_k(y_true, np.random.RandomState(s).randn(len(y_true)), 2) for s in range(50)])
            )

            # --- Baselines (STRICTLY ZERO TARGET-TASK LEAKAGE) ---
            pred_pop = col_bias[target_idxs].copy()

            b_src_tr = H0.loc[train_models, source_tasks].mean(axis=1).values.reshape(-1, 1)
            b_src_te = np.array([[float(H0.loc[m_test, source_tasks].mean())]])
            pred_base1d = predict_inductive_ridge_mf(b_src_tr, G_tr, b_src_te, target_idxs, rank=1)

            X_tel_src = pd.concat([telem_by_task[st] for st in source_tasks], axis=1)
            pred_telem = predict_inductive_ridge_mf(
                X_tel_src.loc[train_models].values, G_tr, X_tel_src.loc[[m_test]].values, target_idxs, rank=2
            )

            # --- Nested Train-Only CV ---
            cache_k = (tr_key, t)
            if cache_k not in cv_cache_active:
                cv_cache_active[cache_k] = select_hyperparams_nested_cv(
                    G_tr_df, source_idxs, target_idxs, K_BUDGETS, mode_anchor="active", scaled=True
                )
                cv_cache_random[cache_k] = select_hyperparams_nested_cv(
                    G_tr_df, source_idxs, target_idxs, K_BUDGETS, mode_anchor="random", scaled=True
                )
            best_act = cv_cache_active[cache_k]
            best_rnd = cv_cache_random[cache_k]

            act_orders = {}
            for r_c, reg_c in set(best_act.values()) | {(2, 0.2), (3, 0.2)}:
                V_r = get_item_matrix(basis_scaled, r_c)
                act_orders[(r_c, reg_c)] = greedy_d_optimal_order(V_r, source_idxs, reg_c)
            V_r_unsc = get_item_matrix(basis_unscaled, 2)
            act_order_unsc = greedy_d_optimal_order(V_r_unsc, source_idxs, 0.05)

            seed_base = (models.index(m_test) * 100 + t_idx) * 1000
            rand_orders = [
                list(np.random.RandomState(seed_base + s).permutation(source_idxs))
                for s in range(n_rand_seeds)
            ]

            act_k5_rec = (0.0, 0.0, 0.0)
            rnd_k5_rec = (0.0, 0.0, 0.0)
            ct_k25_rec = (0.0, 0.0, 0.0)

            for k in K_BUDGETS:
                r_a, reg_a = best_act[k]
                if k == 5:
                    hp_chosen_log.append({"model": m_test, "task": t, "r": r_a, "reg": reg_a})
                pred_act = predict_mf_from_anchors(
                    basis_scaled, G_te, act_orders[(r_a, reg_a)][:k], target_idxs, r_a, reg_a
                )
                act_top1 = float(y_true[int(np.argmax(pred_act))])
                act_ndcg = ndcg_at_k(y_true, pred_act, 2)

                pred_r2 = predict_mf_from_anchors(
                    basis_scaled, G_te, act_orders[(2, 0.2)][:k], target_idxs, 2, 0.2
                )
                pred_r3 = predict_mf_from_anchors(
                    basis_scaled, G_te, act_orders[(3, 0.2)][:k], target_idxs, 3, 0.2
                )
                pred_unsc = predict_mf_from_anchors(
                    basis_unscaled, G_te, act_order_unsc[:k], target_idxs, 2, 0.05
                )

                r_rn, reg_rn = best_rnd[k]
                rnd_gains, rnd_ndcgs = [], []
                for ord_s in rand_orders:
                    pr = predict_mf_from_anchors(basis_scaled, G_te, ord_s[:k], target_idxs, r_rn, reg_rn)
                    rnd_gains.append(float(y_true[int(np.argmax(pr))]))
                    rnd_ndcgs.append(ndcg_at_k(y_true, pr, 2))
                rnd_top1 = float(np.mean(rnd_gains))
                rnd_ndcg = float(np.mean(rnd_ndcgs))

                curve_records.append({
                    "mode": mode,
                    "model": m_test,
                    "family": MODEL_FAMILY_6[m_test],
                    "task": t,
                    "K": k,
                    "active_top1": act_top1,
                    "active_regret": oracle_best - act_top1,
                    "active_ndcg2": act_ndcg,
                    "random_anchor_top1": rnd_top1,
                    "random_anchor_regret": oracle_best - rnd_top1,
                    "random_anchor_ndcg2": rnd_ndcg,
                    "fixed_r2_top1": float(y_true[int(np.argmax(pred_r2))]),
                    "fixed_r3_top1": float(y_true[int(np.argmax(pred_r3))]),
                    "unscaled_r2_top1": float(y_true[int(np.argmax(pred_unsc))]),
                })

                if k == 5:
                    act_k5_rec = (act_top1, oracle_best - act_top1, act_ndcg)
                    rnd_k5_rec = (rnd_top1, oracle_best - rnd_top1, rnd_ndcg)
                if k == 25:
                    ct_k25_rec = (act_top1, oracle_best - act_top1, act_ndcg)

            method_rows = [
                ("Random", rand_mean, oracle_best - rand_mean, rand_ndcg2),
                ("Base-Score (1D)", float(y_true[int(np.argmax(pred_base1d))]), oracle_best - float(y_true[int(np.argmax(pred_base1d))]), ndcg_at_k(y_true, pred_base1d, 2)),
                ("Global Popularity", float(y_true[int(np.argmax(pred_pop))]), oracle_best - float(y_true[int(np.argmax(pred_pop))]), ndcg_at_k(y_true, pred_pop, 2)),
                ("H0 Telemetry + MF", float(y_true[int(np.argmax(pred_telem))]), oracle_best - float(y_true[int(np.argmax(pred_telem))]), ndcg_at_k(y_true, pred_telem, 2)),
                ("Random Anchor (K=5) + MF", rnd_k5_rec[0], rnd_k5_rec[1], rnd_k5_rec[2]),
                ("Active Anchor (K=5) + MF", act_k5_rec[0], act_k5_rec[1], act_k5_rec[2]),
                ("Cross-Task MF (K=25)", ct_k25_rec[0], ct_k25_rec[1], ct_k25_rec[2]),
                ("Oracle", oracle_best, 0.0, 1.0),
            ]
            for mname, t1, reg_v, nd_v in method_rows:
                bar_records.append({
                    "mode": mode,
                    "model": m_test,
                    "family": MODEL_FAMILY_6[m_test],
                    "task": t,
                    "method": mname,
                    "top1_gain": t1,
                    "regret": reg_v,
                    "ndcg2": nd_v,
                })

    bar_df = pd.DataFrame(bar_records)
    curve_df = pd.DataFrame(curve_records)
    hp_df = pd.DataFrame(hp_chosen_log)
    hp_summary = {
        "r_counts_at_K5": {str(k): int(v) for k, v in hp_df["r"].value_counts().sort_index().items()},
        "reg_counts_at_K5": {str(k): int(v) for k, v in hp_df["reg"].value_counts().sort_index().items()},
    }
    return bar_df, curve_df, hp_summary


# =============================================================================
# 4. Paired Statistical Tests & 10,000x Bootstrap CIs
# =============================================================================
def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean_diff = float(np.mean(diff))
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(n - wins - losses)

    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        p_wilcox = 1.0
    else:
        try:
            _, p_w = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
            p_wilcox = float(p_w)
        except Exception:
            p_wilcox = 1.0

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": int(n),
        "mean_diff": round(mean_diff, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "wilcoxon_p": round(p_wilcox, 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def summarize_mode_stats(bar_df: pd.DataFrame, curve_df: pd.DataFrame) -> Dict:
    method_order = [
        "Random",
        "Base-Score (1D)",
        "Global Popularity",
        "H0 Telemetry + MF",
        "Random Anchor (K=5) + MF",
        "Active Anchor (K=5) + MF",
        "Cross-Task MF (K=25)",
        "Oracle",
    ]
    piv = bar_df.pivot(index=["model", "task"], columns="method", values="top1_gain")
    piv_model = bar_df.groupby(["model", "method"])["top1_gain"].mean().unstack("method")
    summary_tbl = bar_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(method_order)

    methods_out = {}
    for m in method_order:
        row = summary_tbl.loc[m]
        entry = {
            "top1_gain": round(float(row["top1_gain"]), 4),
            "regret": round(float(row["regret"]), 4),
            "ndcg2": round(float(row["ndcg2"]), 4),
            "vs_global_pop_84pairs": paired_stats(piv[m].values, piv["Global Popularity"].values),
            "vs_global_pop_14models": paired_stats(piv_model[m].values, piv_model["Global Popularity"].values),
            "vs_base1d_84pairs": paired_stats(piv[m].values, piv["Base-Score (1D)"].values),
            "vs_base1d_14models": paired_stats(piv_model[m].values, piv_model["Base-Score (1D)"].values),
        }
        if m == "Active Anchor (K=5) + MF":
            entry["vs_random_k5_84pairs"] = paired_stats(piv[m].values, piv["Random Anchor (K=5) + MF"].values)
            entry["vs_random_k5_14models"] = paired_stats(piv_model[m].values, piv_model["Random Anchor (K=5) + MF"].values)
        methods_out[m] = entry

    curve_out = {}
    for k, gk in curve_df.groupby("K"):
        gk_m = gk.groupby("model")[["active_top1", "random_anchor_top1"]].mean()
        curve_out[str(int(k))] = {
            "active_top1": round(float(gk["active_top1"].mean()), 4),
            "active_regret": round(float(gk["active_regret"].mean()), 4),
            "active_ndcg2": round(float(gk["active_ndcg2"].mean()), 4),
            "random_anchor_top1": round(float(gk["random_anchor_top1"].mean()), 4),
            "random_anchor_regret": round(float(gk["random_anchor_regret"].mean()), 4),
            "random_anchor_ndcg2": round(float(gk["random_anchor_ndcg2"].mean()), 4),
            "fixed_r2_top1": round(float(gk["fixed_r2_top1"].mean()), 4),
            "fixed_r3_top1": round(float(gk["fixed_r3_top1"].mean()), 4),
            "unscaled_r2_top1": round(float(gk["unscaled_r2_top1"].mean()), 4),
            "active_vs_random_84pairs": paired_stats(gk["active_top1"].values, gk["random_anchor_top1"].values),
            "active_vs_random_14models": paired_stats(gk_m["active_top1"].values, gk_m["random_anchor_top1"].values),
        }

    fam_tbl = bar_df.groupby(["family", "method"])["top1_gain"].mean().unstack("method")[method_order].round(4)
    task_tbl = bar_df.groupby(["task", "method"])["top1_gain"].mean().unstack("method")[method_order].round(4)

    return {
        "methods": methods_out,
        "onboarding_curve": curve_out,
        "per_family_top1_gain": fam_tbl.to_dict(orient="index"),
        "per_task_top1_gain": task_tbl.to_dict(orient="index"),
    }


# =============================================================================
# 5. Publication-Grade Figures (Fig 1 - Fig 4)
# =============================================================================
def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
    })


def plot_fig1_low_rank(svd_prog: Dict, svd_cmu: Dict, out_path: Path):
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)
    configs = [
        (axes[0], svd_prog, "Fig 1a. Residual R Spectrum — Progress Score (Primary)", "#1565c0"),
        (axes[1], svd_cmu, "Fig 1b. Residual R Spectrum — Strict CMU Score (Secondary)", "#00695c"),
    ]
    for ax, svd, title, color in configs:
        ranks = np.arange(1, svd["max_rank"] + 1)
        real = np.array(svd["cum_var"]) * 100.0
        nmean = np.array(svd["null_mean"]) * 100.0
        nlo = np.array(svd["null_p05"]) * 100.0
        nhi = np.array(svd["null_p95"]) * 100.0

        ax.plot(ranks, real, "o-", color=color, lw=2.5, ms=6.5, label="Observed Residual R (14 × 30)", zorder=4)
        ax.plot(ranks, nmean, "--", color="#555555", lw=1.8, label="Column Permutation Null (Mean)", zorder=3)
        ax.fill_between(ranks, nlo, nhi, color="#b0bec5", alpha=0.45, label="Null 5%–95% Band (1,000×)", zorder=2)

        for idx, r_i in enumerate([1, 2, 3, 4]):
            if r_i <= len(real):
                pv = svd["p_values_empirical"][f"rank{r_i}"]
                p_str = "p < 0.001" if svd["exceed_counts"][f"rank{r_i}"] == 0 else f"p = {pv:.3f}"
                y_val = real[r_i - 1]
                # Well-separated callout positions guaranteed clear of curve & dots
                if r_i == 1:
                    xy_txt = (1.35, max(5.0, y_val - 22.0))
                elif r_i == 2:
                    xy_txt = (3.4, max(12.0, y_val - 24.0))
                elif r_i == 3:
                    xy_txt = (1.3, min(99.0, y_val + 17.0))
                else:
                    xy_txt = (5.8, max(22.0, y_val - 20.0))
                ax.annotate(
                    f"R{r_i}: {y_val:.1f}%\n({p_str})",
                    xy=(r_i, y_val),
                    xytext=xy_txt,
                    fontsize=8.1,
                    fontweight="bold",
                    color=color,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.95, lw=0.8),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
                    zorder=6,
                )

        ax.set_xlabel("Rank r (Latent Interaction Factors)")
        ax.set_ylabel("Cumulative Explained Variance (%)")
        ax.set_title(title)
        ax.set_xticks(ranks)
        ax.set_xlim(0.6, svd["max_rank"] + 0.4)
        ax.set_ylim(0, 109)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Phase 1 Low-Rank Validation: De-biased Model × (Task, Patch) Residual R (3,024 Aligned Episodes)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_residual_clusters(
    R: pd.DataFrame, diag: Dict, tasks: List[str], out_path: Path
):
    set_pub_style()
    fig = plt.figure(figsize=(19.2, 8.4), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1.0], height_ratios=[1.2, 1.0], wspace=0.24, hspace=0.62)

    ax_hm = fig.add_subplot(gs[:, 0])
    fam_order = ["Qwen3", "Qwen2.5", "xLAM", "Llama", "Hermes", "Mistral"]
    ordered_models = []
    fam_boundaries = []
    cur = 0
    for fam in fam_order:
        f_models = [m for m in R.index if MODEL_FAMILY_6[m] == fam]
        ordered_models.extend(f_models)
        cur += len(f_models)
        fam_boundaries.append((fam, cur - len(f_models), cur))

    R_ord = R.loc[ordered_models]
    vmax = max(0.20, float(np.percentile(np.abs(R_ord.values), 98)))

    sns.heatmap(
        R_ord,
        ax=ax_hm,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        annot=True,
        fmt="+.2f",
        annot_kws={"size": 6.2},
        linewidths=0.35,
        linecolor="#eeeeee",
        cbar_kws={"label": "De-biased Residual R (progress_score)", "shrink": 0.85, "pad": 0.015},
    )

    for x in range(5, R_ord.shape[1], 5):
        ax_hm.axvline(x, color="#222222", lw=1.6)
    for fam, start, end in fam_boundaries[:-1]:
        ax_hm.axhline(end, color="#222222", lw=1.6)

    short_x = [c.split(":")[1] for c in R_ord.columns]
    ax_hm.set_xticklabels(short_x, rotation=0, fontsize=7.6)
    ax_hm.set_yticklabels([f"[{MODEL_FAMILY_6[m]}] {m}" for m in ordered_models], rotation=0, fontsize=8.3)

    for t_i, t in enumerate(tasks):
        ax_hm.text(
            t_i * 5 + 2.5,
            -0.35,
            t,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#111111",
        )
    ax_hm.set_title("Fig 2a. Family-Ordered Model × (Task, Patch) De-biased Residual R (14 × 30)", pad=24)

    ax_div = fig.add_subplot(gs[0, 1])
    patch_keys = ["H1", "H2", "H3", "H4", "H5"]
    patch_colors = ["#42a5f5", "#ef5350", "#ffa726", "#ab47bc", "#26a69a"]
    y_pos = np.arange(len(tasks))
    left = np.zeros(len(tasks))
    for p_key, col in zip(patch_keys, patch_colors):
        vals = np.array([diag["per_task_best_counts"][t][p_key] for t in tasks], dtype=float)
        ax_div.barh(y_pos, vals, left=left, color=col, height=0.62, label=PATCH_LABELS[p_key], edgecolor="white", lw=0.6)
        for i, v in enumerate(vals):
            if v >= 2:
                ax_div.text(left[i] + v / 2.0, y_pos[i], f"{int(v)}", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        left += vals
    ax_div.set_yticks(y_pos)
    ax_div.set_yticklabels(tasks, fontsize=8.8)
    ax_div.set_xlabel("# Models Achieving Best Gain (out of 14)")
    ax_div.set_xlim(0, 14.3)
    ax_div.set_title("Fig 2b. Per-Task Optimal Atomic Patch Diversity")
    ax_div.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=7.6, columnspacing=0.8, handletextpad=0.4)
    ax_div.grid(axis="x", alpha=0.25)

    ax_nt = fig.add_subplot(gs[1, 1])
    metric_names = [
        "Cols w/ Sign Reversal\n(pos > 0 & neg < 0)",
        "Cols w/ Strong Reversal\n(> +0.02 & < −0.02)",
        "Pairwise Transfer\nRegret > 0.02",
        "Pairwise Negative\nTransfer (Gain < 0)",
        "Cross-Family Negative\nTransfer (Gain < 0)",
    ]
    metric_vals = [
        diag["sign_reversal_any_rate"] * 100.0,
        diag["sign_reversal_002_rate"] * 100.0,
        diag["pairwise_transfer_positive_regret_rate"] * 100.0,
        diag["pairwise_negative_transfer_rate"] * 100.0,
        diag["cross_family_negative_transfer_rate"] * 100.0,
    ]
    bar_cols = ["#1e88e5", "#3949ab", "#fb8c00", "#e53935", "#b71c1c"]
    yp = np.arange(len(metric_names))
    bars = ax_nt.barh(yp, metric_vals, color=bar_cols, height=0.60)
    ax_nt.set_yticks(yp)
    ax_nt.set_yticklabels(metric_names, fontsize=8.0)
    ax_nt.invert_yaxis()
    ax_nt.set_xlim(0, 114)
    ax_nt.set_xlabel("Percentage (%)")
    ax_nt.set_title("Fig 2c. Sign-Reversal & Cross-Model Negative Transfer")
    ax_nt.grid(axis="x", alpha=0.25)
    for bar, v in zip(bars, metric_vals):
        ax_nt.text(v + 1.8, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_active_onboarding(
    results_by_mode: Dict[str, Dict], out_path: Path
):
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.5), dpi=180, sharey=True)
    panels = [
        ("LOMO", "Fig 3a. LOMO (Leave-One-Model-Out)"),
        ("LOFO_6fam", "Fig 3b. 6-Family LOFO (Unseen Family)"),
        ("LOFO_strict_arch", "Fig 3c. Strict Base-Arch LOFO (4 Macro-Archs)"),
    ]

    ks = K_BUDGETS
    x_pos = np.arange(len(ks))

    for ax_i, (ax, (mode, title)) in enumerate(zip(axes, panels)):
        res = results_by_mode[mode]
        curve = res["onboarding_curve"]
        meths = res["methods"]

        act_y = [curve[str(k)]["active_top1"] for k in ks]
        fix_y = [curve[str(k)]["fixed_r2_top1"] for k in ks]
        rnd_y = [curve[str(k)]["random_anchor_top1"] for k in ks]
        pop_y = meths["Global Popularity"]["top1_gain"]
        b1d_y = meths["Base-Score (1D)"]["top1_gain"]
        tel_y = meths["H0 Telemetry + MF"]["top1_gain"]
        ora_y = meths["Oracle"]["top1_gain"]

        ax.plot(x_pos, act_y, "o-", color="#00695c", lw=2.5, ms=6.0, label="D-Optimal Active + MF (Nested CV)", zorder=5)
        ax.plot(x_pos, fix_y, "^:", color="#00897b", lw=1.9, ms=5.2, alpha=0.85, label="D-Optimal Active + MF (Fixed r=2, λ=0.2)", zorder=4)
        ax.plot(x_pos, rnd_y, "s--", color="#5c6bc0", lw=1.9, ms=5.0, label="Random Anchor + MF (50 seeds)", zorder=4)

        ax.axhline(ora_y, color="#2e7d32", ls=":", lw=1.8, label="Oracle (Best Atomic Patch)")
        ax.axhline(pop_y, color="#d32f2f", ls="-.", lw=1.8, label="Global Popularity (K=0)")
        ax.axhline(b1d_y, color="#ef6c00", ls="--", lw=1.4, alpha=0.9, label="Base-Score (1D)")
        ax.axhline(tel_y, color="#8e24aa", ls=":", lw=1.5, alpha=0.9, label="H0 Telemetry + MF")

        # Clean inline value tags on right edge of reference lines
        ax.text(len(ks) - 0.85, ora_y - 0.006, f"Oracle {ora_y:+.3f}", ha="right", va="top", fontsize=7.6, color="#2e7d32", fontweight="bold")
        ax.text(len(ks) - 0.85, pop_y + 0.003, f"Pop {pop_y:+.3f}", ha="right", va="bottom", fontsize=7.6, color="#d32f2f", fontweight="bold")

        k5_idx = ks.index(5)
        ax.scatter([k5_idx], [act_y[k5_idx]], s=85, color="#004d40", zorder=6)
        ax.annotate(
            f"CV K=5: {act_y[k5_idx]:+.3f}",
            xy=(k5_idx, act_y[k5_idx]),
            xytext=(k5_idx + 0.55, act_y[k5_idx] + 0.022),
            fontsize=7.8,
            fontweight="bold",
            color="#004d40",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#004d40", alpha=0.9, lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#004d40", lw=0.8),
            zorder=7,
        )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Source-Task Anchor Probe Budget K (out of 25)")
        ax.set_title(title)
        ax.set_ylim(0.050, 0.175)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Mean Top-1 Recommended Patch Gain (progress_score)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=4,
        fontsize=8.3,
        frameon=True,
    )
    fig.suptitle(
        "Phase 1 Active Cold-Start Onboarding Curve (Strictly Zero Target-Task Leakage, 14 Models × 6 Tasks)",
        fontsize=12.5, fontweight="bold", y=1.00,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_cross_task_transfer(
    results_by_mode: Dict[str, Dict], out_path: Path
):
    set_pub_style()
    method_order = [
        "Random",
        "Base-Score (1D)",
        "Global Popularity",
        "H0 Telemetry + MF",
        "Random Anchor (K=5) + MF",
        "Active Anchor (K=5) + MF",
        "Cross-Task MF (K=25)",
        "Oracle",
    ]
    short_labels = [
        "Random",
        "Base-Score\n(1D)",
        "Global\nPopularity",
        "H0 Telem.\n+ MF",
        "Random\nAnchor K=5",
        "Active\nAnchor K=5",
        "Cross-Task\nMF (K=25)",
        "Oracle",
    ]
    colors = ["#9e9e9e", "#fb8c00", "#e53935", "#8e24aa", "#5c6bc0", "#00897b", "#004d40", "#43a047"]
    modes = [
        ("LOMO", "LOMO"),
        ("LOFO_6fam", "6-Family LOFO"),
        ("LOFO_strict_arch", "Strict Base-Arch LOFO"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=180, sharey=True)
    for ax, (mode, title) in zip(axes, modes):
        meths = results_by_mode[mode]["methods"]
        vals = [meths[m]["top1_gain"] for m in method_order]
        ndcgs = [meths[m]["ndcg2"] for m in method_order]
        pop_val = meths["Global Popularity"]["top1_gain"]

        x = np.arange(len(method_order))
        bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="#333333", lw=0.5)
        ax.axhline(pop_val, color="#e53935", ls="--", lw=1.2, alpha=0.75)

        for bar, m, v, nd in zip(bars, method_order, vals, ndcgs):
            st = meths[m]["vs_global_pop_84pairs"]
            p = st["wilcoxon_p"]
            sig = ""
            if m not in ("Random", "Global Popularity", "Oracle") and st["mean_diff"] > 0:
                if p < 0.01:
                    sig = "**"
                elif p < 0.05:
                    sig = "*"
                elif p < 0.10:
                    sig = "†"
            y_txt = max(v, 0.0) + 0.004
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_txt,
                f"{v:+.3f}{sig}\n({nd:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if m in ("Active Anchor (K=5) + MF", "Cross-Task MF (K=25)") else "normal",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Top-1 Recommended Patch Gain (progress_score)")
    ymax = max(results_by_mode[m]["methods"]["Oracle"]["top1_gain"] for m, _ in modes)
    axes[0].set_ylim(0, ymax + 0.052)

    fig.suptitle(
        "Phase 1 Cold-Start & Cross-Task Transfer Benchmark (Top-1 Gain & NDCG@2 in parentheses; vs Global Pop: †p<0.10, *p<0.05, **p<0.01)",
        fontsize=11.8, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. Main Driver
# =============================================================================
def run_metric_pipeline(
    df: pd.DataFrame,
    model_order: List[str],
    tasks: List[str],
    telem_by_task: Dict[str, pd.DataFrame],
    metric: str,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    G, R, G_raw, H0 = build_gain_matrix(df, model_order, tasks, metric=metric)
    svd_res = permutation_svd_test(R, n_perm=1000, seed=42)
    diag = compute_structural_diagnostics(G, R, tasks)

    splits = ["LOMO", "LOFO_6fam", "LOFO_strict_arch", "LOFO_all_qwen"]
    split_results = {}
    hp_logs = {}
    for mode in splits:
        bar_df, curve_df, hp_sum = evaluate_split_mode(G, H0, telem_by_task, tasks, mode=mode, n_rand_seeds=50)
        split_results[mode] = summarize_mode_stats(bar_df, curve_df)
        hp_logs[mode] = hp_sum

    out = {
        "metric": metric,
        "svd_low_rank": svd_res,
        "structural_diagnostics": diag,
        "splits": split_results,
        "selected_hyperparams_K5": hp_logs,
        "h0_base_mean_by_model_task": H0.round(4).to_dict(orient="index"),
        "mean_by_model_harness": df.groupby(["model", "harness"])[metric].mean().unstack("harness").loc[model_order, CORE_HARNESSES].round(4).to_dict(orient="index"),
        "gain_matrix": G.round(4).to_dict(orient="index"),
    }
    return out, G, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="./results")
    ap.add_argument("--out_dir", default="./analysis_phase1")
    ap.add_argument("--replot_from_json", default="", help="Re-render PNGs directly from existing phase1_summary.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_from_json:
        summary = json.loads(Path(args.replot_from_json).read_text(encoding="utf-8"))
        models = summary["audit"]["models"]
        tasks = summary["audit"]["tasks"]
        prog_out = summary["progress_score"]
        cmu_out = summary["cmu_score"]
        G_prog = pd.DataFrame.from_dict(prog_out["gain_matrix"], orient="index").loc[models]
        M = G_prog.values.astype(float)
        R_prog = pd.DataFrame(M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean(), index=models, columns=G_prog.columns)
        plot_fig1_low_rank(prog_out["svd_low_rank"], cmu_out["svd_low_rank"], out_dir / "phase1_fig1_low_rank_spectrum.png")
        plot_fig2_residual_clusters(R_prog, prog_out["structural_diagnostics"], tasks, out_dir / "phase1_fig2_residual_clusters.png")
        plot_fig3_active_onboarding(prog_out["splits"], out_dir / "phase1_fig3_active_onboarding.png")
        plot_fig4_cross_task_transfer(prog_out["splits"], out_dir / "phase1_fig4_cross_task_transfer.png")
        print("REPLOTTED ->", out_dir)
        return

    res_dir = Path(args.results_dir)

    df, audit = load_aligned_phase1(res_dir)
    model_order = audit["models"]
    tasks = audit["tasks"]
    print(
        f"[AUDIT] Loaded {audit['n_aligned_episodes']} aligned episodes: "
        f"{audit['n_models']} models x {audit['n_tasks']} tasks x {audit['n_harnesses']} harnesses x "
        f"{audit['n_common_instances']//audit['n_tasks']} instances | api_errors={audit['total_api_errors']}"
    )

    telem_by_task = build_task_h0_telemetry(df, model_order, tasks)

    print("[RUN] Primary metric: progress_score ...")
    prog_out, G_prog, R_prog = run_metric_pipeline(df, model_order, tasks, telem_by_task, metric="progress_score")
    print("[RUN] Secondary metric: cmu_score ...")
    cmu_out, G_cmu, R_cmu = run_metric_pipeline(df, model_order, tasks, telem_by_task, metric="cmu_score")

    print("[PLOT] Generating 4 Phase 1 figures ...")
    plot_fig1_low_rank(prog_out["svd_low_rank"], cmu_out["svd_low_rank"], out_dir / "phase1_fig1_low_rank_spectrum.png")
    plot_fig2_residual_clusters(R_prog, prog_out["structural_diagnostics"], tasks, out_dir / "phase1_fig2_residual_clusters.png")
    plot_fig3_active_onboarding(prog_out["splits"], out_dir / "phase1_fig3_active_onboarding.png")
    plot_fig4_cross_task_transfer(prog_out["splits"], out_dir / "phase1_fig4_cross_task_transfer.png")

    summary = {
        "audit": audit,
        "family_groupings": {
            "6_family": MODEL_FAMILY_6,
            "strict_base_arch": MODEL_ARCH_STRICT,
            "all_qwen_3arch": MODEL_ARCH_ALL_QWEN,
        },
        "progress_score": prog_out,
        "cmu_score": cmu_out,
    }
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 SUMMARY DIGEST (progress_score) ===")
    s_svd = prog_out["svd_low_rank"]
    print("SVD CumVar (R1..R4):", s_svd["cum_var"][:4], "| Null:", s_svd["null_mean"][:4], "| p_emp:", {k: s_svd["p_values_empirical"][k] for k in ["rank1", "rank2", "rank3", "rank4"]})
    c_svd = cmu_out["svd_low_rank"]
    print("CMU SVD    (R1..R4):", c_svd["cum_var"][:4], "| Null:", c_svd["null_mean"][:4], "| p_emp:", {k: c_svd["p_values_empirical"][k] for k in ["rank1", "rank2", "rank3", "rank4"]})
    d = prog_out["structural_diagnostics"]
    print(f"Sign reversal: any={d['sign_reversal_any_count']}/30 ({d['sign_reversal_any_rate']*100:.1f}%), >0.02={d['sign_reversal_002_count']}/30 ({d['sign_reversal_002_rate']*100:.1f}%) | Pairwise neg transfer={d['pairwise_negative_transfer_rate']*100:.1f}%")
    for mode in ["LOMO", "LOFO_6fam", "LOFO_strict_arch", "LOFO_all_qwen"]:
        print(f"\n--- {mode} (progress_score) ---")
        for m, st in prog_out["splits"][mode]["methods"].items():
            vp = st["vs_global_pop_84pairs"]
            vm = st["vs_global_pop_14models"]
            print(
                f"  {m:26s} Gain={st['top1_gain']:+.4f} Regret={st['regret']:.4f} NDCG@2={st['ndcg2']:.3f} | "
                f"vsPop(84): {vp['mean_diff']:+.4f} [{vp['ci95_lo']:+.4f},{vp['ci95_hi']:+.4f}] p={vp['wilcoxon_p']:.4f} W/T/L={vp['wins']}/{vp['ties']}/{vp['losses']} | "
                f"(14m): p={vm['wilcoxon_p']:.4f} [{vm['ci95_lo']:+.4f},{vm['ci95_hi']:+.4f}]"
            )
    print("\nDONE ->", out_dir)


if __name__ == "__main__":
    main()
