"""Step 1 Offline Verification (0 GPU):
Test Module 3 (Item / Task-Patch Physical Alignment) + Module 4 (Within-Task Centering,
Target-Projected V-Optimal Active Probing, Pairwise BPR Ranking, and Low-Dim Causal Bilinear Matching)
on the strictly aligned 14 Models x 6 Tasks x 5 Patches (3,024 episodes) dataset.
Strictly ZERO target-task leakage and ZERO test-model leakage.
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

CORE_HARNESSES = [
    "H0_base",
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]
PATCHES = CORE_HARNESSES[1:]
P_SHORT = ["H1", "H2", "H3", "H4", "H5"]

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

# Exact objective physical attributes of each (Task, Patch) from harnesses.py (zero target-model info)
TASK_META = {
    # base_tools, lean_tools, dropped_write_file, h3_env_quirk, h5_bypasses_hard_api
    "ab_testing":  dict(base_tools=43, lean_tools=9,  drop_write=0, h3_quirk=1, h5_hard_api=1),
    "anomaly":     dict(base_tools=43, lean_tools=9,  drop_write=0, h3_quirk=1, h5_hard_api=1),
    "attendance":  dict(base_tools=7,  lean_tools=3,  drop_write=1, h3_quirk=0, h5_hard_api=0),
    "budget":      dict(base_tools=10, lean_tools=6,  drop_write=0, h3_quirk=0, h5_hard_api=1),
    "expense":     dict(base_tools=7,  lean_tools=3,  drop_write=1, h3_quirk=0, h5_hard_api=0),
    "stock_alert": dict(base_tools=36, lean_tools=10, drop_write=0, h3_quirk=0, h5_hard_api=1),
}


def load_aligned(results_dir: Path) -> Tuple[pd.DataFrame, List[str], List[str]]:
    rows = []
    for f in sorted(glob.glob(str(results_dir / "runs_*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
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
    return df, models, tasks


def build_tensors(df: pd.DataFrame, models: List[str], tasks: List[str], metric: str = "progress_score"):
    agg = df.groupby(["model", "task", "harness"])[metric].mean()
    G = np.zeros((len(models), len(tasks), 5))
    H0 = np.zeros((len(models), len(tasks)))
    for i, m in enumerate(models):
        for t_idx, t in enumerate(tasks):
            h0 = float(agg.loc[(m, t, "H0_base")])
            H0[i, t_idx] = h0
            for p_idx, p in enumerate(PATCHES):
                G[i, t_idx, p_idx] = float(agg.loc[(m, t, p)] - h0)

    # Per (model, task) H0 telemetry for causal sensitivity extraction
    h0_df = df[df["harness"] == "H0_base"].copy()
    h0_df["is_ovf"] = (h0_df["stop_reason"] == "context_overflow").astype(float)
    h0_df["is_loop"] = (h0_df["stop_reason"] == "loop_abort").astype(float)
    h0_df["is_maxs"] = (h0_df["stop_reason"] == "max_steps").astype(float)
    telem_cols = ["progress_score", "steps", "tool_errors", "malformed_tool_calls", "dup_loop_calls", "is_ovf", "is_loop", "is_maxs", "prompt_tokens"]
    T = np.zeros((len(models), len(tasks), len(telem_cols)))
    for i, m in enumerate(models):
        for t_idx, t in enumerate(tasks):
            sub = h0_df[(h0_df["model"] == m) & (h0_df["task"] == t)]
            for c_idx, c in enumerate(telem_cols):
                T[i, t_idx, c_idx] = float(sub[c].mean())
    return G, H0, T, telem_cols


def build_item_features(tasks: List[str], T_tr: np.ndarray) -> np.ndarray:
    """Build (6, 5, D_item) physical + train-fold task-difficulty item features Z[t, p, :].
    Strictly uses ONLY harnesses.py static metadata and training-model H0 stats (zero test leakage).
    """
    # Train-fold task average H0 telemetry: shape (6, len(telem_cols))
    t_mean = T_tr.mean(axis=0)
    # telem_cols: 0:prog, 1:steps, 2:tool_err, 3:malformed, 4:dup_loop, 5:ovf, 6:loop, 7:maxs, 8:ptok
    Z = np.zeros((len(tasks), 5, 10), dtype=float)
    for t_idx, t in enumerate(tasks):
        tm = TASK_META[t]
        base_t = tm["base_tools"] / 43.0
        prune_strength = (tm["base_tools"] - tm["lean_tools"]) / 43.0  # absolute distraction removed!
        heavy_tool_task = 1.0 if tm["base_tools"] >= 30 else 0.0
        drop_write = float(tm["drop_write"])
        h3_quirk = float(tm["h3_quirk"])
        h5_hard = float(tm["h5_hard_api"])
        t_loop = t_mean[t_idx, 6]
        t_ovf = t_mean[t_idx, 5]
        t_tok = t_mean[t_idx, 8] / 20000.0
        t_headroom = 1.0 - t_mean[t_idx, 0]

        # H1_lean_tool
        Z[t_idx, 0] = [1.0, prune_strength, heavy_tool_task, drop_write, 0, 0, 0, 0, 0, t_headroom]
        # H2_guardrail_hook
        Z[t_idx, 1] = [0, 0, 0, 0, 1.0, t_loop, 0, 0, 0, t_headroom]
        # H3_plan_skeleton
        Z[t_idx, 2] = [0, 0, 0, 0, 0, 0, 1.0, h3_quirk, 0, t_headroom]
        # H4_compact_context
        Z[t_idx, 3] = [0, 0, 0, 0, 0, 0, 0, 0, max(t_ovf, t_tok), t_headroom]
        # H5_macro_tool
        Z[t_idx, 4] = [0, 0, 0, 0, 0, 0, 0, h5_hard, 1.0, t_headroom]
    return Z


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


# --- Method A: Within-Task Centered MF (removes 31.3% irrelevant Model x Task offset!) ---
def fit_within_task_mf(G_tr: np.ndarray, rank: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """G_tr: (n_tr, 6, 5). Center WITHIN each (model, task) first, then subtract task-patch Pop!"""
    W_tr = G_tr - G_tr.mean(axis=2, keepdims=True)  # remove Model x Task uniform shift!
    pop = W_tr.mean(axis=0)  # (6, 5)
    R = (W_tr - pop[None, :, :]).reshape(len(G_tr), 30)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    r = min(rank, len(S))
    V_r = Vt[:r, :].T * (S[:r] / np.sqrt(len(G_tr)))[None, :]  # (30, r)
    return pop, V_r


def v_optimal_order(V_r: np.ndarray, cand_idxs: List[int], target_idxs: List[int], reg: float) -> List[int]:
    """Decision-Aware / Target-Projected V-Optimal Selection:
    Pick source-task probes minimizing trace(V_target @ (reg*I + V_S^T V_S)^{-1} @ V_target^T),
    i.e., reducing prediction variance specifically on the TARGET task's 5 patches!
    """
    r = V_r.shape[1]
    V_t = V_r[target_idxs]
    M_t = V_t.T @ V_t  # (r, r)
    A_inv = np.eye(r) / max(reg, 1e-8)
    remaining = list(cand_idxs)
    selected = []
    while remaining:
        best_j, best_gain = None, -1e18
        for j in remaining:
            v = V_r[j]
            Av = A_inv @ v
            denom = 1.0 + float(v @ Av)
            # trace reduction = (Av^T M_t Av) / denom
            gain = float(Av @ M_t @ Av) / denom
            if gain > best_gain:
                best_gain = gain
                best_j = j
        remaining.remove(best_j)
        selected.append(best_j)
        v = V_r[best_j]
        Av = A_inv @ v
        A_inv = A_inv - np.outer(Av, Av) / (1.0 + float(v @ Av))
    return selected


def predict_wmf(pop: np.ndarray, V_r: np.ndarray, y_test_flat: np.ndarray,
                anchor_idxs: List[int], target_idxs: List[int], reg: float) -> np.ndarray:
    """Predict target task relative gains from within-task centered residual anchors."""
    pop_flat = pop.reshape(30)
    # Important: for anchors, we only observe within-task centered value if we observe H0+anchor;
    # here y_test_flat is already raw gain G; if observing subset of anchors, estimate task-offset or use raw residual
    y_obs = y_test_flat[anchor_idxs] - pop_flat[anchor_idxs]
    V_obs = V_r[anchor_idxs]
    r = V_r.shape[1]
    u_hat = np.linalg.solve(V_obs.T @ V_obs + reg * np.eye(r), V_obs.T @ y_obs)
    return pop_flat[target_idxs] + V_r[target_idxs] @ u_hat


# --- Method B: Within-Task Pairwise BPR / Logistic Ranking Latent Factor Model ---
def fit_bpr_mf(G_tr: np.ndarray, rank: int = 2, reg: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Directly optimize within-task pairwise ranking loss:
    sum_{m, t, p > q} weight_{pq} * log(1 + exp(-(s_{mtp} - s_{mtq}))) + reg*(||U||^2 + ||V||^2)
    where s_{mtp} = pop_{tp} + u_m^T v_{tp}.
    """
    n_tr = G_tr.shape[0]
    W_tr = G_tr - G_tr.mean(axis=2, keepdims=True)
    pop = W_tr.mean(axis=0)  # (6, 5)
    # Collect pairs with meaningful gain margin (> 0.01)
    pairs = []
    for m in range(n_tr):
        for t in range(6):
            for p in range(5):
                for q in range(5):
                    diff = G_tr[m, t, p] - G_tr[m, t, q]
                    if diff > 0.01:
                        pairs.append((m, t * 5 + p, t * 5 + q, diff))
    if not pairs:
        return pop, np.zeros((30, rank))
    m_arr = np.array([x[0] for x in pairs], dtype=int)
    p_arr = np.array([x[1] for x in pairs], dtype=int)
    q_arr = np.array([x[2] for x in pairs], dtype=int)
    w_arr = np.array([x[3] for x in pairs], dtype=float)
    pop_flat = pop.reshape(30)
    base_diff = pop_flat[p_arr] - pop_flat[q_arr]

    # Init from W-MF SVD
    R = (W_tr - pop[None, :, :]).reshape(n_tr, 30)
    U0, S0, Vt0 = np.linalg.svd(R, full_matrices=False)
    r = min(rank, len(S0))
    U_init = U0[:, :r] * np.sqrt(S0[:r])[None, :]
    V_init = Vt0[:r, :].T * np.sqrt(S0[:r])[None, :]
    x0 = np.concatenate([U_init.ravel(), V_init.ravel()])

    def loss_and_grad(x):
        U = x[: n_tr * r].reshape(n_tr, r)
        V = x[n_tr * r :].reshape(30, r)
        V_diff = V[p_arr] - V[q_arr]
        logits = base_diff + np.sum(U[m_arr] * V_diff, axis=1)
        # stable softplus(-logits)
        loss_vec = np.logaddexp(0.0, -logits)
        loss = float(np.sum(w_arr * loss_vec)) + 0.5 * reg * (np.sum(U * U) + np.sum(V * V))
        sig = 1.0 / (1.0 + np.exp(np.clip(logits, -30, 30)))  # sigmoid(-logits)
        coeff = -w_arr * sig  # (n_pairs,)
        gU = reg * U
        gV = reg * V
        np.add.at(gU, m_arr, coeff[:, None] * V_diff)
        np.add.at(gV, p_arr, coeff[:, None] * U[m_arr])
        np.add.at(gV, q_arr, -coeff[:, None] * U[m_arr])
        return loss, np.concatenate([gU.ravel(), gV.ravel()])

    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    V_opt = res.x[n_tr * r :].reshape(30, r)
    return pop, V_opt


# --- Method C: Mechanism-Aligned Bilinear Model (5-Dim Causal Sensitivity x Physical Patch Intensity!) ---
def extract_causal_model_profile(G_src: np.ndarray, T_src: np.ndarray, src_tasks: List[str]) -> np.ndarray:
    """Extract 6 interpretable, low-dim causal sensitivity features for each model strictly from the 5 SOURCE tasks:
    0: tool_prune_sens  = mean(H1 gain on heavy-tool source tasks >=30 tools) - mean(H1 gain on light-tool source tasks)
    1: guardrail_sens   = mean(H2 relative gain across source tasks)
    2: skeleton_sens    = mean(H3 relative gain across source tasks)
    3: compact_sens     = mean(H4 relative gain across source tasks)
    4: macro_hard_sens  = mean(H5 relative gain on hard-API source tasks)
    5: h0_capability    = mean(H0 progress_score across source tasks)
    6: h0_loop_tendency = mean(H0 loop_abort across source tasks)
    7: h0_ovf_tendency  = mean(H0 context_overflow across source tasks)
    """
    n_m = G_src.shape[0]
    W_src = G_src - G_src.mean(axis=2, keepdims=True)  # within-task relative preference!
    heavy_mask = np.array([TASK_META[t]["base_tools"] >= 30 for t in src_tasks])
    light_mask = ~heavy_mask
    hard_api_mask = np.array([TASK_META[t]["h5_hard_api"] == 1 for t in src_tasks])
    quirk_mask = np.array([TASK_META[t]["h3_quirk"] == 1 for t in src_tasks])

    feats = np.zeros((n_m, 8), dtype=float)
    feats[:, 0] = W_src[:, heavy_mask, 0].mean(axis=1) if heavy_mask.any() else 0.0
    feats[:, 1] = W_src[:, light_mask, 0].mean(axis=1) if light_mask.any() else 0.0
    feats[:, 2] = W_src[:, :, 1].mean(axis=1)
    feats[:, 3] = W_src[:, quirk_mask, 2].mean(axis=1) if quirk_mask.any() else W_src[:, :, 2].mean(axis=1)
    feats[:, 4] = W_src[:, :, 3].mean(axis=1)
    feats[:, 5] = W_src[:, hard_api_mask, 4].mean(axis=1) if hard_api_mask.any() else W_src[:, :, 4].mean(axis=1)
    feats[:, 6] = T_src[:, :, 0].mean(axis=1)  # H0 score
    feats[:, 7] = T_src[:, :, 6].mean(axis=1)  # H0 loop_abort
    return feats


def predict_aligned_bilinear(
    G_tr: np.ndarray, T_tr: np.ndarray, G_te: np.ndarray, T_te: np.ndarray,
    tasks: List[str], t_target: int, reg: float = 5.0
) -> np.ndarray:
    """Zero-target-task Mechanism-Aligned Bilinear Predictor:
    score(m, t, p) = pop(t, p) + sum_k w_k * phi_k(m, t, p)
    where phi_k explicitly multiplies model causal sensitivity_k (from 5 source tasks)
    by target-task patch physical intensity_k (from harnesses.py)!
    Only 8 scalar parameters w_k -> immune to p >> n overfitting!
    """
    src_idxs = [i for i in range(len(tasks)) if i != t_target]
    src_tasks = [tasks[i] for i in src_idxs]

    # Build item-feature matrix Z (6, 5, 10) from train-fold only
    Z = build_item_features(tasks, T_tr)

    # Compute source-task causal profiles for train models and test model
    P_tr = extract_causal_model_profile(G_tr[:, src_idxs, :], T_tr[:, src_idxs, :], src_tasks)  # (n_tr, 8)
    P_te = extract_causal_model_profile(G_te[None, src_idxs, :], T_te[None, src_idxs, :], src_tasks)  # (1, 8)
    # Standardize P on train only
    mu_p = P_tr.mean(axis=0, keepdims=True)
    sd_p = np.maximum(P_tr.std(axis=0, keepdims=True), 1e-4)
    P_tr = (P_tr - mu_p) / sd_p
    P_te = (P_te - mu_p) / sd_p

    # Construct explicit 1-to-1 mechanism interaction features phi(m, t, p) -> 8 dims!
    def build_phi(P_mat, t_idx):
        # P_mat: (n, 8) -> returns (n, 5, 8)
        n = P_mat.shape[0]
        tm = TASK_META[tasks[t_idx]]
        heavy = 1.0 if tm["base_tools"] >= 30 else 0.0
        light = 1.0 - heavy
        quirk = float(tm["h3_quirk"])
        hard_api = float(tm["h5_hard_api"])
        phi = np.zeros((n, 5, 8), dtype=float)
        # H1 aligned with heavy-tool vs light-tool sensitivity
        phi[:, 0, 0] = P_mat[:, 0] * heavy
        phi[:, 0, 1] = P_mat[:, 1] * light
        # H2 aligned with guardrail sensitivity + loop tendency
        phi[:, 1, 2] = P_mat[:, 2]
        phi[:, 1, 7] = P_mat[:, 7]
        # H3 aligned with skeleton/quirk sensitivity
        phi[:, 2, 3] = P_mat[:, 3] * (0.5 + 0.5 * quirk)
        # H4 aligned with context-compact sensitivity
        phi[:, 3, 4] = P_mat[:, 4]
        # H5 aligned with macro hard-API sensitivity + H0 capability
        phi[:, 4, 5] = P_mat[:, 5] * (0.5 + 0.5 * hard_api)
        phi[:, 4, 6] = P_mat[:, 6] * (0.5 + 0.5 * hard_api)
        return phi

    # Fit w_k on ALL training models across ALL 6 tasks (note: for training models, all 6 tasks are in train!)
    # Wait: to prevent target-task feature leakage in P_tr when training on source tasks, we fit w_k via
    # within-task pairwise ranking on the target task column of train models (or all tasks using leave-task-out P)!
    # Cleanest zero-leakage fit: fit w_k on train models' target task (n_tr x 5) + source tasks via leave-one-task-out!
    W_tr = G_tr - G_tr.mean(axis=2, keepdims=True)
    pop = W_tr.mean(axis=0)  # (6, 5)
    R_tr = W_tr - pop[None, :, :]  # (n_tr, 6, 5)

    # Fit on target task t_target across train models (P_tr was computed strictly from src_idxs, exact match to test distribution!)
    Phi_tr = build_phi(P_tr, t_target)  # (n_tr, 5, 8)
    # Center Phi_tr across the 5 patches per model to match within-task ranking!
    Phi_tr_c = Phi_tr - Phi_tr.mean(axis=1, keepdims=True)
    X_fit = Phi_tr_c.reshape(-1, 8)
    y_fit = R_tr[:, t_target, :].reshape(-1)
    w = np.linalg.solve(X_fit.T @ X_fit + reg * np.eye(8), X_fit.T @ y_fit)

    Phi_te = build_phi(P_te, t_target)[0]  # (5, 8)
    Phi_te_c = Phi_te - Phi_te.mean(axis=0, keepdims=True)
    return pop[t_target] + Phi_te_c @ w


def eval_all(results_dir: Path):
    df, models, tasks = load_aligned(results_dir)
    G, H0, T, telem_cols = build_tensors(df, models, tasks, "progress_score")
    print(f"Loaded {len(df)} aligned episodes: {len(models)} models x {len(tasks)} tasks x 6 harnesses")

    # 1. Check existing 7-model probes.py correlation with within-task patch preference!
    print("\n=== BONUS CHECK: Existing 7-Model probes.py vs Within-Task Patch Preference ===")
    probe_files = sorted(glob.glob(str(results_dir / "probes_*.json")))
    p_models, p_feats = [], []
    for pf in probe_files:
        jd = json.load(open(pf))
        if jd["model"] in models:
            p_models.append(jd["model"])
            p_feats.append(jd["features"])
    if p_models:
        pdf = pd.DataFrame(p_feats, index=p_models)
        non_const = [c for c in pdf.columns if pdf[c].std() > 1e-6]
        const_cols = [c for c in pdf.columns if pdf[c].std() <= 1e-6]
        print(f"  7-model probes: {len(non_const)} non-constant, {len(const_cols)} DEAD (zero-variance): {const_cols}")
        m_idxs = [models.index(m) for m in p_models]
        W7 = G[m_idxs] - G[m_idxs].mean(axis=2, keepdims=True)  # (7, 6, 5)
        # Check mean preference per patch (and heavy-tool H1 / hard-API H5)
        heavy = [i for i, t in enumerate(tasks) if TASK_META[t]["base_tools"] >= 30]
        hard_api = [i for i, t in enumerate(tasks) if TASK_META[t]["h5_hard_api"] == 1]
        targets = {
            "H1_heavy": W7[:, heavy, 0].mean(axis=1),
            "H2_all":   W7[:, :, 1].mean(axis=1),
            "H3_all":   W7[:, :, 2].mean(axis=1),
            "H4_all":   W7[:, :, 3].mean(axis=1),
            "H5_hard":  W7[:, hard_api, 4].mean(axis=1),
        }
        print("  Feature              | " + " | ".join(f"{k:>8s}" for k in targets))
        for col in non_const:
            vals = [f"{np.corrcoef(pdf[col].values, v)[0,1]:+8.3f}" for v in targets.values()]
            print(f"  {col:20s} | " + " | ".join(vals))

    # 2. Evaluate Step 1 upgrades across LOMO, LOFO_6fam, LOFO_strict
    for mode in ["LOMO", "LOFO_6fam", "LOFO_strict"]:
        res = {
            "Global Popularity": [],
            "W-MF + V-Opt (K=5, r=2)": [],
            "W-MF + V-Opt (K=5, r=1)": [],
            "W-MF + V-Opt (K=25, r=2)": [],
            "BPR-Rank MF + V-Opt (K=5, r=2)": [],
            "BPR-Rank MF + V-Opt (K=25, r=2)": [],
            "Aligned Bilinear (8-param, reg=5)": [],
            "Aligned Bilinear (8-param, reg=20)": [],
            "Aligned Bilinear (Global All-Task Fit)": [],
            "Oracle": [],
        }
        ndcg_res = {k: [] for k in res}

        # Cache per-fold fits
        for m_idx, m in enumerate(models):
            tr_idxs = get_train_indices(models, m_idx, mode)
            G_tr = G[tr_idxs]
            T_tr = T[tr_idxs]
            G_te_flat = G[m_idx].reshape(30)
            W_te = G[m_idx] - G[m_idx].mean(axis=1, keepdims=True)
            W_te_flat = W_te.reshape(30)

            pop2, V_w2 = fit_within_task_mf(G_tr, rank=2)
            pop1, V_w1 = fit_within_task_mf(G_tr, rank=1)
            pop_bpr, V_bpr = fit_bpr_mf(G_tr, rank=2, reg=0.5)

            # Global All-Task Aligned Bilinear (pool all 6 tasks with leave-task-out P on train!)
            # Compute one shared 8-dim w across all tasks
            X_all, y_all = [], []
            W_tr = G_tr - G_tr.mean(axis=2, keepdims=True)
            pop_tr = W_tr.mean(axis=0)
            R_tr = W_tr - pop_tr[None, :, :]
            for tt in range(6):
                s_idx = [i for i in range(6) if i != tt]
                P_tt = extract_causal_model_profile(G_tr[:, s_idx, :], T_tr[:, s_idx, :], [tasks[i] for i in s_idx])
                P_tt = (P_tt - P_tt.mean(0, keepdims=True)) / np.maximum(P_tt.std(0, keepdims=True), 1e-4)
                tm = TASK_META[tasks[tt]]
                heavy = 1.0 if tm["base_tools"] >= 30 else 0.0
                phi = np.zeros((len(tr_idxs), 5, 8))
                phi[:, 0, 0] = P_tt[:, 0] * heavy
                phi[:, 0, 1] = P_tt[:, 1] * (1.0 - heavy)
                phi[:, 1, 2] = P_tt[:, 2]
                phi[:, 1, 7] = P_tt[:, 7]
                phi[:, 2, 3] = P_tt[:, 3] * (0.5 + 0.5 * tm["h3_quirk"])
                phi[:, 3, 4] = P_tt[:, 4]
                phi[:, 4, 5] = P_tt[:, 5] * (0.5 + 0.5 * tm["h5_hard_api"])
                phi[:, 4, 6] = P_tt[:, 6] * (0.5 + 0.5 * tm["h5_hard_api"])
                phi_c = phi - phi.mean(axis=1, keepdims=True)
                X_all.append(phi_c.reshape(-1, 8))
                y_all.append(R_tr[:, tt, :].reshape(-1))
            X_all = np.vstack(X_all)
            y_all = np.concatenate(y_all)
            w_global = np.linalg.solve(X_all.T @ X_all + 20.0 * np.eye(8), X_all.T @ y_all)

            for t_idx in range(6):
                y_true = G[m_idx, t_idx]
                src_cols = [c for c in range(30) if c // 5 != t_idx]
                tgt_cols = [t_idx * 5 + p for p in range(5)]

                # 1. Pop
                p_pop = G_tr[:, t_idx, :].mean(axis=0)
                # 2. W-MF + V-Opt (using W_te_flat on source tasks — note: running all 5 patches of a source task gives W_te_flat;
                # for K=5 partial anchors we must use raw G_te_flat - task_pop or 1 full source task!)
                ord_w2 = v_optimal_order(V_w2, src_cols, tgt_cols, reg=0.5)
                ord_w1 = v_optimal_order(V_w1, src_cols, tgt_cols, reg=0.5)
                ord_bpr = v_optimal_order(V_bpr, src_cols, tgt_cols, reg=0.5)

                p_w2_k5 = predict_wmf(pop2, V_w2, W_te_flat, ord_w2[:5], tgt_cols, reg=0.5)
                p_w1_k5 = predict_wmf(pop1, V_w1, W_te_flat, ord_w1[:5], tgt_cols, reg=0.5)
                p_w2_k25 = predict_wmf(pop2, V_w2, W_te_flat, src_cols, tgt_cols, reg=0.5)
                p_bpr_k5 = predict_wmf(pop_bpr, V_bpr, W_te_flat, ord_bpr[:5], tgt_cols, reg=0.5)
                p_bpr_k25 = predict_wmf(pop_bpr, V_bpr, W_te_flat, src_cols, tgt_cols, reg=0.5)

                p_bil5 = predict_aligned_bilinear(G_tr, T_tr, G[m_idx], T[m_idx], tasks, t_idx, reg=5.0)
                p_bil20 = predict_aligned_bilinear(G_tr, T_tr, G[m_idx], T[m_idx], tasks, t_idx, reg=20.0)

                # Global bilinear prediction
                s_idx = [i for i in range(6) if i != t_idx]
                P_tr_s = extract_causal_model_profile(G_tr[:, s_idx, :], T_tr[:, s_idx, :], [tasks[i] for i in s_idx])
                P_te_s = extract_causal_model_profile(G[m_idx:m_idx+1, s_idx, :], T[m_idx:m_idx+1, s_idx, :], [tasks[i] for i in s_idx])
                P_te_s = (P_te_s - P_tr_s.mean(0, keepdims=True)) / np.maximum(P_tr_s.std(0, keepdims=True), 1e-4)
                tm = TASK_META[tasks[t_idx]]
                heavy = 1.0 if tm["base_tools"] >= 30 else 0.0
                phi_te = np.zeros((5, 8))
                phi_te[0, 0] = P_te_s[0, 0] * heavy
                phi_te[0, 1] = P_te_s[0, 1] * (1.0 - heavy)
                phi_te[1, 2] = P_te_s[0, 2]
                phi_te[1, 7] = P_te_s[0, 7]
                phi_te[2, 3] = P_te_s[0, 3] * (0.5 + 0.5 * tm["h3_quirk"])
                phi_te[3, 4] = P_te_s[0, 4]
                phi_te[4, 5] = P_te_s[0, 5] * (0.5 + 0.5 * tm["h5_hard_api"])
                phi_te[4, 6] = P_te_s[0, 6] * (0.5 + 0.5 * tm["h5_hard_api"])
                phi_te_c = phi_te - phi_te.mean(axis=0, keepdims=True)
                p_bil_glob = pop_tr[t_idx] + phi_te_c @ w_global

                preds = {
                    "Global Popularity": p_pop,
                    "W-MF + V-Opt (K=5, r=2)": p_w2_k5,
                    "W-MF + V-Opt (K=5, r=1)": p_w1_k5,
                    "W-MF + V-Opt (K=25, r=2)": p_w2_k25,
                    "BPR-Rank MF + V-Opt (K=5, r=2)": p_bpr_k5,
                    "BPR-Rank MF + V-Opt (K=25, r=2)": p_bpr_k25,
                    "Aligned Bilinear (8-param, reg=5)": p_bil5,
                    "Aligned Bilinear (8-param, reg=20)": p_bil20,
                    "Aligned Bilinear (Global All-Task Fit)": p_bil_glob,
                    "Oracle": y_true,
                }
                for name, pred in preds.items():
                    res[name].append(float(y_true[int(np.argmax(pred))]))
                    ndcg_res[name].append(ndcg2(y_true, pred))

        print(f"\n================ {mode} (progress_score, 84 Model x Task pairs) ================")
        pop_arr = np.array(res["Global Popularity"])
        for name, vals in res.items():
            arr = np.array(vals)
            diff = arr - pop_arr
            w_win = int(np.sum(diff > 1e-9))
            w_tie = int(np.sum(np.abs(diff) <= 1e-9))
            w_los = int(np.sum(diff < -1e-9))
            try:
                pval = wilcoxon(arr, pop_arr).pvalue if name != "Global Popularity" and np.any(np.abs(diff) > 1e-9) else 1.0
            except Exception:
                pval = 1.0
            print(f"  {name:38s}: Top1={arr.mean():+.4f} (ΔPop={diff.mean():+.4f}) | NDCG@2={np.mean(ndcg_res[name]):.3f} | W/T/L={w_win}/{w_tie}/{w_los} | p={pval:.4f}")


if __name__ == "__main__":
    eval_all(Path("./results"))
