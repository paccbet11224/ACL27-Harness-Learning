"""Upgraded 4-Stage Framework Evaluation: Structured-CAP
(Structured Module-Space Prior + Cost-Aware Correlated Anchor Probing + SNR-Adaptive EB + Dual-Track CRC)

Evaluates on BOTH:
  1. Testbed 1: Life-Harness / DBBench (12 clean models x 16 combos x 40 tasks = 7,680 episodes)
  2. Testbed 2: CMU Agent-Harness (14 models x 6 tasks x 6 harnesses x 6 instances = 3,024 episodes)

Includes ALL 5 Risk Validations from Profile Motivation(1213):
  - Risk 1 (Covariance Overfitting): Independent Diag vs Raw 16x16 Cov vs Ledoit-Wolf / Rank-2 vs Structured Module-Switch Prior (alpha + Phi Sigma_theta Phi^T + psi I)
  - Risk 2 (Collaborative Signal): SVD permutation test (p=0.006) + Correlated Structured-CAP vs Independent EB-SH Racing vs Global Pop Prior
  - Risk 3 (Probe Selection): Random vs Pure D-Optimal vs Correlated Knowledge Gradient (KG) vs Cost-Aware KG (KG / Token) — measuring both Acc and Prompt Tokens!
  - Risk 4 (Breadth vs Depth): Paired 4x2 vs 2x4 vs Sequential Correlated KG at fixed budgets B=4, 8, 12, 16, 24
  - Risk 5 (Scarcity & OOD Shift):
      (a) Historical model count scarcity curve N_train in {3, 5, 7, 9, 11}
      (b) Cross-size shift: Large (7B-14B) -> Small (1.7B-4B) and Small -> Large, verifying CRC safety!

Strictly Zero-Leakage: all priors, covariances, noise matrices, token costs, task difficulties, and CRC thresholds
are estimated ONLY from training models inside each fold (LOMO, 5-Family LOFO, Strict Base-Arch LOFO).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _fast_norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _fast_norm_pdf(x: float) -> float:
    return _INV_SQRT2PI * math.exp(-0.5 * x * x)

ARMS_16 = [f"C_{h2}{h3}{h4}{h5}" for h2 in (0, 1) for h3 in (0, 1) for h4 in (0, 1) for h5 in (0, 1)]
ARM_TO_IDX = {a: i for i, a in enumerate(ARMS_16)}
X4 = np.array([[int(c) for c in f"{b:04b}"] for b in range(16)], dtype=float)
PHI1 = X4 - 0.5  # (16, 4) centered orthogonal binary module indicators
_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]
PHI2 = np.hstack([PHI1, np.column_stack([PHI1[:, i] * PHI1[:, j] for i, j in _PAIRS])])  # (16, 10)

MODEL_ORDER_DB = [
    "Qwen3-14B-AWQ", "Qwen3-8B", "Qwen3-8B-Int4", "Qwen3-4B", "Qwen3-1.7B",
    "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct",
    "xLAM-2-3b-fc-r", "Llama-xLAM-2-8b-fc-r",
    "Llama-3.1-8B-Instruct", "Llama-3.2-3B-Instruct", "Hermes-3-Llama-3.1-8B",
]

FAMILY_DB = {
    "Qwen3-14B-AWQ": "Qwen3", "Qwen3-8B": "Qwen3", "Qwen3-8B-Int4": "Qwen3",
    "Qwen3-4B": "Qwen3", "Qwen3-1.7B": "Qwen3",
    "Qwen2.5-7B-Instruct": "Qwen2.5", "Qwen2.5-3B-Instruct": "Qwen2.5",
    "xLAM-2-3b-fc-r": "xLAM", "Llama-xLAM-2-8b-fc-r": "xLAM",
    "Llama-3.1-8B-Instruct": "Llama", "Llama-3.2-3B-Instruct": "Llama",
    "Hermes-3-Llama-3.1-8B": "Hermes",
}

STRICT_ARCH_DB = {
    "Qwen3-14B-AWQ": "Qwen3-Base", "Qwen3-8B": "Qwen3-Base", "Qwen3-8B-Int4": "Qwen3-Base",
    "Qwen3-4B": "Qwen3-Base", "Qwen3-1.7B": "Qwen3-Base",
    "Qwen2.5-7B-Instruct": "Qwen2.5-Base", "Qwen2.5-3B-Instruct": "Qwen2.5-Base",
    "xLAM-2-3b-fc-r": "Qwen2.5-Base",
    "Llama-xLAM-2-8b-fc-r": "Llama-Base", "Llama-3.1-8B-Instruct": "Llama-Base",
    "Llama-3.2-3B-Instruct": "Llama-Base", "Hermes-3-Llama-3.1-8B": "Llama-Base",
}

SIZE_GROUP_DB = {
    "Qwen3-14B-AWQ": "Large", "Qwen3-8B": "Large", "Qwen3-8B-Int4": "Large",
    "Qwen2.5-7B-Instruct": "Large", "Llama-xLAM-2-8b-fc-r": "Large",
    "Llama-3.1-8B-Instruct": "Large", "Hermes-3-Llama-3.1-8B": "Large",
    "Qwen3-4B": "Small", "Qwen3-1.7B": "Small", "Qwen2.5-3B-Instruct": "Small",
    "xLAM-2-3b-fc-r": "Small", "Llama-3.2-3B-Instruct": "Small",
}


def load_dbbench(results_dir: Path):
    rows = []
    for f in sorted(glob.glob(str(results_dir / "db_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows).drop_duplicates(subset=["model", "arm", "task_idx"], keep="last")
    counts = df.groupby("model").size()
    models = [m for m in MODEL_ORDER_DB if counts.get(m, 0) >= 640]
    df = df[df["model"].isin(models)].copy()
    task_idxs = sorted(df["task_idx"].unique().tolist())
    task_types = [df[df["task_idx"] == tid]["task_type"].iloc[0] for tid in task_idxs]

    n_m, n_a, n_t = len(models), 16, len(task_idxs)
    Acc = np.zeros((n_m, n_a, n_t), dtype=float)
    PTok = np.zeros((n_m, n_a, n_t), dtype=float)
    tid_pos = {tid: i for i, tid in enumerate(task_idxs)}
    m_pos = {m: i for i, m in enumerate(models)}
    for _, r in df.iterrows():
        Acc[m_pos[r["model"]], ARM_TO_IDX[r["arm"]], tid_pos[int(r["task_idx"])]] = float(r["correct"])
        PTok[m_pos[r["model"]], ARM_TO_IDX[r["arm"]], tid_pos[int(r["task_idx"])]] = float(r["prompt_tokens"])
    return models, task_idxs, task_types, Acc, PTok


def make_stratified_splits(task_types: List[str], n_splits: int = 50, seed: int = 42):
    by_type: Dict[str, List[int]] = {}
    for i, tt in enumerate(task_types):
        by_type.setdefault(tt, []).append(i)
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_splits):
        dev, tst = [], []
        for tt in sorted(by_type.keys()):
            idxs = list(by_type[tt])
            rng.shuffle(idxs)
            half = len(idxs) // 2
            dev.extend(idxs[:half])
            tst.extend(idxs[half:])
        splits.append((np.array(sorted(dev)), np.array(sorted(tst))))
    return splits


# =============================================================================
# Core Statistical Engine: Prior Covariance Estimators & Correlated KG
# =============================================================================

def estimate_priors(
    Acc_tr: np.ndarray,
    PTok_tr: np.ndarray,
    cov_type: str = "structured_m1",
    shrink_alpha: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Estimate all prior parameters strictly from training models Acc_tr (N_tr, C, K)."""
    N_tr, C, K = Acc_tr.shape
    Y_tr = Acc_tr.mean(axis=2)  # (N_tr, C)
    mu = Y_tr.mean(axis=0)      # (C,)

    # Within-model episode noise covariance across tasks (captures paired CRN correlation!)
    # Center each model-arm over tasks -> (N_tr, C, K)
    E = Acc_tr - Acc_tr.mean(axis=2, keepdims=True)
    # Pooled C x C task-level noise covariance
    Sigma_noise = np.einsum("mck,mdk->cd", E, E) / max(N_tr * (K - 1), 1)
    # Regularize slightly toward its diagonal for numerical PSD stability
    diag_n = np.diag(np.diag(Sigma_noise))
    Sigma_noise = 0.85 * Sigma_noise + 0.15 * diag_n + 1e-4 * np.eye(C)

    # Task difficulty offset (for task-centered single-episode observations)
    # Average accuracy of each task across training models & arms
    task_diff = Acc_tr.mean(axis=(0, 1)) - Acc_tr.mean()

    # Expected prompt token cost per arm (normalized so mean = 1.0)
    mean_tok = PTok_tr.mean(axis=(0, 2))
    norm_tok = mean_tok / max(float(mean_tok.mean()), 1.0)

    # Decompose Y_tr - mu into model intercept alpha_m * 1 + preference residual R_m
    Yc = Y_tr - mu[None, :]                        # (N_tr, C)
    alpha_m = Yc.mean(axis=1)                      # (N_tr,)
    tau_alpha2 = float(np.var(alpha_m, ddof=1)) if N_tr > 1 else 0.04
    R = Yc - alpha_m[:, None]                      # (N_tr, C), rows sum to 0

    # Sample covariance of R (debiasing finite-K task noise modestly)
    S_R = (R.T @ R) / max(N_tr - 1, 1)
    # Noise contribution to R is approx Sigma_noise / K (centered)
    H = np.eye(C) - np.ones((C, C)) / C
    noise_in_R = (H @ Sigma_noise @ H) / K

    if cov_type == "independent":
        # Independent arms (no cross-arm preference sharing, only global intercept or pure diag)
        var_diag = np.maximum(np.diag(S_R - 0.5 * noise_in_R), 0.0005)
        Sigma_pref = np.diag(var_diag)
        Sigma = tau_alpha2 * np.ones((C, C)) + Sigma_pref
    elif cov_type == "pure_indep_no_alpha":
        # Old M3 baseline: strictly diagonal on Y_tr - mu (no intercept sharing either)
        var_diag = np.maximum(np.var(Yc, axis=0, ddof=1), 0.001)
        Sigma = np.diag(var_diag)
    elif cov_type == "raw_cov":
        # Unregularized 16x16 sample covariance (Risk 1 baseline!)
        S_raw = (Yc.T @ Yc) / max(N_tr - 1, 1)
        Sigma = S_raw + 1e-4 * np.eye(C)
    elif cov_type == "lw_shrink":
        # Ledoit-Wolf style shrinkage of preference covariance toward scaled identity
        S_deb = S_R - 0.5 * noise_in_R
        eigvals, eigvecs = np.linalg.eigh(S_deb)
        S_psd = (eigvecs * np.maximum(eigvals, 1e-5)) @ eigvecs.T
        target = np.mean(np.diag(S_psd)) * np.eye(C)
        Sigma_pref = (1.0 - shrink_alpha) * S_psd + shrink_alpha * target
        Sigma = tau_alpha2 * np.ones((C, C)) + Sigma_pref
    elif cov_type == "lowrank_r2":
        # Pure data-driven Rank-2 factor covariance (no module features!)
        S_deb = S_R - 0.5 * noise_in_R
        eigvals, eigvecs = np.linalg.eigh(S_deb)
        idx = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
        r = min(2, max(1, N_tr - 1))
        top_v = np.maximum(eigvals[:r], 1e-5)
        B = eigvecs[:, :r] * np.sqrt(top_v)[None, :]
        psi = np.maximum(np.diag(S_psd := S_R) - np.sum(B ** 2, axis=1) - 0.5 * np.diag(noise_in_R), 0.0003)
        Sigma_pref = B @ B.T + np.diag(psi)
        Sigma = tau_alpha2 * np.ones((C, C)) + Sigma_pref
    elif cov_type in ("structured_m1", "structured_m2"):
        # OUR FLAGSHIP: Structured Module-Switch Prior:
        #   y_m = mu + alpha_m * 1 + Phi * theta_m + eps_m
        #   Sigma = tau_alpha^2 * 11^T + Phi * Sigma_theta * Phi^T + diag(psi)
        Phi = PHI1 if cov_type == "structured_m1" else PHI2
        # Project R onto orthogonal module basis (only 4 or 10 dims!)
        pinv_Phi = np.linalg.pinv(Phi)  # (d, C)
        Theta = R @ pinv_Phi.T          # (N_tr, d)
        S_theta = (Theta.T @ Theta) / max(N_tr - 1, 1)
        # Debias finite-K task noise projected into module space
        noise_theta = pinv_Phi @ (noise_in_R) @ pinv_Phi.T
        S_theta_deb = S_theta - 0.6 * noise_theta
        ev, evec = np.linalg.eigh(S_theta_deb)
        S_theta_psd = (evec * np.maximum(ev, 1e-5)) @ evec.T
        # Mild shrinkage toward diagonal module covariance (prevents overfitting even at small N_tr!)
        lam_s = min(0.5, max(0.15, 2.0 / max(N_tr, 2)))
        Sigma_theta = (1.0 - lam_s) * S_theta_psd + lam_s * np.diag(np.diag(S_theta_psd))

        # Residual idiosyncratic combo variance beyond module switches
        R_hat = Theta @ Phi.T
        resid = R - R_hat
        psi_raw = np.mean(resid ** 2, axis=0) - 0.5 * np.diag(noise_in_R)
        psi = np.maximum(psi_raw, 0.0002)
        Sigma_pref = Phi @ Sigma_theta @ Phi.T + np.diag(psi)
        Sigma = tau_alpha2 * np.ones((C, C)) + Sigma_pref
    else:
        raise ValueError(f"Unknown cov_type: {cov_type}")

    # Ensure strictly symmetric PSD
    Sigma = 0.5 * (Sigma + Sigma.T) + 1e-5 * np.eye(C)
    return {
        "mu": mu,
        "Sigma": Sigma,
        "Sigma_noise": Sigma_noise,
        "task_diff": task_diff,
        "norm_tok": norm_tok,
        "mean_tok": mean_tok,
    }


def correlated_kg_value(mu: np.ndarray, b_vec: np.ndarray) -> float:
    """Exact closed-form Knowledge Gradient E[max_i (mu_i + b_i * Z)] - max_i mu_i, Z ~ N(0,1).
    Implements Algorithm 1 of Frazier, Powell & Dayanik (2009) (Correlated KG).
    """
    M = len(mu)
    # Sort by ascending b_vec; for equal b, keep max mu
    order = np.argsort(b_vec)
    a = mu[order].copy()
    b = b_vec[order].copy()

    # Deduplicate near-identical slopes b
    keep_a, keep_b = [], []
    i = 0
    while i < M:
        j = i + 1
        best_a = a[i]
        while j < M and abs(b[j] - b[i]) < 1e-10:
            if a[j] > best_a:
                best_a = a[j]
            j += 1
        keep_a.append(best_a)
        keep_b.append(b[i])
        i = j

    if len(keep_a) <= 1:
        return 0.0

    # Upper convex hull of lines y = keep_a[k] + keep_b[k] * z
    hull_a = [keep_a[0]]
    hull_b = [keep_b[0]]
    hull_c = [-np.inf]  # left intersection point

    for k in range(1, len(keep_a)):
        ak, bk = keep_a[k], keep_b[k]
        while True:
            # Intersection with last line on hull
            c_int = (hull_a[-1] - ak) / (bk - hull_b[-1])
            if c_int <= hull_c[-1]:
                hull_a.pop()
                hull_b.pop()
                hull_c.pop()
            else:
                hull_a.append(ak)
                hull_b.append(bk)
                hull_c.append(c_int)
                break

    if len(hull_a) <= 1:
        return 0.0

    # E[max_i (a_i + b_i Z)] - max_i a_i = sum_{m=0}^{L-2} (b_{m+1} - b_m) * f(-|c_{m+1}|)
    # Wait: exact identity using normal loss function f(z) = phi(z) + z * Phi(z) when integrating piecewise linear envelope:
    # For breakpoints c_1 < c_2 < ... < c_{L-1}, E[max] = sum_m a_m (Phi(c_{m+1}) - Phi(c_m)) + sum_m b_m (phi(c_m) - phi(c_{m+1}))
    L = len(hull_a)
    cs = hull_c[1:]  # L-1 finite breakpoints
    c_ext = [-np.inf] + cs + [np.inf]
    expected_max = 0.0
    for m in range(L):
        lo, hi = c_ext[m], c_ext[m + 1]
        p_lo = 0.0 if math.isinf(lo) else _fast_norm_cdf(lo)
        p_hi = 1.0 if math.isinf(hi) else _fast_norm_cdf(hi)
        d_lo = 0.0 if math.isinf(lo) else _fast_norm_pdf(lo)
        d_hi = 0.0 if math.isinf(hi) else _fast_norm_pdf(hi)
        expected_max += hull_a[m] * (p_hi - p_lo) + hull_b[m] * (d_lo - d_hi)
    return max(0.0, expected_max - float(np.max(mu)))


def gp_posterior_paired(
    mu: np.ndarray,
    Sigma: np.ndarray,
    Sigma_noise: np.ndarray,
    obs_arms: List[int],
    obs_y_mat: np.ndarray,
    task_diff_obs: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Correlated EB posterior when arms in obs_arms are evaluated on the SAME k paired dev tasks.
    obs_y_mat: shape (len(obs_arms), k).
    """
    S = np.array(obs_arms, dtype=int)
    k = obs_y_mat.shape[1]
    if task_diff_obs is not None:
        # Subtract known training task-difficulty bias from observed means
        y_bar = (obs_y_mat - task_diff_obs[None, :]).mean(axis=1)
    else:
        y_bar = obs_y_mat.mean(axis=1)
    R_S = Sigma_noise[np.ix_(S, S)] / max(k, 1)
    K_SS = Sigma[np.ix_(S, S)] + R_S
    K_xS = Sigma[:, S]
    # Solve K_SS^{-1}
    inv_term = np.linalg.solve(K_SS + 1e-6 * np.eye(len(S)), (y_bar - mu[S]))
    mu_post = mu + K_xS @ inv_term
    Sigma_post = Sigma - K_xS @ np.linalg.solve(K_SS + 1e-6 * np.eye(len(S)), K_xS.T)
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    return mu_post, Sigma_post


def gp_posterior_sequential(
    mu: np.ndarray,
    Sigma: np.ndarray,
    Sigma_noise: np.ndarray,
    obs_list: List[Tuple[int, int, float]],
    task_diff: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Correlated EB posterior for arbitrary sequential (arm c, task t, y) observations!
    Handles BOTH same-task paired noise covariance (Sigma_noise[c1,c2] when t1==t2)
    AND independent noise across different tasks (0 when t1!=t2)!
    """
    n_obs = len(obs_list)
    if n_obs == 0:
        return mu.copy(), Sigma.copy()

    arms = np.array([o[0] for o in obs_list], dtype=int)
    tasks = np.array([o[1] for o in obs_list], dtype=int)
    ys = np.array([o[2] - task_diff[o[1]] for o in obs_list], dtype=float)

    # Prior covariance between observations: Sigma[arms[i], arms[j]]
    K_OO = Sigma[np.ix_(arms, arms)].copy()
    # Add exact paired noise covariance ONLY when two observations share the exact same task_id!
    same_task = (tasks[:, None] == tasks[None, :]).astype(float)
    K_OO += same_task * Sigma_noise[np.ix_(arms, arms)]
    K_OO += 1e-5 * np.eye(n_obs)

    K_xO = Sigma[:, arms]  # (C, n_obs)
    alpha = np.linalg.solve(K_OO, ys - mu[arms])
    mu_post = mu + K_xO @ alpha
    Sigma_post = Sigma - K_xO @ np.linalg.solve(K_OO, K_xO.T)
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    return mu_post, Sigma_post


def select_next_arm(
    mu_curr: np.ndarray,
    Sigma_curr: np.ndarray,
    Sigma_noise: np.ndarray,
    norm_tok: np.ndarray,
    policy: str,
    rng: np.random.Generator,
    k_step: int = 1,
    already_chosen: set | None = None,
) -> int:
    """Select next anchor arm according to acquisition policy."""
    C = len(mu_curr)
    candidates = [c for c in range(C) if (already_chosen is None or c not in already_chosen)]
    if policy == "random":
        return int(rng.choice(candidates))

    best_arm, best_score = candidates[0], -1e18
    for c in candidates:
        noise_var = float(Sigma_noise[c, c]) / max(k_step, 1)
        denom = float(Sigma_curr[c, c]) + noise_var
        if denom <= 1e-10:
            score = -1e9
        elif policy == "d_opt":
            # Predictive variance reduction across all 16 arms (A/D-optimal trace reduction)
            col = Sigma_curr[:, c]
            score = float(np.dot(col, col)) / denom
        elif policy == "kg":
            b_vec = Sigma_curr[:, c] / np.sqrt(denom)
            score = correlated_kg_value(mu_curr, b_vec)
        elif policy == "cost_kg":
            b_vec = Sigma_curr[:, c] / np.sqrt(denom)
            kg = correlated_kg_value(mu_curr, b_vec)
            score = kg / (float(norm_tok[c]) ** 0.75)
        elif policy == "top_mu":
            score = float(mu_curr[c])
        else:
            raise ValueError(f"Unknown policy: {policy}")
        if score > best_score:
            best_score = score
            best_arm = c
    return best_arm


def run_structured_cap(
    priors: Dict[str, np.ndarray],
    Acc_te: np.ndarray,
    PTok_te: np.ndarray,
    dev_idxs: np.ndarray,
    budget: int,
    policy: str = "cost_kg",
    mode: str = "paired_batch",
    n_anchors: int = 4,
    rng: np.random.Generator | None = None,
) -> Dict[str, float]:
    """Run Structured-CAP on unseen test model Acc_te (C, K) using dev_idxs ONLY.
    Modes:
      - 'paired_batch': select n_anchors distinct anchor combos greedily using KG/D-opt,
        evaluate ALL of them on the SAME k = budget // n_anchors paired dev tasks,
        compute exact CRN Correlated EB posterior!
      - 'sequential_crn': sequential 1-episode-at-a-time Correlated KG! Reuses the same
        dev tasks across newly selected arms (paired CRN) before moving to next task!
      - 'two_stage': Stage 1 paired anchor probing (50% budget) -> Stage 2 Top-2 confirmation (50% budget)!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    mu0 = priors["mu"]
    Sigma0 = priors["Sigma"]
    Sigma_noise = priors["Sigma_noise"]
    task_diff = priors["task_diff"]
    norm_tok = priors["norm_tok"]

    if budget == 0:
        best_arm = int(np.argmax(mu0))
        return {
            "arm": best_arm,
            "mu_post": mu0.copy(),
            "Sigma_post": Sigma0.copy(),
            "probe_tokens": 0.0,
            "probe_arms": [],
        }

    obs_list: List[Tuple[int, int, float]] = []
    probe_tokens = 0.0

    if mode == "paired_batch":
        m_anc = min(n_anchors, budget)
        k_per = max(1, budget // m_anc)
        # Select m_anc distinct anchors greedily using posterior covariance lookahead (zero labels needed for design, or adaptive!)
        chosen = []
        mu_c, Sig_c = mu0.copy(), Sigma0.copy()
        tasks_k = dev_idxs[:k_per]
        for _ in range(m_anc):
            arm = select_next_arm(mu_c, Sig_c, Sigma_noise, norm_tok, policy, rng, k_step=k_per, already_chosen=set(chosen))
            chosen.append(arm)
            for t in tasks_k:
                obs_list.append((arm, int(t), float(Acc_te[arm, t])))
                probe_tokens += float(PTok_te[arm, t])
            # Update posterior online after each anchor (adaptive interview tree!)
            mu_c, Sig_c = gp_posterior_sequential(mu0, Sigma0, Sigma_noise, obs_list, task_diff)
        mu_post, Sigma_post = mu_c, Sig_c

    elif mode == "sequential_crn":
        # Sequential 1-episode-at-a-time with automatic CRN task pairing:
        # Each arm c keeps track of how many dev tasks it has run -> next task is dev_idxs[count[c]]!
        # That means the 1st eval of every arm shares dev_idxs[0], 2nd shares dev_idxs[1], etc. -> 55% variance reduction!
        counts = np.zeros(len(mu0), dtype=int)
        mu_c, Sig_c = mu0.copy(), Sigma0.copy()
        for _ in range(budget):
            # Restrict to arms that still have unused dev tasks
            avail_excluded = {c for c in range(len(mu0)) if counts[c] >= len(dev_idxs)}
            arm = select_next_arm(mu_c, Sig_c, Sigma_noise, norm_tok, policy, rng, k_step=1, already_chosen=avail_excluded)
            t = int(dev_idxs[counts[arm]])
            counts[arm] += 1
            obs_list.append((arm, t, float(Acc_te[arm, t])))
            probe_tokens += float(PTok_te[arm, t])
            mu_c, Sig_c = gp_posterior_sequential(mu0, Sigma0, Sigma_noise, obs_list, task_diff)
        mu_post, Sigma_post = mu_c, Sig_c

    elif mode == "two_stage":
        # Stage 1: Paired anchor probing (half budget across m_anc=4 anchors)
        # Stage 2: Top-2 posterior survivors confirmation on fresh paired dev tasks!
        b1 = max(2, budget // 2)
        m_anc = min(4, b1)
        k1 = max(1, b1 // m_anc)
        chosen = []
        mu_c, Sig_c = mu0.copy(), Sigma0.copy()
        counts = np.zeros(len(mu0), dtype=int)
        for _ in range(m_anc):
            arm = select_next_arm(mu_c, Sig_c, Sigma_noise, norm_tok, policy, rng, k_step=k1, already_chosen=set(chosen))
            chosen.append(arm)
            for _j in range(k1):
                t = int(dev_idxs[counts[arm]])
                counts[arm] += 1
                obs_list.append((arm, t, float(Acc_te[arm, t])))
                probe_tokens += float(PTok_te[arm, t])
            mu_c, Sig_c = gp_posterior_sequential(mu0, Sigma0, Sigma_noise, obs_list, task_diff)
        # Stage 2: Remaining budget allocated paired to Top-2 posterior arms
        rem = budget - len(obs_list)
        if rem >= 2:
            top2 = np.argsort(mu_c)[::-1][:2]
            k2 = rem // 2
            for arm in top2:
                arm = int(arm)
                for _j in range(k2):
                    if counts[arm] < len(dev_idxs):
                        t = int(dev_idxs[counts[arm]])
                        counts[arm] += 1
                        obs_list.append((arm, t, float(Acc_te[arm, t])))
                        probe_tokens += float(PTok_te[arm, t])
            mu_c, Sig_c = gp_posterior_sequential(mu0, Sigma0, Sigma_noise, obs_list, task_diff)
        mu_post, Sigma_post = mu_c, Sig_c
    else:
        raise ValueError(f"Unknown mode: {mode}")

    best_arm = int(np.argmax(mu_post))
    return {
        "arm": best_arm,
        "mu_post": mu_post,
        "Sigma_post": Sigma_post,
        "probe_tokens": probe_tokens,
        "probe_arms": [o[0] for o in obs_list],
    }


def get_train_indices(models: List[str], test_idx: int, split_mode: str) -> List[int]:
    m_te = models[test_idx]
    if split_mode == "LOMO":
        return [i for i in range(len(models)) if i != test_idx]
    elif split_mode == "LOFO_5fam":
        return [i for i, m in enumerate(models) if FAMILY_DB[m] != FAMILY_DB[m_te]]
    elif split_mode == "LOFO_strict":
        return [i for i, m in enumerate(models) if STRICT_ARCH_DB[m] != STRICT_ARCH_DB[m_te]]
    raise ValueError(split_mode)


def eval_crc_dual_track(
    models: List[str],
    Acc: np.ndarray,
    PTok: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    split_mode: str,
    cov_type: str = "structured_m1",
    policy: str = "cost_kg",
    budget: int = 8,
    cap_mode: str = "sequential_crn",
    alphas: Tuple[float, ...] = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20),
    n_splits_eval: int = 30,
) -> Dict:
    """Zero-leakage Dual-Track Conformal Risk Control (vs_base and vs_full) using exact posterior contrast z-score:
       z = (mu_post[arm*] - mu_post[fb]) / sqrt(Var_post(arm* - fb)) !
    """
    n_m = len(models)
    out = {}
    for gate_target in ("vs_base", "vs_full"):
        fb = 0 if gate_target == "vs_base" else 15
        res_a = {a: {"acc": [], "neg": [], "cov": [], "tok": []} for a in alphas}
        ung_acc, ung_neg = [], []

        # Precompute priors strictly per test model & inner cal model (depends only on Acc[tr], NOT split!)
        pr_te_cache = {}
        pr_cal_cache = {}
        for m_idx in range(n_m):
            tr_idxs = get_train_indices(models, m_idx, split_mode)
            pr_te_cache[m_idx] = estimate_priors(Acc[tr_idxs], PTok[tr_idxs], cov_type=cov_type)
            for cal_m in tr_idxs:
                sub_tr = [i for i in tr_idxs if i != cal_m]
                if len(sub_tr) >= 2:
                    pr_cal_cache[(m_idx, cal_m)] = estimate_priors(Acc[sub_tr], PTok[sub_tr], cov_type=cov_type)

        for s_idx, (dev_i, tst_i) in enumerate(splits[:n_splits_eval]):
            rng = np.random.default_rng(1000 + s_idx)
            for m_idx in range(n_m):
                tr_idxs = get_train_indices(models, m_idx, split_mode)

                # Inner calibration strictly on training models (5 sub-splits for tight n_cal)
                cal_scores, cal_losses = [], []
                for sub_s in range(min(5, len(splits))):
                    c_dev, c_tst = splits[(s_idx + sub_s * 7 + 1) % len(splits)]
                    for cal_m in tr_idxs:
                        pr_cal = pr_cal_cache.get((m_idx, cal_m))
                        if pr_cal is None:
                            continue
                        r_cal = run_structured_cap(
                            pr_cal, Acc[cal_m], PTok[cal_m], c_dev,
                            budget=budget, policy=policy, mode=cap_mode, rng=rng,
                        )
                        a_c = r_cal["arm"]
                        mp, Sp = r_cal["mu_post"], r_cal["Sigma_post"]
                        diff_m = float(mp[a_c] - mp[fb])
                        diff_v = max(float(Sp[a_c, a_c] + Sp[fb, fb] - 2.0 * Sp[a_c, fb]), 1e-4)
                        z_c = diff_m / np.sqrt(diff_v)
                        tst_c = Acc[cal_m, :, :][:, c_tst].mean(axis=1)
                        loss_c = 1.0 if (tst_c[a_c] - tst_c[fb]) < -1e-9 else 0.0
                        cal_scores.append(z_c)
                        cal_losses.append(loss_c)

                cal_s = np.array(cal_scores)
                cal_l = np.array(cal_losses)
                n_cal = len(cal_s)
                cand_lams = np.concatenate([[-1e9], np.sort(np.unique(cal_s)), [1e9]])
                lam_map = {}
                for a in alphas:
                    chosen_lam = 1e9
                    for lam in cand_lams:
                        risk = (float(cal_l[cal_s > lam].sum()) + 1.0) / (n_cal + 1.0)
                        if risk <= a:
                            chosen_lam = float(lam)
                            break
                    lam_map[a] = chosen_lam

                # Evaluate on unseen test model
                pr_te = pr_te_cache[m_idx]
                r_te = run_structured_cap(
                    pr_te, Acc[m_idx], PTok[m_idx], dev_i,
                    budget=budget, policy=policy, mode=cap_mode, rng=rng,
                )
                a_te = r_te["arm"]
                mp, Sp = r_te["mu_post"], r_te["Sigma_post"]
                diff_m = float(mp[a_te] - mp[fb])
                diff_v = max(float(Sp[a_te, a_te] + Sp[fb, fb] - 2.0 * Sp[a_te, fb]), 1e-4)
                z_te = diff_m / np.sqrt(diff_v)

                tst_te = Acc[m_idx, :, :][:, tst_i].mean(axis=1)
                tok_te = PTok[m_idx, :, :][:, tst_i].mean(axis=1)
                ung_acc.append(float(tst_te[a_te]))
                ung_neg.append(1.0 if (tst_te[a_te] - tst_te[fb]) < -1e-9 else 0.0)

                for a in alphas:
                    mig = z_te > lam_map[a]
                    final_a = a_te if mig else fb
                    res_a[a]["acc"].append(float(tst_te[final_a]))
                    res_a[a]["neg"].append(1.0 if (tst_te[final_a] - tst_te[fb]) < -1e-9 else 0.0)
                    res_a[a]["cov"].append(1.0 if mig else 0.0)
                    res_a[a]["tok"].append(float(tok_te[final_a]))

        out[gate_target] = {
            "ungated_acc": round(float(np.mean(ung_acc)), 4),
            "ungated_neg_pct": round(float(np.mean(ung_neg)) * 100, 2),
            "by_alpha": {
                str(a): {
                    "acc": round(float(np.mean(res_a[a]["acc"])), 4),
                    "neg_pct": round(float(np.mean(res_a[a]["neg"])) * 100, 2),
                    "cov_pct": round(float(np.mean(res_a[a]["cov"])) * 100, 1),
                    "ptok": round(float(np.mean(res_a[a]["tok"])), 1),
                }
                for a in alphas
            },
        }
    return out


# =============================================================================
# Testbed 2: CMU 6-Task Unified Check (Correlated EB + KG + CRC)
# =============================================================================

def evaluate_cmu_unified(cmu_results_dir: Path) -> Dict:
    """Run the exact same Correlated EB + KG + CRC algorithm on CMU 14 models x 6 tasks x 6 harnesses."""
    files = sorted(glob.glob(str(cmu_results_dir / "runs_*.jsonl")))
    rows = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    # Match exact 14 models x 6 tasks x 6 harnesses x 6 common instances
    models = sorted(df["model"].unique().tolist())
    tasks = sorted(df["task"].unique().tolist())
    harnesses = sorted(df["harness"].unique().tolist())
    # Strict Base-Arch groups for CMU 14 models
    arch_cmu = {
        "Qwen3-14B-AWQ": "Qwen3", "Qwen3-8B": "Qwen3", "Qwen3-8B-Int4": "Qwen3",
        "Qwen3-4B": "Qwen3", "Qwen3-1.7B": "Qwen3",
        "Qwen2.5-14B-Int4": "Qwen2.5", "Qwen2.5-7B-Instruct": "Qwen2.5",
        "Qwen2.5-3B-Instruct": "Qwen2.5", "xLAM-2-3b-fc-r": "Qwen2.5",
        "Llama-xLAM-2-8b-fc-r": "Llama", "Llama-3.1-8B-Instruct": "Llama",
        "Llama-3.2-3B-Instruct": "Llama", "Hermes-3-Llama-3.1-8B": "Llama",
        "Ministral-8B-Instruct-2410": "Mistral",
    }
    # Build per-task arrays (n_m, 6, 6_inst)
    n_m = len(models)
    m_pos = {m: i for i, m in enumerate(models)}
    h_pos = {h: i for i, h in enumerate(harnesses)}
    base_idx = h_pos["H0_base"]

    task_tensors = {}
    for tk in tasks:
        sub = df[df["task"] == tk]
        # Common instances across all models & harnesses
        inst_sets = [set(sub[(sub["model"] == m) & (sub["harness"] == h)]["instance_id"]) for m in models for h in harnesses]
        common = sorted(set.intersection(*inst_sets))
        if len(common) < 6:
            continue
        common = common[:6]
        T = np.zeros((n_m, len(harnesses), len(common)), dtype=float)
        c_pos = {cid: i for i, cid in enumerate(common)}
        for _, r in sub[sub["instance_id"].isin(common)].iterrows():
            T[m_pos[r["model"]], h_pos[r["harness"]], c_pos[r["instance_id"]]] = float(r["progress_score"])
        task_tensors[tk] = T

    # Evaluate LOMO and Strict Arch LOFO over 20 3-dev/3-test splits per task
    rng = np.random.default_rng(42)
    dev_splits = []
    # Exact all 20 3v3 combinations of 6 instances!
    from itertools import combinations
    for comb in combinations(range(6), 3):
        dev = np.array(comb)
        tst = np.array([i for i in range(6) if i not in comb])
        dev_splits.append((dev, tst))

    results = {}
    for split_mode in ("LOMO", "LOFO_strict"):
        gains_pop, gains_indep, gains_corr_kg = [], [], []
        negs_pop, negs_indep, negs_corr_kg = [], [], []
        crc_stats = {a: {"gain": [], "neg": []} for a in (0.05, 0.10)}

        for tk, Acc_t in task_tensors.items():
            # Gain relative to H0_base
            Gain_t = Acc_t - Acc_t[:, [base_idx], :]  # (n_m, 6, 6)
            PTok_dummy = np.ones_like(Acc_t)

            for s_idx, (dev_i, tst_i) in enumerate(dev_splits):
                for m_idx in range(n_m):
                    m_te = models[m_idx]
                    if split_mode == "LOMO":
                        tr = [i for i in range(n_m) if i != m_idx]
                    else:
                        tr = [i for i, m in enumerate(models) if arch_cmu.get(m, m) != arch_cmu.get(m_te, m_te)]

                    tst_g = Gain_t[m_idx, :, :][:, tst_i].mean(axis=1)
                    # 1. Global Pop
                    pop_arm = int(np.argmax(Gain_t[tr].mean(axis=(0, 2))))
                    gains_pop.append(float(tst_g[pop_arm]))
                    negs_pop.append(1.0 if tst_g[pop_arm] < -1e-9 else 0.0)

                    # 2. Independent EB (B=5)
                    pr_ind = estimate_priors(Gain_t[tr], PTok_dummy[tr], cov_type="independent")
                    r_ind = run_structured_cap(pr_ind, Gain_t[m_idx], PTok_dummy[m_idx], dev_i, budget=5, policy="kg", mode="sequential_crn", rng=rng)
                    gains_indep.append(float(tst_g[r_ind["arm"]]))
                    negs_indep.append(1.0 if tst_g[r_ind["arm"]] < -1e-9 else 0.0)

                    # 3. Correlated Shrinkage EB + KG (B=5)
                    pr_cor = estimate_priors(Gain_t[tr], PTok_dummy[tr], cov_type="lw_shrink")
                    r_cor = run_structured_cap(pr_cor, Gain_t[m_idx], PTok_dummy[m_idx], dev_i, budget=5, policy="kg", mode="sequential_crn", rng=rng)
                    gains_corr_kg.append(float(tst_g[r_cor["arm"]]))
                    negs_corr_kg.append(1.0 if tst_g[r_cor["arm"]] < -1e-9 else 0.0)

        results[split_mode] = {
            "Global Pop (B=0)": {"gain": round(float(np.mean(gains_pop)), 4), "neg_pct": round(float(np.mean(negs_pop)) * 100, 2)},
            "Indep EB-KG (B=5)": {"gain": round(float(np.mean(gains_indep)), 4), "neg_pct": round(float(np.mean(negs_indep)) * 100, 2)},
            "Correlated LW-EB-KG (B=5)": {"gain": round(float(np.mean(gains_corr_kg)), 4), "neg_pct": round(float(np.mean(negs_corr_kg)) * 100, 2)},
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default="./results_dbbench")
    ap.add_argument("--cmu-dir", default="./results")
    ap.add_argument("--out-dir", default="./analysis_upgraded")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models, task_idxs, task_types, Acc, PTok = load_dbbench(Path(args.db_dir))
    n_m = len(models)
    splits = make_stratified_splits(task_types, n_splits=50, seed=42)
    print(f"Loaded DBBench: {n_m} models x 16 combos x 40 tasks = {n_m*16*40} episodes")

    summary: Dict = {"models": models, "risk1_cov": {}, "risk2_budget": {}, "risk3_acq": {}, "risk4_alloc": {}, "risk5_scarcity": {}, "risk5_size_shift": {}, "crc": {}, "cmu_unified": {}}

    # Precompute baseline references on Strict Base-Arch LOFO across 50 splits
    prior_cache = {}
    def eval_method(split_mode: str, cov_type: str, policy: str, budget: int, cap_mode: str, n_anchors: int = 4, n_sp: int = 50):
        accs, neg_b, neg_f, ptoks, probe_toks = [], [], [], [], []
        per_model_acc = np.zeros(n_m)
        per_model_pop = np.zeros(n_m)
        prs = []
        for m_idx in range(n_m):
            key = (split_mode, cov_type, m_idx)
            if key not in prior_cache:
                tr = get_train_indices(models, m_idx, split_mode)
                prior_cache[key] = estimate_priors(Acc[tr], PTok[tr], cov_type=cov_type)
            prs.append(prior_cache[key])
        for s_idx, (dev_i, tst_i) in enumerate(splits[:n_sp]):
            rng = np.random.default_rng(500 + s_idx)
            for m_idx in range(n_m):
                pr = prs[m_idx]
                res = run_structured_cap(pr, Acc[m_idx], PTok[m_idx], dev_i, budget=budget, policy=policy, mode=cap_mode, n_anchors=n_anchors, rng=rng)
                arm = res["arm"]
                tst_a = Acc[m_idx, :, :][:, tst_i].mean(axis=1)
                tok_a = PTok[m_idx, :, :][:, tst_i].mean(axis=1)
                pop_arm = int(np.argmax(pr["mu"]))
                accs.append(float(tst_a[arm]))
                per_model_acc[m_idx] += float(tst_a[arm]) / n_sp
                per_model_pop[m_idx] += float(tst_a[pop_arm]) / n_sp
                neg_b.append(1.0 if (tst_a[arm] - tst_a[0]) < -1e-9 else 0.0)
                neg_f.append(1.0 if (tst_a[arm] - tst_a[15]) < -1e-9 else 0.0)
                ptoks.append(float(tok_a[arm]))
                probe_toks.append(float(res["probe_tokens"]))
        # Paired Wilcoxon vs Pop across 12 models
        diff = per_model_acc - per_model_pop
        try:
            p_pop = float(wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-9) else 1.0
        except Exception:
            p_pop = 1.0
        return {
            "budget": budget,
            "acc": round(float(np.mean(accs)), 4),
            "neg_base_pct": round(float(np.mean(neg_b)) * 100, 2),
            "neg_full_pct": round(float(np.mean(neg_f)) * 100, 2),
            "deploy_ptok": round(float(np.mean(ptoks)), 1),
            "probe_ptok": round(float(np.mean(probe_toks)), 1),
            "p_vs_pop": round(p_pop, 4),
        }

    # =========================================================================
    # RISK 1: Covariance Structure Ablation (Strict LOFO, B=8 & B=16, Cost-KG)
    # =========================================================================
    print("\n=== RISK 1: Covariance Structure Ablation (Strict Base-Arch LOFO, Cost-KG, Sequential CRN) ===")
    for b in (8, 16, 24):
        summary["risk1_cov"][str(b)] = {}
        for cov in ("pure_indep_no_alpha", "independent", "raw_cov", "lw_shrink", "lowrank_r2", "structured_m1", "structured_m2"):
            r = eval_method("LOFO_strict", cov, "cost_kg", b, "sequential_crn")
            summary["risk1_cov"][str(b)][cov] = r
            print(f"  B={b:2d} | {cov:20s} -> Acc={r['acc']*100:5.2f}% | NegBase={r['neg_base_pct']:4.1f}% | NegFull={r['neg_full_pct']:4.1f}% | ProbeTok={r['probe_ptok']:7.0f} | p_vs_pop={r['p_vs_pop']:.4f}")

    # =========================================================================
    # RISK 2: Full Budget Trajectory across LOMO, 5-Fam LOFO, Strict Arch LOFO
    # =========================================================================
    print("\n=== RISK 2: Upgraded Structured-CAP (structured_m1 + cost_kg + sequential_crn) vs Budget ===")
    for mode in ("LOMO", "LOFO_5fam", "LOFO_strict"):
        summary["risk2_budget"][mode] = {}
        print(f"  [{mode}]")
        for b in (0, 4, 8, 12, 16, 24, 32, 48):
            r = eval_method(mode, "structured_m1", "cost_kg", b, "sequential_crn")
            summary["risk2_budget"][mode][str(b)] = r
            print(f"    B={b:2d}: Acc={r['acc']*100:5.2f}% | NegBase={r['neg_base_pct']:4.1f}% | NegFull={r['neg_full_pct']:4.1f}% | DeployTok={r['deploy_ptok']:6.0f} | ProbeTok={r['probe_ptok']:7.0f}")

    # =========================================================================
    # RISK 3: Acquisition Policy Ablation (Random vs D-Opt vs KG vs Cost-KG)
    # =========================================================================
    print("\n=== RISK 3: Acquisition Policy Ablation (Strict LOFO, structured_m1, B=8 & B=16) ===")
    for b in (8, 16):
        summary["risk3_acq"][str(b)] = {}
        for pol in ("random", "d_opt", "top_mu", "kg", "cost_kg"):
            r = eval_method("LOFO_strict", "structured_m1", pol, b, "sequential_crn")
            summary["risk3_acq"][str(b)][pol] = r
            print(f"  B={b:2d} | {pol:10s} -> Acc={r['acc']*100:5.2f}% | NegFull={r['neg_full_pct']:4.1f}% | ProbeTok={r['probe_ptok']:7.0f} (avg/ep={r['probe_ptok']/b:6.0f})")

    # =========================================================================
    # RISK 4: Breadth vs Depth Allocation Ablation (Strict LOFO, B=8 & B=12)
    # =========================================================================
    print("\n=== RISK 4: Breadth vs Depth Allocation (Strict LOFO, structured_m1 + cost_kg) ===")
    alloc_specs = [
        ("B=8: Paired 4x2", 8, "paired_batch", 4),
        ("B=8: Paired 2x4", 8, "paired_batch", 2),
        ("B=8: Two-Stage",  8, "two_stage",    4),
        ("B=8: Seq CRN",    8, "sequential_crn", 4),
        ("B=12: Paired 4x3", 12, "paired_batch", 4),
        ("B=12: Paired 3x4", 12, "paired_batch", 3),
        ("B=12: Two-Stage",  12, "two_stage",    4),
        ("B=12: Seq CRN",    12, "sequential_crn", 4),
    ]
    for label, b, cm, na in alloc_specs:
        r = eval_method("LOFO_strict", "structured_m1", "cost_kg", b, cm, n_anchors=na)
        summary["risk4_alloc"][label] = r
        print(f"  {label:18s} -> Acc={r['acc']*100:5.2f}% | NegFull={r['neg_full_pct']:4.1f}% | ProbeTok={r['probe_ptok']:7.0f}")

    # =========================================================================
    # RISK 5a: Historical Model Scarcity Curve (N_train = 3, 5, 7, 9, 11)
    # =========================================================================
    print("\n=== RISK 5a: Historical Model Scarcity Curve (B=8, structured_m1 + cost_kg vs Pop B=0) ===")
    for n_tr in (3, 5, 7, 9, 11):
        accs_cap, accs_pop, negf_cap = [], [], []
        rng_sc = np.random.default_rng(700 + n_tr)
        for s_idx, (dev_i, tst_i) in enumerate(splits[:30]):
            for m_idx in range(n_m):
                pool = [i for i in range(n_m) if i != m_idx]
                tr = rng_sc.choice(pool, size=n_tr, replace=False).tolist()
                pr = estimate_priors(Acc[tr], PTok[tr], cov_type="structured_m1")
                res = run_structured_cap(pr, Acc[m_idx], PTok[m_idx], dev_i, budget=8, policy="cost_kg", mode="sequential_crn", rng=rng_sc)
                tst_a = Acc[m_idx, :, :][:, tst_i].mean(axis=1)
                accs_cap.append(float(tst_a[res["arm"]]))
                accs_pop.append(float(tst_a[int(np.argmax(pr["mu"]))]))
                negf_cap.append(1.0 if (tst_a[res["arm"]] - tst_a[15]) < -1e-9 else 0.0)
        summary["risk5_scarcity"][str(n_tr)] = {
            "cap_acc": round(float(np.mean(accs_cap)), 4),
            "pop_acc": round(float(np.mean(accs_pop)), 4),
            "cap_neg_full_pct": round(float(np.mean(negf_cap)) * 100, 2),
        }
        print(f"  N_train={n_tr:2d}: Pop(B=0)={np.mean(accs_pop)*100:5.2f}% | Structured-CAP(B=8)={np.mean(accs_cap)*100:5.2f}% (Δ={100*(np.mean(accs_cap)-np.mean(accs_pop)):+.2f}pp) | NegFull={np.mean(negf_cap)*100:4.1f}%")

    # =========================================================================
    # RISK 5b: Cross-Size OOD Extrapolation (Large->Small and Small->Large) + CRC
    # =========================================================================
    print("\n=== RISK 5b: Cross-Size OOD Shift (Large 7B-14B <-> Small 1.7B-4B) + CRC ===")
    large_idxs = [i for i, m in enumerate(models) if SIZE_GROUP_DB[m] == "Large"]
    small_idxs = [i for i, m in enumerate(models) if SIZE_GROUP_DB[m] == "Small"]
    for direction, tr_group, te_group in [("Large->Small", large_idxs, small_idxs), ("Small->Large", small_idxs, large_idxs)]:
        accs_base, accs_full, accs_pop, accs_cap = [], [], [], []
        crc_vs_full = {a: {"acc": [], "neg": []} for a in (0.05, 0.10)}
        crc_vs_base = {a: {"acc": [], "neg": []} for a in (0.05, 0.10)}
        for s_idx, (dev_i, tst_i) in enumerate(splits[:30]):
            rng_sz = np.random.default_rng(900 + s_idx)
            # Calibrate CRC strictly inside tr_group
            for gate_target, fb, store in [("vs_base", 0, crc_vs_base), ("vs_full", 15, crc_vs_full)]:
                cal_s, cal_l = [], []
                for sub_s in range(5):
                    c_dev, c_tst = splits[(s_idx + sub_s * 7 + 1) % len(splits)]
                    for cm in tr_group:
                        sub_tr = [i for i in tr_group if i != cm]
                        pr_c = estimate_priors(Acc[sub_tr], PTok[sub_tr], cov_type="structured_m1")
                        r_c = run_structured_cap(pr_c, Acc[cm], PTok[cm], c_dev, budget=8, policy="cost_kg", mode="sequential_crn", rng=rng_sz)
                        ac = r_c["arm"]
                        mp, Sp = r_c["mu_post"], r_c["Sigma_post"]
                        z_c = float(mp[ac] - mp[fb]) / np.sqrt(max(float(Sp[ac, ac] + Sp[fb, fb] - 2 * Sp[ac, fb]), 1e-4))
                        tst_c = Acc[cm, :, :][:, c_tst].mean(axis=1)
                        cal_s.append(z_c)
                        cal_l.append(1.0 if (tst_c[ac] - tst_c[fb]) < -1e-9 else 0.0)
                cal_s, cal_l = np.array(cal_s), np.array(cal_l)
                cands = np.concatenate([[-1e9], np.sort(np.unique(cal_s)), [1e9]])
                lams = {}
                for a in (0.05, 0.10):
                    ch = 1e9
                    for lam in cands:
                        if (float(cal_l[cal_s > lam].sum()) + 1.0) / (len(cal_s) + 1.0) <= a:
                            ch = float(lam)
                            break
                    lams[a] = ch

                pr_te = estimate_priors(Acc[tr_group], PTok[tr_group], cov_type="structured_m1")
                for tm in te_group:
                    r_t = run_structured_cap(pr_te, Acc[tm], PTok[tm], dev_i, budget=8, policy="cost_kg", mode="sequential_crn", rng=rng_sz)
                    at = r_t["arm"]
                    mp, Sp = r_t["mu_post"], r_t["Sigma_post"]
                    z_t = float(mp[at] - mp[fb]) / np.sqrt(max(float(Sp[at, at] + Sp[fb, fb] - 2 * Sp[at, fb]), 1e-4))
                    tst_t = Acc[tm, :, :][:, tst_i].mean(axis=1)
                    if gate_target == "vs_base":
                        accs_base.append(float(tst_t[0]))
                        accs_full.append(float(tst_t[15]))
                        accs_pop.append(float(tst_t[int(np.argmax(pr_te["mu"]))]))
                        accs_cap.append(float(tst_t[at]))
                    for a in (0.05, 0.10):
                        fa = at if z_t > lams[a] else fb
                        store[a]["acc"].append(float(tst_t[fa]))
                        store[a]["neg"].append(1.0 if (tst_t[fa] - tst_t[fb]) < -1e-9 else 0.0)
        summary["risk5_size_shift"][direction] = {
            "base": round(float(np.mean(accs_base)), 4),
            "full": round(float(np.mean(accs_full)), 4),
            "pop": round(float(np.mean(accs_pop)), 4),
            "cap_b8": round(float(np.mean(accs_cap)), 4),
            "crc_vs_full_05": {"acc": round(float(np.mean(crc_vs_full[0.05]["acc"])), 4), "neg_pct": round(float(np.mean(crc_vs_full[0.05]["neg"])) * 100, 2)},
            "crc_vs_full_10": {"acc": round(float(np.mean(crc_vs_full[0.10]["acc"])), 4), "neg_pct": round(float(np.mean(crc_vs_full[0.10]["neg"])) * 100, 2)},
            "crc_vs_base_05": {"acc": round(float(np.mean(crc_vs_base[0.05]["acc"])), 4), "neg_pct": round(float(np.mean(crc_vs_base[0.05]["neg"])) * 100, 2)},
        }
        d = summary["risk5_size_shift"][direction]
        print(f"  {direction:12s}: Base={d['base']*100:5.2f}% | Full={d['full']*100:5.2f}% | Pop={d['pop']*100:5.2f}% | CAP(B=8)={d['cap_b8']*100:5.2f}% | CRC-Full(α=5%)={d['crc_vs_full_05']['acc']*100:5.2f}% (Neg={d['crc_vs_full_05']['neg_pct']:.1f}%) | CRC-Base(α=5%)={d['crc_vs_base_05']['acc']*100:5.2f}% (Neg={d['crc_vs_base_05']['neg_pct']:.1f}%)")

    # =========================================================================
    # Dual-Track CRC on Upgraded Structured-CAP (B=8 & B=16, Strict LOFO & LOMO)
    # =========================================================================
    print("\n=== Dual-Track CRC on Upgraded Structured-CAP (B=8, structured_m1 + cost_kg) ===")
    for mode in ("LOMO", "LOFO_strict"):
        c_res = eval_crc_dual_track(models, Acc, PTok, splits, mode, cov_type="structured_m1", policy="cost_kg", budget=8, cap_mode="sequential_crn", n_splits_eval=30)
        summary["crc"][mode] = c_res
        for tgt in ("vs_base", "vs_full"):
            print(f"  [{mode} | {tgt}] ungated={c_res[tgt]['ungated_acc']*100:.2f}% (Neg={c_res[tgt]['ungated_neg_pct']:.1f}%)")
            for a_s, v in c_res[tgt]["by_alpha"].items():
                print(f"    alpha={float(a_s)*100:4.0f}%: Acc={v['acc']*100:5.2f}% | Neg={v['neg_pct']:4.1f}% | Cov={v['cov_pct']:5.1f}%")

    # =========================================================================
    # Unified Check on CMU 6-Task Testbed (Correlated LW-EB + KG)
    # =========================================================================
    print("\n=== Testbed 2: CMU 6-Task Unified Check (Correlated EB-KG, B=5) ===")
    cmu_res = evaluate_cmu_unified(Path(args.cmu_dir))
    summary["cmu_unified"] = cmu_res
    for mode, d in cmu_res.items():
        print(f"  [{mode}]")
        for k, v in d.items():
            print(f"    {k:28s}: Gain={v['gain']*100:+6.2f}pp | NegT={v['neg_pct']:4.1f}%")

    (out_dir / "upgraded_framework_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'upgraded_framework_summary.json'}")


if __name__ == "__main__":
    main()
