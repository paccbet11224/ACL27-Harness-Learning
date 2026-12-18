"""Publication-grade statistical analysis & 4 acceptance figures for Harness Migration Pilot.
Evaluates:
  1. Low-rank structure of double-centered Model x (Task, Patch) residual R vs 1000x permutation null.
  2. Cross-model negative transfer, patch sign-reversals, and non-monotonic stacking (H0 vs C1 vs H3 vs Best Atomic vs C2).
  3. Profile alignment & diagnostic comparison: Static Micro-Probes vs Base-Trajectory Behavioral Fingerprints.
  4. Strict Leave-One-Model-Out (LOMO) & Leave-One-Family-Out (LOFO) cold-start patch recommendation vs Global Popularity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

ATOMIC_PATCHES = [
    "H1_lean_tool",
    "H2_guardrail_hook",
    "H3_plan_skeleton",
    "H4_compact_context",
    "H5_macro_tool",
]

MODEL_FAMILY = {
    "Qwen3-8B": "Qwen3",
    "Qwen3-8B-Int4": "Qwen3",
    "Qwen3-4B": "Qwen3",
    "Qwen3-8B-Think": "Qwen3-Think",
    "Qwen2.5-14B-Int4": "Qwen2.5",
    "Qwen2.5-7B-Instruct": "Qwen2.5",
    "Qwen2.5-3B-Instruct": "Qwen2.5",
    "Qwen2.5-Coder-7B-Instruct": "Qwen2.5",
    "Llama-3.1-8B-Instruct": "Llama",
    "Llama-3.2-3B-Instruct": "Llama",
    "Mistral-7B-Instruct-v0.3": "Mistral",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1",
    "Phi-4-mini-instruct": "Phi",
}


def load_all_results(results_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for f in sorted(results_dir.glob("runs_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["model", "task", "harness", "instance_id"], keep="last")
        # Keep only models that completed all 3 tasks x 8 harnesses
        valid_models = []
        for m, g in df.groupby("model"):
            if g["task"].nunique() == 3 and g["harness"].nunique() == 8 and len(g) >= 144:
                valid_models.append(m)
        df = df[df["model"].isin(valid_models)].copy()
        # Align strictly on common (task, instance_id) shared across all valid models
        common_pairs = None
        for m in sorted(valid_models):
            pairs = set(zip(df[df["model"] == m]["task"], df[df["model"] == m]["instance_id"]))
            common_pairs = pairs if common_pairs is None else (common_pairs & pairs)
        if common_pairs:
            mask = [pair in common_pairs for pair in zip(df["task"], df["instance_id"])]
            df = df[mask].copy()

    p_rows = []
    for f in sorted(results_dir.glob("probes_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        row = {"model": d["model"], **d["features"]}
        p_rows.append(row)
    pdf = pd.DataFrame(p_rows).drop_duplicates(subset=["model"]).set_index("model")
    return df, pdf


def build_base_telemetry_profile(df: pd.DataFrame, tasks: List[str], n_probe_eps: int = 3) -> pd.DataFrame:
    """Extract behavioral failure fingerprint from ONLY the first `n_probe_eps` cheap H0_base episodes per task."""
    h0 = df[df["harness"] == "H0_base"].copy()
    h0["is_overflow"] = (h0["stop_reason"] == "context_overflow").astype(float)
    h0["is_loop_abort"] = (h0["stop_reason"] == "loop_abort").astype(float)
    h0["is_max_steps"] = (h0["stop_reason"] == "max_steps").astype(float)

    feats = {}
    for m, gm in h0.groupby("model"):
        row = {}
        for t in tasks:
            gt = gm[gm["task"] == t].sort_values("instance_id").head(n_probe_eps)
            row[f"{t}_base_prog"] = float(gt["progress_score"].mean())
            row[f"{t}_steps"] = float(gt["steps"].mean())
            row[f"{t}_tool_calls"] = float(gt["tool_calls"].mean())
            row[f"{t}_tool_err"] = float(gt["tool_errors"].mean())
            row[f"{t}_malformed"] = float(gt["malformed_tool_calls"].mean())
            row[f"{t}_dup_loop"] = float(gt["dup_loop_calls"].mean())
            row[f"{t}_overflow"] = float(gt["is_overflow"].mean())
            row[f"{t}_loop_abort"] = float(gt["is_loop_abort"].mean())
            row[f"{t}_prompt_tok"] = float(gt["prompt_tokens"].mean()) / 10000.0
        feats[m] = row
    return pd.DataFrame.from_dict(feats, orient="index")


def build_gain_matrix(df: pd.DataFrame, metric: str = "progress_score") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg = df.groupby(["model", "task", "harness"])[metric].mean().unstack("harness")
    tasks = sorted(df["task"].unique())
    models = sorted(agg.index.get_level_values("model").unique())

    gain_cols, raw_cols = {}, {}
    for t in tasks:
        for p in ATOMIC_PATCHES:
            col = f"{t}:{p.split('_')[0]}"
            vals, rvals = [], []
            for m in models:
                if (m, t) in agg.index and "H0_base" in agg.columns and p in agg.columns:
                    bv, pv = agg.loc[(m, t), "H0_base"], agg.loc[(m, t), p]
                    vals.append(float(pv - bv) if pd.notna(bv) and pd.notna(pv) else np.nan)
                    rvals.append(float(pv) if pd.notna(pv) else np.nan)
                else:
                    vals.append(np.nan)
                    rvals.append(np.nan)
            gain_cols[col] = vals
            raw_cols[col] = rvals

    G = pd.DataFrame(gain_cols, index=models).dropna(axis=0, how="any")
    G_raw = pd.DataFrame(raw_cols, index=models).loc[G.index]

    M = G.values.astype(float)
    mu = M.mean()
    R_vals = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + mu
    R = pd.DataFrame(R_vals, index=G.index, columns=G.columns)
    return G, R, G_raw


def svd_explained_var(mat: np.ndarray) -> np.ndarray:
    _, s, _ = np.linalg.svd(mat, full_matrices=False)
    var = s ** 2
    tot = var.sum()
    return np.cumsum(var) / tot if tot > 1e-12 else np.zeros_like(var)


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 2) -> float:
    rel = y_true - y_true.min() + 1e-6
    order_pred = np.argsort(-y_pred)[:k]
    order_ideal = np.argsort(-rel)[:k]
    dcg = sum(rel[idx] / np.log2(rank + 2) for rank, idx in enumerate(order_pred))
    idcg = sum(rel[idx] / np.log2(rank + 2) for rank, idx in enumerate(order_ideal))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def _inductive_mf_predict(X_tr: np.ndarray, G_tr: np.ndarray, X_te: np.ndarray, rank: int = 2) -> np.ndarray:
    """Standardize non-constant features on train only, project into train Bias-MF latent space via RidgeCV."""
    stds = X_tr.std(axis=0)
    keep = stds > 1e-8
    col_bias = G_tr.mean(axis=0)
    if not np.any(keep):
        return col_bias.copy()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[:, keep])
    X_te_s = scaler.transform(X_te[:, keep])

    mu_tr = G_tr.mean()
    R_tr = G_tr - G_tr.mean(axis=1, keepdims=True) - col_bias[None, :] + mu_tr
    U_tr, S_tr, Vt_tr = np.linalg.svd(R_tr, full_matrices=False)
    r = min(rank, len(S_tr))
    U_lat = U_tr[:, :r] * S_tr[:r]
    V_lat = Vt_tr[:r, :]

    mapper = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(X_tr_s, U_lat)
    u_hat = np.atleast_1d(mapper.predict(X_te_s)[0])
    return col_bias + (u_hat @ V_lat)


def evaluate_cold_start(
    G: pd.DataFrame,
    pdf_static: pd.DataFrame,
    pdf_telem: pd.DataFrame,
    base_scores: pd.Series,
    tasks: List[str],
    mode: str = "LOMO",
) -> pd.DataFrame:
    common = [m for m in G.index if m in pdf_static.index and m in pdf_telem.index]
    G_c = G.loc[common]
    X_stat = pdf_static.loc[common].fillna(0.0)
    X_tel = pdf_telem.loc[common].fillna(0.0)
    X_hyb = pd.concat([X_stat, X_tel], axis=1)
    b_c = base_scores.reindex(common).fillna(0.0)

    records = []
    cols = list(G_c.columns)
    for m_test in common:
        if mode == "LOFO":
            fam_test = MODEL_FAMILY.get(m_test, m_test)
            train_models = [m for m in common if MODEL_FAMILY.get(m, m) != fam_test]
        else:
            train_models = [m for m in common if m != m_test]
        if len(train_models) < 3:
            continue

        G_tr = G_c.loc[train_models].values
        G_te = G_c.loc[m_test].values
        col_bias = G_tr.mean(axis=0)

        # Baselines & Profile-driven Inductive Bias-MF
        pred_pop = col_bias.copy()
        pred_base1d = _inductive_mf_predict(
            b_c.loc[train_models].values.reshape(-1, 1), G_tr, np.array([[b_c.loc[m_test]]]), rank=1
        )
        pred_static = _inductive_mf_predict(X_stat.loc[train_models].values, G_tr, X_stat.loc[[m_test]].values, rank=2)
        pred_telem = _inductive_mf_predict(X_tel.loc[train_models].values, G_tr, X_tel.loc[[m_test]].values, rank=2)
        pred_hyb = _inductive_mf_predict(X_hyb.loc[train_models].values, G_tr, X_hyb.loc[[m_test]].values, rank=2)

        for t in tasks:
            idxs = [i for i, c in enumerate(cols) if c.startswith(f"{t}:")]
            y_true = G_te[idxs]
            oracle_best = float(np.max(y_true))
            rand_mean = float(np.mean(y_true))

            # Task-specific Base-Telemetry (only using H0 telemetry from task t itself!)
            t_cols = [c for c in X_tel.columns if c.startswith(f"{t}_")]
            pred_telem_t = _inductive_mf_predict(
                X_tel.loc[train_models, t_cols].values, G_tr[:, idxs], X_tel.loc[[m_test], t_cols].values, rank=2
            )

            # Cross-Task Collaborative MF (r=2): observe gains on the OTHER 2 tasks -> predict held-out task t!
            obs_other = [i for i, c in enumerate(cols) if not c.startswith(f"{t}:")]
            mu_tr = G_tr.mean()
            R_tr = G_tr - G_tr.mean(axis=1, keepdims=True) - col_bias[None, :] + mu_tr
            _, _, Vt_tr = np.linalg.svd(R_tr, full_matrices=False)
            r_ct = min(2, Vt_tr.shape[0])
            V_obs = Vt_tr[:r_ct, obs_other].T
            V_te = Vt_tr[:r_ct, idxs].T
            r_obs = G_te[obs_other] - col_bias[obs_other]
            r_obs = r_obs - r_obs.mean()
            u_ct = np.linalg.solve(V_obs.T @ V_obs + 0.05 * np.eye(r_ct), V_obs.T @ r_obs)
            pred_cross_task_mf = col_bias[idxs] + V_te @ u_ct

            for mname, pred_vec in [
                ("Random", None),
                ("Base-Score (1D)", pred_base1d[idxs]),
                ("Global Popularity", pred_pop[idxs]),
                ("Static Probes + MF", pred_static[idxs]),
                ("H0 Telemetry + MF", pred_telem_t),
                ("Cross-Task MF (r=2)", pred_cross_task_mf),
                ("Oracle", y_true),
            ]:
                if mname == "Random":
                    top1_gain = rand_mean
                    ndcg2 = float(np.mean([ndcg_at_k(y_true, np.random.RandomState(s).randn(len(y_true)), 2) for s in range(50)]))
                else:
                    best_i = int(np.argmax(pred_vec))
                    top1_gain = float(y_true[best_i])
                    ndcg2 = ndcg_at_k(y_true, pred_vec, 2)
                records.append({
                    "mode": mode,
                    "model": m_test,
                    "task": t,
                    "method": mname,
                    "top1_gain": top1_gain,
                    "regret": oracle_best - top1_gain,
                    "ndcg2": ndcg2,
                })
    return pd.DataFrame(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--out-dir", default="./analysis")
    ap.add_argument("--metric", default="progress_score")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, pdf_static = load_all_results(res_dir)
    tasks = sorted(df["task"].unique())
    print(f"Loaded {len(df)} aligned episodes across {df['model'].nunique()} complete models: {sorted(df['model'].unique())}")

    G, R, G_raw = build_gain_matrix(df, metric=args.metric)
    G_cmu, R_cmu, _ = build_gain_matrix(df, metric="cmu_score")
    pdf_telem = build_base_telemetry_profile(df, tasks, n_probe_eps=3)
    base_scores = df[df["harness"] == "H0_base"].groupby("model")[args.metric].mean()

    # =========================================================================
    # FIG 1: Low-Rank Singular Value Spectrum vs 1000x Permutation Null
    # =========================================================================
    cum_real = svd_explained_var(R.values)
    rng = np.random.RandomState(42)
    null_curves = []
    for _ in range(1000):
        perm = R.values.copy()
        for c in range(perm.shape[1]):
            rng.shuffle(perm[:, c])
        perm = perm - perm.mean(axis=1, keepdims=True) - perm.mean(axis=0, keepdims=True) + perm.mean()
        null_curves.append(svd_explained_var(perm))
    null_arr = np.array(null_curves)
    null_mean = null_arr.mean(axis=0)
    null_hi = np.percentile(null_arr, 95, axis=0)
    null_lo = np.percentile(null_arr, 5, axis=0)
    p_vals = {f"rank{r}": float(np.mean(null_arr[:, r - 1] >= cum_real[r - 1])) for r in range(1, min(5, len(cum_real) + 1))}

    ranks = np.arange(1, len(cum_real) + 1)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=160)
    ax.plot(ranks, cum_real * 100, "o-", color="#1565c0", lw=2.5, ms=7, label=f"Observed Residual R ({len(G)} models)")
    ax.plot(ranks, null_mean * 100, "--", color="#555555", lw=1.8, label="Random Permutation Null (Mean)")
    ax.fill_between(ranks, null_lo * 100, null_hi * 100, color="#aaaaaa", alpha=0.35, label="Null 5%–95% Band (1000x)")
    for r_i in [1, 2, 3]:
        if r_i <= len(cum_real):
            pv = p_vals[f"rank{r_i}"]
            ax.annotate(
                f"Rank {r_i}: {cum_real[r_i-1]*100:.1f}%\n(p={pv:.3f})",
                xy=(r_i, cum_real[r_i-1]*100),
                xytext=(r_i + 0.15, max(12, cum_real[r_i-1]*100 - 14)),
                fontsize=8.5, fontweight="bold", color="#1565c0",
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=0.8),
            )
    ax.set_xlabel("Rank r (Latent Factors)")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("Fig 1. Low-Rank Structure of De-biased Model × (Task, Patch) Residual R")
    ax.set_xticks(ranks)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_low_rank_spectrum.png")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Residual Heatmap + Cross-Model Transfer & Non-Monotonic Stacking
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=160, gridspec_kw={"width_ratios": [1.45, 1.0]})
    vmax = max(0.15, float(np.abs(R.values).max()))
    sns.heatmap(
        R, ax=axes[0], cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
        annot=True, fmt="+.2f", annot_kws={"size": 7.5}, linewidths=0.4,
        cbar_kws={"label": "De-biased Residual R"}
    )
    axes[0].set_title(f"Fig 2a. De-biased Model × (Task, Patch) Residual R ({args.metric})")
    axes[0].tick_params(axis="x", rotation=40, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8.5)

    comp_rows = []
    for m in G.index:
        sub = df[df["model"] == m].groupby(["task", "harness"])[args.metric].mean().unstack("harness")
        comp_rows.append({
            "model": m,
            "H0 Base": sub["H0_base"].mean(),
            "C1 Verbose": sub["C1_verbose_transfer"].mean(),
            "H3 Skeleton": sub["H3_plan_skeleton"].mean(),
            "Best Atomic": sub[ATOMIC_PATCHES].max(axis=1).mean(),
            "C2 FullStack": sub["C2_full_stack"].mean(),
        })
    cdf = pd.DataFrame(comp_rows).set_index("model")
    cdf.plot(kind="barh", ax=axes[1], width=0.78)
    axes[1].set_xlabel(f"Mean {args.metric} across 3 CMU Tasks")
    axes[1].set_title("Fig 2b. Transfer, Negative Transfer & Non-Monotonic Stacking")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_gain_and_transfer.png")
    plt.close(fig)

    # =========================================================================
    # FIG 3: Profile Space Alignment (Static Micro-Probes vs H0 Behavioral Telemetry)
    # =========================================================================
    common = [m for m in G.index if m in pdf_static.index and m in pdf_telem.index]
    R_mat = R.loc[common].values
    dist_r = pdist(R_mat, metric="euclidean")

    def _safe_scale(df_x):
        vals = df_x.loc[common].fillna(0.0).values
        keep = vals.std(axis=0) > 1e-8
        return StandardScaler().fit_transform(vals[:, keep]) if np.any(keep) else vals

    dist_stat = pdist(_safe_scale(pdf_static), metric="euclidean")
    dist_tel = pdist(_safe_scale(pdf_telem), metric="euclidean")
    rho_stat, p_stat = spearmanr(dist_stat, dist_r) if len(dist_r) > 2 else (0.0, 1.0)
    rho_tel, p_tel = spearmanr(dist_tel, dist_r) if len(dist_r) > 2 else (0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
    for ax, d_x, rho, pv, color, title in [
        (axes[0], dist_stat, rho_stat, p_stat, "#d84315", f"Fig 3a. Static Micro-Probes vs Gain Space\n(Mantel Spearman ρ={rho_stat:.2f}, p={p_stat:.3f})"),
        (axes[1], dist_tel, rho_tel, p_tel, "#2e7d32", f"Fig 3b. H0 Behavioral Telemetry (3 eps) vs Gain Space\n(Mantel Spearman ρ={rho_tel:.2f}, p={p_tel:.3f})"),
    ]:
        ax.scatter(d_x, dist_r, alpha=0.8, s=50, color=color)
        if np.std(d_x) > 1e-8:
            z = np.polyfit(d_x, dist_r, 1)
            xs = np.linspace(d_x.min(), d_x.max(), 50)
            ax.plot(xs, z[0] * xs + z[1], "--", color=color, lw=1.8)
        ax.set_xlabel("Pairwise Model Distance in Profile Space")
        ax.set_ylabel("Pairwise Model Distance in Harness-Gain Residual R")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_probe_alignment.png")
    plt.close(fig)

    # =========================================================================
    # FIG 4: Cold-Start LOMO & LOFO Recommendation (Static Probes vs H0 Telemetry vs Global Popularity)
    # =========================================================================
    lomo_df = evaluate_cold_start(G, pdf_static, pdf_telem, base_scores, tasks, mode="LOMO")
    lofo_df = evaluate_cold_start(G, pdf_static, pdf_telem, base_scores, tasks, mode="LOFO")

    order = [
        "Random", "Base-Score (1D)", "Global Popularity",
        "Static Probes + MF", "H0 Telemetry + MF", "Cross-Task MF (r=2)", "Oracle"
    ]
    colors = ["#9e9e9e", "#fb8c00", "#e53935", "#8e24aa", "#1e88e5", "#00897b", "#43a047"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), dpi=160)
    for ax, sub_df, title in [
        (axes[0], lomo_df, "Fig 4a. Cold-Start LOMO (Leave-One-Model-Out)"),
        (axes[1], lofo_df, "Fig 4b. Cold-Start LOFO (Leave-One-Family-Out)"),
    ]:
        s = sub_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(order)
        bars = ax.bar(range(len(s)), s["top1_gain"], color=colors, width=0.64)
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels(s.index, rotation=24, ha="right", fontsize=8.2)
        ax.set_ylabel(f"Top-1 Recommended Patch Gain ({args.metric})")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for bar, (_, row) in zip(bars, s.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"{row['top1_gain']:+.3f}\n({row['ndcg2']:.2f})",
                ha="center", va="bottom", fontsize=7.2,
            )
    plt.tight_layout()
    fig.savefig(out_dir / "fig4_cold_start_lomo.png")
    plt.close(fig)

    # Cross-task consistency
    cross_task_corrs = {}
    for i, t1 in enumerate(tasks):
        for t2 in tasks[i + 1 :]:
            v1 = R[[f"{t1}:{p.split('_')[0]}" for p in ATOMIC_PATCHES]].values.flatten()
            v2 = R[[f"{t2}:{p.split('_')[0]}" for p in ATOMIC_PATCHES]].values.flatten()
            rho, pv = spearmanr(v1, v2) if np.std(v1) > 1e-8 and np.std(v2) > 1e-8 else (0.0, 1.0)
            cross_task_corrs[f"{t1}_vs_{t2}"] = {"spearman_rho": round(float(rho), 3), "p_value": round(float(pv), 4)}

    # Also compute per-task best-patch diversity (how many distinct patches are optimal across models?)
    per_task_best = {}
    for t in tasks:
        tcols = [f"{t}:{p.split('_')[0]}" for p in ATOMIC_PATCHES]
        best_map = {m: tcols[int(np.argmax(G.loc[m, tcols].values))].split(":")[1] for m in G.index}
        per_task_best[t] = best_map

    summary = {
        "metric": args.metric,
        "models": list(G.index),
        "n_models": len(G),
        "tasks": tasks,
        "n_aligned_episodes": int(len(df)),
        "svd_cum_var": [round(float(x), 4) for x in cum_real],
        "svd_null_mean": [round(float(x), 4) for x in null_mean],
        "svd_p_values": {k: round(v, 4) for k, v in p_vals.items()},
        "mantel_static_probes": {"spearman_rho": round(float(rho_stat), 4), "p_value": round(float(p_stat), 4)},
        "mantel_h0_telemetry": {"spearman_rho": round(float(rho_tel), 4), "p_value": round(float(p_tel), 4)},
        "cross_task_consistency": cross_task_corrs,
        "per_task_best_atomic_patch": per_task_best,
        "lomo_summary": lomo_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(order).round(4).to_dict(orient="index"),
        "lofo_summary": lofo_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(order).round(4).to_dict(orient="index"),
        "mean_by_model_harness_progress": df.groupby(["model", "harness"])["progress_score"].mean().unstack("harness").round(4).to_dict(orient="index"),
        "mean_by_model_harness_cmu": df.groupby(["model", "harness"])["cmu_score"].mean().unstack("harness").round(4).to_dict(orient="index"),
        "mean_by_model_task_harness_progress": {
            f"{m}|{t}": row.round(4).to_dict()
            for (m, t), row in df.groupby(["model", "task", "harness"])["progress_score"].mean().unstack("harness").iterrows()
        },
        "static_probes_table": pdf_static.loc[common].round(3).to_dict(orient="index"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY SAVED ===")
    print("SVD Cum Var (R):", summary["svd_cum_var"][:4], "vs Null:", summary["svd_null_mean"][:4], "p:", summary["svd_p_values"])
    print("Mantel Static Probes:", summary["mantel_static_probes"], "| H0 Telemetry:", summary["mantel_h0_telemetry"])
    print("Per-task best atomic patch:", json.dumps(per_task_best, indent=2))
    print("\nLOMO:\n", lomo_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(order).round(4))
    print("\nLOFO:\n", lofo_df.groupby("method")[["top1_gain", "regret", "ndcg2"]].mean().reindex(order).round(4))


if __name__ == "__main__":
    main()
