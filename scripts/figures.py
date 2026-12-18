"""Redraw charts from the recomputed score tables."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

root = Path(__file__).resolve().parents[1] / "build"
m = json.loads((root / "metrics.json").read_text())
ink, teal, rust, blue = "#163248", "#00786c", "#b94d32", "#416baf"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbced5",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titlepad": 14,
        "font.size": 10,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(root / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def bars(ax, labels, values, title, suffix="%", colors=None):
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors or teal, height=0.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(min(0, min(values) * 1.48), max(values) * 1.28)
    for i, v in enumerate(values):
        ax.annotate(
            f"{v:.2f}{suffix}",
            (v, i),
            xytext=(5 if v >= 0 else -5, 0),
            textcoords="offset points",
            va="center",
            ha="left" if v < 0 else "right",
            weight="bold",
        )
    ax.set_title(title, loc="left")
    ax.axvline(0, color="#abc2cb", lw=1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)


fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), layout="constrained")
q = pd.read_csv(root / "paired_by_type.csv", index_col=0)["all"].iloc[:6]
bars(
    axes[0, 0],
    q.index,
    q,
    "SQL   /   Per-model vs shared policy (pp)",
    "",
    [teal if v > 0 else rust for v in q],
)
bars(
    axes[0, 1],
    ["History", "Profile", "Trial on six items"],
    [m[k] for k in ("global_pct", "profile_pct", "screen_pct")],
    "SQL   /   Test accuracy after selection",
    colors=["#87a1b3", blue, teal],
)
w = pd.read_csv(root / "warm.csv", index_col=0)
ax = axes[1, 0]
for key, name, color in [
    ("scratch", "Empty", blue),
    ("pop", "History", rust),
    ("cap", "CAP", teal),
]:
    ax.step(w.index, w[key], where="post", lw=2, color=color, label=name)
ax.set_title("ALFWorld   /   Held-out success (%)", loc="left")
ax.set_xlabel("Episode budget (including probes)")
ax.set_ylim(0, 90)
ax.set_xticks([7, 15, 22, 28, 36])
ax.grid(axis="y", color="#d6e1e5")
ax.legend(frameon=False, loc="lower right")
a = pd.read_csv(root / "a1_summary.csv").query("scope=='all'").set_index("method")
bars(
    axes[1, 1],
    ["History only", "Random items", "Transferred items"],
    a.loc[["history", "random", "transfer"], "acc"].to_numpy(),
    "SQL   /   Pairwise choice, test accuracy",
    colors=["#87a1b3", blue, teal],
)
save(fig, "overview.png")
fig, axes = plt.subplots(2, 1, figsize=(13, 10), layout="constrained")
for ax, key, title in zip(
    axes,
    ["cmu", "dbbench"],
    ["CMU   /   Gain over H0 (progress points)", "DBBench   /   Accuracy (%)"],
):
    df = pd.read_csv(root / (key + ".csv"), index_col=0)
    is_cmu = key == "cmu"
    params = dict(vmin=-30 if is_cmu else 0, vmax=30 if is_cmu else 70)
    cmap = LinearSegmentedColormap.from_list(
        "score", [rust, "#edf2f3", teal] if is_cmu else ["#edf2f3", teal]
    )
    im = ax.imshow(df, aspect="auto", cmap=cmap, **params)
    fig.colorbar(im, ax=ax, shrink=0.75, extend="both" if is_cmu else "neither")
    ax.set_yticks(range(len(df)), df.index, fontsize=9)
    ax.set_title(title, loc="left")
    if is_cmu:
        ax.set_xticks(range(2, 30, 5), [k.split("/")[0] for k in df.columns[::5]])
        ax.set_xlabel("H1 to H5 within each task, left to right")
        ax.vlines(np.arange(4.5, 29, 5), -0.5, 13.5, color="white", lw=3)
    else:
        ax.set_xticks(range(16), [k[2:] for k in df.columns])
        for (i, j), value in np.ndenumerate(df.values):
            ax.text(
                j,
                i,
                f"{value:g}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 37 else ink,
                weight="bold" if value == df.iloc[i].max() else "normal",
            )
save(fig, "panels.png")
