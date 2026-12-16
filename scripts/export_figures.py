"""Generate the 3 headline Path 1 figures from data/extracted/top1.parquet.

Usage:
    uv run python scripts/export_figures.py

Outputs:
    figures/fig1_same_score_different_meaning.png  (blog Figure 1)
    figures/fig2_boltz_illusion.png                (blog Figure 2)
    figures/fig_iptm_boxplots.png                  (blog Figure 3)
    figures/fig3_risk_coverage.png                 (blog Figure 4; filename kept for stable links)
    figures/fig1_calibration_collapse.png          (bootstrap bar chart, not used in the blog)
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
TOP1_PATH = ROOT / "data" / "extracted" / "top1.parquet"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

HEADLINE_MODELS = ["af3", "boltz", "chai", "protenix"]
LABELS = {"af3": "AF3", "boltz": "Boltz-1", "chai": "Chai-1", "protenix": "Protenix"}
COLORS = {"af3": "#1f77b4", "boltz": "#2ca02c", "chai": "#ff7f0e", "protenix": "#d62728"}
PL_COL = "prot_lig_chain_iptm_average_lddt_pli"


def compute_ece(conf, success, n_bins=10):
    c = np.asarray(conf, dtype=float)
    y = np.asarray(success, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins [0, 0.1], (0.1, 0.2], ..., (0.9, 1.0] — identical to pd.cut(..., include_lowest=True)
    bin_idx = np.clip(np.searchsorted(edges[1:], c, side="left"), 0, n_bins - 1)
    ece = 0.0
    n = len(c)
    for b in range(n_bins):
        m = bin_idx == b
        if m.any():
            ece += (m.sum() / n) * abs(c[m].mean() - y[m].mean())
    return float(ece)


def ece_bins_table(conf, success, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = pd.cut(conf, bins=edges, include_lowest=True)
    tbl = (
        pd.DataFrame({"bin": bins, "c": conf, "y": success})
        .groupby("bin", observed=True)
        .agg(count=("y", "size"), mean_conf=("c", "mean"), actual_acc=("y", "mean"))
        .reset_index()
    )
    return tbl


def rc_curve(conf, success):
    """Tie-safe Risk-Coverage curve evaluated only at unique confidence thresholds."""
    c = np.asarray(conf, dtype=float)
    wrong = 1 - np.asarray(success, dtype=int)
    _, inv = np.unique(c, return_inverse=True)
    counts = np.bincount(inv)[::-1]
    wrongs = np.bincount(inv, weights=wrong)[::-1]
    k = np.cumsum(counts)
    coverage = 100.0 * k / len(c)
    risk = 100.0 * np.cumsum(wrongs) / k
    return coverage, risk, k


def cluster_bootstrap(sub, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    conf = sub[PL_COL].to_numpy()
    y = sub["success"].astype(int).to_numpy()
    clusters = sub["cluster"].to_numpy()
    uniq_c = np.unique(clusters)
    c_idx = [np.flatnonzero(clusters == c) for c in uniq_c]
    n_c = len(uniq_c)

    pt = {
        "overconf": float(conf.mean() - y.mean()),
        "ece": compute_ece(conf, y),
    }
    oc_b, ece_b = np.empty(B), np.empty(B)
    for i in range(B):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[j] for j in draw])
        cb, yb = conf[idx], y[idx]
        oc_b[i] = cb.mean() - yb.mean()
        ece_b[i] = compute_ece(cb, yb)

    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return pt, {"overconf": ci(oc_b), "ece": ci(ece_b)}


def main():
    np.random.seed(0)  # Seaborn stripplot jitter uses numpy's global RNG; keep images repeatable
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    top1 = pd.read_parquet(TOP1_PATH)
    top1["train_sim_sucos"] = top1["sucos_shape_pocket_qcov"]
    top1.loc[top1["train_sim_sucos"].isna() & top1["target_system"].isna(), "train_sim_sucos"] = 0.0
    df = top1[top1["model"].isin(HEADLINE_MODELS) & top1["train_sim_sucos"].notna()].copy()

    slices = [
        ("Novel (0–40)", df["train_sim_sucos"] <= 40),
        ("Familiar (80–100)", df["train_sim_sucos"] >= 80),
    ]

    # --- Figure 1: Calibration Collapse (95% Protein-Cluster Bootstrap CIs) ---
    boot_raw = []
    for slice_name, mask in slices:
        for m in HEADLINE_MODELS:
            sub = df[mask & (df["model"] == m)]
            pt, ci = cluster_bootstrap(sub, B=1000, seed=42)
            boot_raw.append({"slice": slice_name, "model": m, "pt": pt, "ci": ci})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(HEADLINE_MODELS))
    w = 0.34
    for ax, metric, title, ylabel in [
        (axes[0], "overconf", "Signed Overconfidence (95% Cluster Bootstrap CI)", "mean(prot_lig ipTM) − actual accuracy"),
        (axes[1], "ece", "10-bin Calibration Error (95% Cluster Bootstrap CI)", "ECE (0 = perfectly honest)"),
    ]:
        for offset, slice_name, color in [(-w / 2, "Novel (0–40)", "#d62728"), (w / 2, "Familiar (80–100)", "#2ca02c")]:
            pts = [r["pt"][metric] for r in boot_raw if r["slice"] == slice_name]
            los = [r["pt"][metric] - r["ci"][metric][0] for r in boot_raw if r["slice"] == slice_name]
            his = [r["ci"][metric][1] - r["pt"][metric] for r in boot_raw if r["slice"] == slice_name]
            ax.bar(x + offset, pts, width=w, yerr=[los, his], capsize=4, color=color, alpha=0.88, label=slice_name)
        if metric == "overconf":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in HEADLINE_MODELS])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)

    fig.suptitle("Every Co-Folding Model Becomes Heavily Overconfident on Novel Ligands", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_calibration_collapse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Boltz-1 Reliability Diagram (Simpson's Paradox Illusion) ---
    b = df[df["model"] == "boltz"]
    groups = [
        ("All combined", b, "#333333", "--"),
        ("Familiar (80–100)", b[b["train_sim_sucos"] >= 80], "#2ca02c", "-"),
        ("Novel (0–40)", b[b["train_sim_sucos"] <= 40], "#d62728", "-"),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.6, label="Perfect calibration (y = x)")
    for label, sub, color, ls in groups:
        ece = compute_ece(sub[PL_COL], sub["success"].astype(int))
        tbl = ece_bins_table(sub[PL_COL], sub["success"].astype(int))
        tbl = tbl[tbl["count"] >= 10]
        ax.plot(
            tbl["mean_conf"], tbl["actual_acc"],
            marker="o", linewidth=2.4, linestyle=ls, color=color,
            label=f"{label} (n={len(sub)}, ECE={ece:.3f})",
        )
    ax.set_title("Boltz-1 Reliability Diagram: Overall Honesty Is an Illusion", fontweight="bold")
    ax.set_xlabel("Mean claimed confidence (prot_lig ipTM)")
    ax.set_ylabel("Actual top-1 success rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_boltz_illusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Tie-Safe Risk-Coverage Curves (Novel vs Familiar) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (slice_name, mask) in zip(axes, slices):
        ax.axhline(20.0, color="gray", linestyle="--", linewidth=1.3, label="20% error ceiling")
        for m in HEADLINE_MODELS:
            sub = df[mask & (df["model"] == m)]
            cov, risk, k = rc_curve(sub[PL_COL], sub["success"])
            keep = k >= 10
            ax.plot(cov[keep], risk[keep], linewidth=2.3, label=LABELS[m], color=COLORS[m])
        ax.set_title(f"{slice_name}: Risk vs. Coverage", fontweight="bold")
        ax.set_xlabel("Coverage (% of ligands kept)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right" if "Familiar" in slice_name else "lower right", frameon=False)
    axes[0].set_ylabel("Risk = Error rate among kept poses (%)")
    fig.suptitle("On Novel Ligands, Starting Error Is Too High for ipTM Alone to Reach 20% Error", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_risk_coverage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 0 / Lead Figure: Same Score, Different Meaning (4-model reliability bands) ---
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), sharey=True)
    for ax, m in zip(axes, HEADLINE_MODELS):
        sub = df[df["model"] == m]
        ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.3, label="y = x")
        for label, s, color in [
            ("Familiar (80–100)", sub[sub["train_sim_sucos"] >= 80], "#2ca02c"),
            ("Novel (0–40)", sub[sub["train_sim_sucos"] <= 40], "#d62728"),
        ]:
            tbl = ece_bins_table(s[PL_COL], s["success"].astype(int), n_bins=5)
            tbl = tbl[tbl["count"] >= 8]
            ax.plot(tbl["mean_conf"], tbl["actual_acc"], marker="o", linewidth=2.3, color=color, label=label)
        ax.axvline(0.80, color="#555555", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.set_title(LABELS[m], fontweight="bold")
        ax.set_xlabel("Claimed ipTM (prot_lig)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Actual top-1 win rate")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.suptitle("Same ipTM, Different Meaning: Win Rate by Confidence Band (Familiar vs. Novel)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_same_score_different_meaning.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Figure: 2-Panel Familiar vs Novel ipTM Box + Dot Distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
    order = [LABELS[m] for m in HEADLINE_MODELS]
    hue_order = ["Failed pose (0)", "Correct pose (1)"]
    palette = {"Failed pose (0)": "#d62728", "Correct pose (1)": "#2ca02c"}
    panel_specs = [
        ("Familiar (80–100): Winners Outnumber Losers 4–7×", df["train_sim_sucos"] >= 80),
        ("Novel (0–40): Losers Outnumber Winners 3–6×", df["train_sim_sucos"] <= 40),
    ]
    for idx, (ax, (title, mask)) in enumerate(zip(axes, panel_specs)):
        sub = df[mask].copy()
        sub["Model"] = sub["model"].map(LABELS)
        sub["Outcome"] = np.where(sub["success"], "Correct pose (1)", "Failed pose (0)")
        sns.boxplot(
            data=sub, x="Model", y=PL_COL, hue="Outcome",
            order=order, hue_order=hue_order, palette=palette,
            width=0.62, fliersize=0, boxprops={"alpha": 0.35},
            legend=(idx == 0), ax=ax,
        )
        sns.stripplot(
            data=sub, x="Model", y=PL_COL, hue="Outcome",
            order=order, hue_order=hue_order, palette=palette,
            dodge=True, jitter=0.18, size=3.0, alpha=0.42, legend=False, ax=ax,
        )
        ax.axhline(0.80, color="#222222", linestyle="--", linewidth=1.3, label="0.80 cutoff" if idx == 0 else None)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Claimed confidence (prot_lig ipTM)")
    axes[0].legend(loc="lower left", frameon=True, fontsize=9.5)
    fig.suptitle("Score Ranges Barely Shift Across Novelty: Outcome Ratios Flip Upside Down", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_iptm_boxplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Exported figures:")
    for p in sorted(FIG_DIR.glob("fig*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
