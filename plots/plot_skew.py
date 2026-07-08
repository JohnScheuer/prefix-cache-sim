#!/usr/bin/env python3
"""
Plots do sweep de skew.

Figuras:
1. partial_hit_rate vs skew (LRU vs LFU, ambos os modos)
2. gap LFU-LRU vs skew (com correlação anotada)
3. Distribuição Zipf visual (barras dos top-k grupos)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICY_STYLE = {
    "LRU": {"color": "#1f77b4", "marker": "o", "ls": "-"},
    "LFU": {"color": "#ff7f0e", "marker": "^", "ls": "--"},
}
MODE_MARKER = {"single": "o", "multi": "s"}


def load_df(path):
    df = pd.read_csv(path)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "evictions", "skew", "cache_max_pages", "n_groups"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_phr_vs_skew(df, out):
    modes = sorted(df["mode"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 5),
                             sharey=True)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        sub = df[df["mode"] == mode]
        for policy in sorted(sub["policy"].unique()):
            grp = sub[sub["policy"] == policy].sort_values("skew")
            s = POLICY_STYLE.get(policy, {"color": "gray", "marker": "o", "ls": "-"})
            ax.plot(grp["skew"], grp["partial_hit_rate"] * 100,
                    color=s["color"], marker=s["marker"], ls=s["ls"],
                    lw=2.2, ms=8, label=policy)

        ax.set_xlabel("Skew (Zipf exponent)", fontsize=12)
        ax.set_ylabel("Partial Hit Rate (%)", fontsize=12)
        ax.set_title(f"{mode.upper()}-TURN", fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        ax.set_ylim(0, 105)

        # Mark skew=0 (uniform) as special
        ax.axvline(0, color="gray", ls=":", lw=1, alpha=0.5)
        ax.text(0.02, 5, "uniform", fontsize=8, color="gray", alpha=0.7)

    fig.suptitle("Partial Hit Rate vs Zipf Skew\n"
                 "(n_groups=20, cache=256, oversubscription≈1.25×)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "phr_vs_skew.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → phr_vs_skew.png")


def plot_gap_vs_skew(df, out):
    modes = sorted(df["mode"].unique())
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"single": "#d62728", "multi": "#2ca02c"}
    for mode in modes:
        sub = df[df["mode"] == mode]
        skews = sorted(sub["skew"].unique())
        gaps = []
        for skew in skews:
            lru = sub[(sub["policy"] == "LRU") & (sub["skew"] == skew)]
            lfu = sub[(sub["policy"] == "LFU") & (sub["skew"] == skew)]
            if lru.empty or lfu.empty:
                gaps.append(np.nan)
                continue
            gap = (float(lfu.iloc[0]["partial_hit_rate"]) -
                   float(lru.iloc[0]["partial_hit_rate"])) * 100
            gaps.append(gap)

        # Compute correlation
        valid = [(s, g) for s, g in zip(skews, gaps) if not np.isnan(g)]
        if len(valid) > 1:
            s_arr, g_arr = zip(*valid)
            corr = np.corrcoef(s_arr, g_arr)[0, 1]
            label = f"{mode} (corr={corr:+.2f})"
        else:
            label = mode

        ax.plot(skews, gaps, color=colors.get(mode, "gray"),
                marker=MODE_MARKER.get(mode, "o"),
                lw=2.2, ms=8, label=label)

    ax.axhline(0, color="black", ls="-", lw=0.8, alpha=0.5)
    ax.set_xlabel("Skew (Zipf exponent)", fontsize=12)
    ax.set_ylabel("Gap: LFU − LRU (pp)", fontsize=12)
    ax.set_title("LFU Advantage vs Skew\n"
                 "(hipótese: gap cresce com skew)",
                 fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    fig.tight_layout()
    fig.savefig(out / "gap_vs_skew.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → gap_vs_skew.png")


def plot_zipf_distributions(df, out, n_groups=20):
    """Mostra visualmente como skew afeta a distribuição."""
    skews_to_show = sorted(df["skew"].unique())
    n_show = min(len(skews_to_show), 6)
    skews_to_show = skews_to_show[:n_show]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    axes = axes.flatten()

    for i, skew in enumerate(skews_to_show):
        if i >= len(axes):
            break
        ax = axes[i]
        if skew == 0:
            weights = np.ones(n_groups) / n_groups
        else:
            ranks = np.arange(1, n_groups + 1, dtype=float)
            weights = 1.0 / (ranks ** skew)
            weights /= weights.sum()

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_groups))
        ax.bar(range(n_groups), weights * 100, color=colors, edgecolor="white",
               linewidth=0.5)

        top1 = weights[0] * 100
        top5 = weights[:5].sum() * 100
        ax.set_title(f"skew={skew}  (top1={top1:.1f}%, top5={top5:.1f}%)",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Group rank")
        ax.set_ylabel("Traffic share (%)")
        ax.grid(True, alpha=0.3, axis="y")

    # Hide unused subplots
    for j in range(n_show, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Distribuição Zipf por skew (n_groups={n_groups})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "zipf_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → zipf_distributions.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_skew/sweep_skew_results.csv")
    parser.add_argument("--n-groups", type=int, default=20)
    parser.add_argument("--out-dir", default="plots/output")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_df(args.sweep_csv)
    print(f"Loaded {len(df)} rows")
    print("Generating plots...")

    plot_phr_vs_skew(df, out)
    plot_gap_vs_skew(df, out)
    plot_zipf_distributions(df, out, n_groups=args.n_groups)

    print(f"\nAll plots → {out}/")


if __name__ == "__main__":
    main()
