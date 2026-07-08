#!/usr/bin/env python3
"""
Plots para o sweep de n_groups.

Figuras:
1. partial_hit_rate vs n_groups (2x3: mode x cache)
2. heatmap LFU-LRU gap
3. prefill_saved vs n_groups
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


def load_df(path):
    df = pd.read_csv(path)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "memory_utilization", "evictions", "cache_max_pages", "n_groups"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_phr_vs_groups(df, out, pages_per_group):
    modes = sorted(df["mode"].unique())
    caches = sorted(df["cache_max_pages"].unique())

    fig, axes = plt.subplots(len(modes), len(caches),
                             figsize=(4.7 * len(caches), 4.3 * len(modes)),
                             sharex=True, sharey=True)

    if len(modes) == 1 and len(caches) == 1:
        axes = np.array([[axes]])
    elif len(modes) == 1:
        axes = np.array([axes])
    elif len(caches) == 1:
        axes = np.array([[ax] for ax in axes])

    for i, mode in enumerate(modes):
        for j, cache in enumerate(caches):
            ax = axes[i, j]
            sub = df[(df["mode"] == mode) & (df["cache_max_pages"] == cache)]

            for policy, grp in sub.groupby("policy"):
                grp = grp.sort_values("n_groups")
                s = POLICY_STYLE.get(policy, {"color": "gray", "marker": "o", "ls": "-"})
                ax.plot(grp["n_groups"], grp["partial_hit_rate"] * 100,
                        color=s["color"], marker=s["marker"], ls=s["ls"],
                        lw=2, ms=6, label=policy)

            theory_groups = cache / pages_per_group
            ax.axvline(theory_groups, color="gray", ls=":", lw=1.5, alpha=0.8)
            ax.text(theory_groups * 1.02, 35,
                    f"theory={theory_groups:.0f}",
                    fontsize=8, color="gray", rotation=90, va="bottom")

            ax.set_xscale("log", base=2)
            ax.set_ylim(0, 102)
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{mode.upper()} · cache={int(cache)}", fontweight="bold")
            ax.set_xlabel("n_prefix_groups")
            ax.set_ylabel("Partial Hit Rate (%)")

            if i == 0 and j == 0:
                ax.legend()

    fig.suptitle("Partial Hit Rate vs Prefix Diversity\n"
                 "(linha pontilhada = capacidade teórica do cache para system prefixes)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "phr_vs_n_groups.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → phr_vs_n_groups.png")


def plot_gap_heatmap(df, out):
    modes = sorted(df["mode"].unique())
    caches = sorted(df["cache_max_pages"].unique())
    groups = sorted(df["n_groups"].unique())

    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4.8))
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        mat = np.zeros((len(caches), len(groups)))
        for i, cache in enumerate(caches):
            for j, g in enumerate(groups):
                lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                         (df["cache_max_pages"] == cache) & (df["n_groups"] == g)]
                lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                         (df["cache_max_pages"] == cache) & (df["n_groups"] == g)]
                if not lfu.empty and not lru.empty:
                    mat[i, j] = (float(lfu.iloc[0]["partial_hit_rate"]) -
                                 float(lru.iloc[0]["partial_hit_rate"])) * 100.0

        vmax = max(abs(mat).max(), 1.0)
        im = ax.imshow(mat, cmap="RdYlGn", aspect="auto",
                       vmin=-vmax, vmax=vmax)

        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([str(int(g)) for g in groups])
        ax.set_yticks(range(len(caches)))
        ax.set_yticklabels([str(int(c)) for c in caches])
        ax.set_xlabel("n_prefix_groups")
        ax.set_ylabel("cache_max_pages")
        ax.set_title(f"{mode.upper()} · LFU - LRU (pp)", fontweight="bold")

        for i in range(len(caches)):
            for j in range(len(groups)):
                val = mat[i, j]
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:+.1f}", ha="center", va="center",
                        fontsize=8, color=color)

        plt.colorbar(im, ax=ax, label="Δ partial_hit_rate (pp)")

    fig.suptitle("Where LFU Beats LRU", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "lfu_minus_lru_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → lfu_minus_lru_heatmap.png")


def plot_prefill_saved(df, out):
    modes = sorted(df["mode"].unique())
    caches = sorted(df["cache_max_pages"].unique())

    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4.8), sharey=True)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        sub = df[df["mode"] == mode]
        for cache in caches:
            for policy in sorted(sub["policy"].unique()):
                grp = sub[(sub["cache_max_pages"] == cache) &
                          (sub["policy"] == policy)].sort_values("n_groups")
                s = POLICY_STYLE.get(policy, {"color": "gray", "marker": "o", "ls": "-"})
                alpha = 0.35 if policy == "LRU" else 0.95
                label = f"{policy} c={int(cache)}"
                ax.plot(grp["n_groups"], grp["prefill_saved_s"] * 1000,
                        color=s["color"], marker=s["marker"], ls=s["ls"],
                        lw=2, ms=5, alpha=alpha, label=label)

        ax.set_xscale("log", base=2)
        ax.set_xlabel("n_prefix_groups")
        ax.set_ylabel("Prefill Saved (ms)")
        ax.set_title(f"{mode.upper()}", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Prefill Savings vs Prefix Diversity", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "prefill_saved_vs_n_groups.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → prefill_saved_vs_n_groups.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_groups/sweep_groups_results.csv")
    parser.add_argument("--prefix-length", type=int, default=128)
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--out-dir", default="plots/output")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_df(args.sweep_csv)
    pages_per_group = args.prefix_length / args.tokens_per_page

    print(f"Loaded {len(df)} rows")
    print("Generating plots...")

    plot_phr_vs_groups(df, out, pages_per_group)
    plot_gap_heatmap(df, out)
    plot_prefill_saved(df, out)

    print(f"\nAll plots → {out}/")


if __name__ == "__main__":
    main()
