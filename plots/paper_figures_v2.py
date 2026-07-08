#!/usr/bin/env python3
"""
Correções em F2 (colapso) e F4 (SizeLRU alpha).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
})


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  → {name}.png + {name}.pdf")


def load(path):
    df = pd.read_csv(path)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "cache_max_pages", "n_groups", "skew"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ─────────────────────────────────────────────────────────
# F2 v2 — Colapso: cores distintas por cache, marker por política
# ─────────────────────────────────────────────────────────
def fig2_collapse_v2(sweep_groups_csv, out_dir,
                     prefix_length=128, tokens_per_page=16):
    df = load(sweep_groups_csv)
    pages_per_group = prefix_length / tokens_per_page

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)

    # Cores distintas por cache size (não alpha)
    CACHE_COLORS = {128: "#3498db", 256: "#e67e22", 512: "#27ae60"}

    for ax, mode in zip(axes, ["single", "multi"]):
        caches = sorted(df[df["mode"] == mode]["cache_max_pages"].unique())

        for cache in caches:
            color = CACHE_COLORS.get(int(cache), "gray")
            # LRU: sólida, círculo
            sub = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                     (df["cache_max_pages"] == cache)].sort_values("n_groups")
            ax.plot(sub["n_groups"], sub["partial_hit_rate"] * 100,
                    color=color, ls="-", marker="o", lw=1.8,
                    label=f"LRU  c={int(cache)}")
            # LFU: tracejada, triângulo
            sub = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                     (df["cache_max_pages"] == cache)].sort_values("n_groups")
            ax.plot(sub["n_groups"], sub["partial_hit_rate"] * 100,
                    color=color, ls="--", marker="^", lw=1.8,
                    label=f"LFU  c={int(cache)}")

            # Linha vertical de capacidade teórica (sem label)
            theory = cache / pages_per_group
            ax.axvline(theory, color=color, ls=":", lw=0.8, alpha=0.5)

        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of distinct prefix groups")
        if mode == "single":
            ax.set_ylabel("Partial hit rate (%)")
        ax.set_title(f"({'a' if mode == 'single' else 'b'}) {mode}-turn")
        ax.set_ylim(0, 105)
        # Legenda fora do plot no canto direito
        ax.legend(loc="lower left", fontsize=8, ncol=3,
                  columnspacing=0.7, handlelength=1.5,
                  frameon=True, framealpha=0.9)

    # Anotação de dica (só no single-turn, canto superior direito)
    ax_single = axes[0]
    ax_single.text(0.97, 0.97,
                   "Dotted verticals:\ntheoretical cache capacity",
                   transform=ax_single.transAxes,
                   fontsize=8.5, style="italic",
                   verticalalignment="top", horizontalalignment="right",
                   bbox=dict(boxstyle="round,pad=0.3",
                             facecolor="white",
                             edgecolor="gray", alpha=0.85))

    fig.suptitle("LFU sustains 2× more prefixes than LRU before hit-rate collapse",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "f2_collapse")


# ─────────────────────────────────────────────────────────
# F4 v2 — SizeLRU: painéis separados por cache size
# ─────────────────────────────────────────────────────────
def fig4_sizelru_alpha_v2(sweep_alpha_csv, out_dir):
    df = pd.read_csv(sweep_alpha_csv)
    baseline = df[df["alpha"] == "baseline"].copy()
    sweep    = df[df["alpha"] != "baseline"].copy()
    sweep["alpha"] = pd.to_numeric(sweep["alpha"])
    for col in ["partial_hit_rate", "cache_max_pages"]:
        sweep[col] = pd.to_numeric(sweep[col], errors="coerce")
        baseline[col] = pd.to_numeric(baseline[col], errors="coerce")

    # Layout: 2 modos × 3 caches = 6 painéis
    # Melhor: 2 rows (modo) × 3 cols (cache)
    caches = sorted(sweep["cache_max_pages"].unique())
    modes  = ["single", "multi"]

    fig, axes = plt.subplots(len(modes), len(caches),
                             figsize=(12, 6.5), sharex=True)

    COLOR_SIZELRU = "#d62728"
    COLOR_LRU     = "#1f77b4"
    COLOR_LFU     = "#ff7f0e"

    for i, mode in enumerate(modes):
        for j, cache in enumerate(caches):
            ax = axes[i, j]
            sub = sweep[(sweep["mode"] == mode) &
                        (sweep["cache_max_pages"] == cache)].sort_values("alpha")
            ax.plot(sub["alpha"], sub["partial_hit_rate"] * 100,
                    color=COLOR_SIZELRU, marker="D", lw=2,
                    label="SizeLRU")

            # Baselines
            for pol, color, ls in [("LRU", COLOR_LRU, "--"),
                                    ("LFU", COLOR_LFU, ":")]:
                b = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == pol) &
                             (baseline["cache_max_pages"] == cache)]
                if not b.empty:
                    val = float(b["partial_hit_rate"].iloc[0]) * 100
                    ax.axhline(val, color=color, ls=ls, lw=1.5, alpha=0.85,
                               label=f"{pol}")

            ax.set_xscale("log")
            ax.grid(True, alpha=0.25)

            # Marca alpha=5
            ax.axvline(5, color="purple", ls="-.", lw=1, alpha=0.5)

            # Título só na primeira linha, ylabel só na primeira coluna
            if i == 0:
                ax.set_title(f"cache = {int(cache)}", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{mode}-turn\npartial hit rate (%)",
                              fontsize=10)
            if i == len(modes) - 1:
                ax.set_xlabel(r"SizeLRU $\alpha$")

            # Legenda só no primeiro painel
            if i == 0 and j == 0:
                ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

            # Destaca o winner: single, c=256, alpha=5
            if mode == "single" and int(cache) == 256:
                # Encontra o ponto alpha=5
                w = sub[sub["alpha"] == 5.0]
                if not w.empty:
                    y = float(w["partial_hit_rate"].iloc[0]) * 100
                    ax.scatter([5], [y], s=250, facecolors="none",
                               edgecolors="green", lw=2.5, zorder=10)
                    ax.annotate(f"α=5 wins\n(+3.7 pp vs LFU)",
                                xy=(5, y), xytext=(50, y - 15),
                                fontsize=8.5, fontweight="bold",
                                color="green",
                                arrowprops=dict(arrowstyle="->",
                                                color="green", lw=1.2))

    fig.suptitle(r"SizeLRU $\alpha$ tuning: only useful in single-turn with medium cache",
                 fontsize=12.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    save(fig, out_dir, "f4_sizelru_alpha")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-groups",
                        default="results/sweep_groups/sweep_groups_results.csv")
    parser.add_argument("--sweep-alpha",
                        default="results/sweep_alpha/sweep_alpha_results.csv")
    parser.add_argument("--out-dir", default="plots/paper")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Regenerating F2 and F4...\n")

    print("F2: Collapse threshold (v2)")
    fig2_collapse_v2(args.sweep_groups, out_dir)

    print("\nF4: SizeLRU alpha (v2)")
    fig4_sizelru_alpha_v2(args.sweep_alpha, out_dir)

    print(f"\nDone → {out_dir}/")


if __name__ == "__main__":
    main()
