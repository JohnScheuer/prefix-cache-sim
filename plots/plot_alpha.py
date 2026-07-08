#!/usr/bin/env python3
"""
Plots do sweep de alpha do SizeLRU.

Figura 1: partial_hit_rate vs alpha — uma linha por (mode, cache_size)
          com LRU e LFU como linhas horizontais de referência
Figura 2: heatmap alpha × cache_size — ganho vs LRU (pp)
Figura 3: resumo — melhor SizeLRU vs LRU/LFU por cache_size
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

CACHE_COLOR = {64: "#e74c3c", 256: "#2ecc71", 2000: "#3498db"}
MODE_LS     = {"multi": "-", "single": "--"}


def load(path):
    df = pd.read_csv(path)
    # baselines têm alpha="baseline"; converte separado
    baseline = df[df["alpha"] == "baseline"].copy()
    sweep    = df[df["alpha"] != "baseline"].copy()
    sweep["alpha"] = pd.to_numeric(sweep["alpha"])
    for col in ["partial_hit_rate", "hit_rate", "prefill_saved_s",
                "cache_max_pages", "evictions"]:
        if col in sweep.columns:
            sweep[col] = pd.to_numeric(sweep[col], errors="coerce")
        if col in baseline.columns:
            baseline[col] = pd.to_numeric(baseline[col], errors="coerce")
    return sweep, baseline


def fig_phr_vs_alpha(sweep, baseline, out):
    """partial_hit_rate vs alpha com baselines LRU/LFU."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

    for ax, mode in zip(axes, ["multi", "single"]):
        cache_sizes = sorted(sweep["cache_max_pages"].unique())

        for cs in cache_sizes:
            color = CACHE_COLOR.get(int(cs), "gray")
            sub = sweep[(sweep["mode"] == mode) &
                        (sweep["cache_max_pages"] == cs)].sort_values("alpha")
            ax.plot(sub["alpha"], sub["partial_hit_rate"] * 100,
                    color=color, lw=2, marker="o", ms=5,
                    label=f"SizeLRU c={int(cs)}")

            # Baselines
            for pol, ls, lw in [("LRU", "--", 1.5), ("LFU", ":", 1.5)]:
                b = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == pol) &
                             (baseline["cache_max_pages"] == cs)]
                if not b.empty:
                    val = float(b["partial_hit_rate"].iloc[0]) * 100
                    ax.axhline(val, color=color, ls=ls, lw=lw, alpha=0.6)

        ax.set_xscale("log")
        ax.set_xlabel("alpha (log scale)", fontsize=12)
        ax.set_ylabel("Partial Hit Rate (%)", fontsize=12)
        ax.set_title(f"{mode.upper()}-TURN", fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(30, 102)

        # Legenda custom
        from matplotlib.lines import Line2D
        handles = []
        for cs in cache_sizes:
            c = CACHE_COLOR.get(int(cs), "gray")
            handles.append(Line2D([0],[0], color=c, lw=2,
                                  label=f"SizeLRU c={int(cs)}"))
        handles.append(Line2D([0],[0], color="gray", lw=1.5,
                               ls="--", label="LRU baseline"))
        handles.append(Line2D([0],[0], color="gray", lw=1.5,
                               ls=":", label="LFU baseline"))
        ax.legend(handles=handles, fontsize=9, loc="lower right")

    # Marca alpha=5 e alpha=200
    for ax in axes:
        for a, label in [(5, "α=5\n(global best)"), (200, "α=200\n(multi best)")]:
            ax.axvline(a, color="purple", ls=":", lw=1.2, alpha=0.7)
            ax.text(a * 1.1, ax.get_ylim()[0] + 2, label,
                    fontsize=7, color="purple", alpha=0.8)

    fig.suptitle("SizeLRU: Partial Hit Rate vs Alpha\n"
                 "(linhas tracejadas = LRU; pontilhadas = LFU)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out / "phr_vs_alpha.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → phr_vs_alpha.png")


def fig_gain_heatmap(sweep, baseline, out):
    """Heatmap: ganho de SizeLRU vs LRU (pp) para alpha × cache_size."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    alphas      = sorted(sweep["alpha"].unique())
    cache_sizes = sorted(sweep["cache_max_pages"].unique())

    for ax, mode in zip(axes, ["multi", "single"]):
        matrix = np.zeros((len(alphas), len(cache_sizes)))

        for i, alpha in enumerate(alphas):
            for j, cs in enumerate(cache_sizes):
                sz = sweep[(sweep["mode"] == mode) &
                           (sweep["alpha"] == alpha) &
                           (sweep["cache_max_pages"] == cs)]
                bl = baseline[(baseline["mode"] == mode) &
                              (baseline["policy"] == "LRU") &
                              (baseline["cache_max_pages"] == cs)]
                if not sz.empty and not bl.empty:
                    phr_sz = float(sz["partial_hit_rate"].iloc[0])
                    phr_lru = float(bl["partial_hit_rate"].iloc[0])
                    matrix[i, j] = (phr_sz - phr_lru) * 100

        vmax = max(abs(matrix).max(), 1.0)
        im = ax.imshow(matrix, aspect="auto",
                       cmap="RdYlGn", vmin=-vmax, vmax=vmax,
                       origin="lower")

        ax.set_xticks(range(len(cache_sizes)))
        ax.set_xticklabels([str(int(cs)) for cs in cache_sizes])
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([str(a) for a in alphas])
        ax.set_xlabel("Cache Max Pages", fontsize=11)
        ax.set_ylabel("Alpha", fontsize=11)
        ax.set_title(f"{mode.upper()}-TURN\nSizeLRU − LRU (pp)",
                     fontsize=12, fontweight="bold")

        # Anota valores
        for i in range(len(alphas)):
            for j in range(len(cache_sizes)):
                val = matrix[i, j]
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:+.1f}",
                        ha="center", va="center",
                        fontsize=8, color=color)

        plt.colorbar(im, ax=ax, label="Δ partial_hit_rate (pp)")

    fig.suptitle("Heatmap: Ganho de SizeLRU vs LRU",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out / "gain_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → gain_heatmap.png")


def fig_best_sizelru_vs_baselines(sweep, baseline, out):
    """Para cada (mode, cache_size): best SizeLRU vs LRU vs LFU."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cache_sizes = sorted(sweep["cache_max_pages"].unique())
    x = np.arange(len(cache_sizes))
    width = 0.25

    for ax, mode in zip(axes, ["multi", "single"]):
        # Best SizeLRU
        best_sz = []
        lru_vals = []
        lfu_vals = []

        for cs in cache_sizes:
            sub = sweep[(sweep["mode"] == mode) &
                        (sweep["cache_max_pages"] == cs)]
            best_sz.append(float(sub["partial_hit_rate"].max()) * 100
                           if not sub.empty else 0)

            b_lru = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == "LRU") &
                             (baseline["cache_max_pages"] == cs)]
            b_lfu = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == "LFU") &
                             (baseline["cache_max_pages"] == cs)]

            lru_vals.append(float(b_lru["partial_hit_rate"].iloc[0]) * 100
                            if not b_lru.empty else 0)
            lfu_vals.append(float(b_lfu["partial_hit_rate"].iloc[0]) * 100
                            if not b_lfu.empty else 0)

        bars1 = ax.bar(x - width, lru_vals,  width, label="LRU",
                       color="#1f77b4", alpha=0.85)
        bars2 = ax.bar(x,          lfu_vals,  width, label="LFU",
                       color="#ff7f0e", alpha=0.85)
        bars3 = ax.bar(x + width, best_sz,   width, label="SizeLRU (best α)",
                       color="#d62728", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels([str(int(cs)) for cs in cache_sizes])
        ax.set_xlabel("Cache Max Pages", fontsize=11)
        ax.set_ylabel("Partial Hit Rate (%)", fontsize=11)
        ax.set_title(f"{mode.upper()}-TURN", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_ylim(0, 105)

        # Valor no topo de cada barra
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("SizeLRU (melhor α) vs LRU vs LFU",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out / "best_sizelru_vs_baselines.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → best_sizelru_vs_baselines.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_alpha/sweep_alpha_results.csv")
    parser.add_argument("--out-dir", default="plots/output")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sweep, baseline = load(args.sweep_csv)
    print(f"Loaded: {len(sweep)} SizeLRU rows, {len(baseline)} baseline rows")
    print("Generating plots...")

    fig_phr_vs_alpha(sweep, baseline, out)
    fig_gain_heatmap(sweep, baseline, out)
    fig_best_sizelru_vs_baselines(sweep, baseline, out)
    print(f"\nAll plots → {out}/")


if __name__ == "__main__":
    main()
