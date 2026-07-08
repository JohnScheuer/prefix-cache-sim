#!/usr/bin/env python3
"""Correção final da F4 — anotação dentro do painel, layout compacto."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  → {name}.png + {name}.pdf")


def fig4_v3(sweep_alpha_csv, out_dir):
    df = pd.read_csv(sweep_alpha_csv)
    baseline = df[df["alpha"] == "baseline"].copy()
    sweep    = df[df["alpha"] != "baseline"].copy()
    sweep["alpha"] = pd.to_numeric(sweep["alpha"])
    for col in ["partial_hit_rate", "cache_max_pages"]:
        sweep[col]    = pd.to_numeric(sweep[col],    errors="coerce")
        baseline[col] = pd.to_numeric(baseline[col], errors="coerce")

    caches = sorted(sweep["cache_max_pages"].unique())
    modes  = ["single", "multi"]

    fig, axes = plt.subplots(len(modes), len(caches),
                             figsize=(12, 5.8))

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

            for pol, color, ls in [("LRU", COLOR_LRU, "--"),
                                    ("LFU", COLOR_LFU, ":")]:
                b = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == pol) &
                             (baseline["cache_max_pages"] == cache)]
                if not b.empty:
                    val = float(b["partial_hit_rate"].iloc[0]) * 100
                    ax.axhline(val, color=color, ls=ls, lw=1.5, alpha=0.9,
                               label=pol)

            ax.set_xscale("log")
            ax.grid(True, alpha=0.25)
            ax.axvline(5, color="purple", ls="-.", lw=1, alpha=0.5)

            if i == 0:
                ax.set_title(f"cache = {int(cache)}", fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{mode}-turn\npartial hit rate (%)")
            if i == len(modes) - 1:
                ax.set_xlabel(r"SizeLRU $\alpha$")

            if i == 0 and j == 0:
                ax.legend(loc="lower left", framealpha=0.9)

            # WINNER: single, c=256, alpha=5 — anotação DENTRO do painel
            if mode == "single" and int(cache) == 256:
                w = sub[sub["alpha"] == 5.0]
                if not w.empty:
                    y = float(w["partial_hit_rate"].iloc[0]) * 100
                    # Círculo verde no ponto
                    ax.scatter([5], [y], s=200, facecolors="none",
                               edgecolors="green", lw=2.5, zorder=10)
                    # Texto no canto superior direito do painel
                    ax.text(0.97, 0.05,
                            "α=5 wins\n(+3.7 pp vs LFU)",
                            transform=ax.transAxes,
                            fontsize=9, fontweight="bold", color="green",
                            ha="right", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.35",
                                      facecolor="#e8f5e9",
                                      edgecolor="green", alpha=0.95))

    fig.suptitle(r"SizeLRU $\alpha$ tuning: only useful in single-turn with medium cache",
                 fontsize=12.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    save(fig, out_dir, "f4_sizelru_alpha")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-alpha",
                        default="results/sweep_alpha/sweep_alpha_results.csv")
    parser.add_argument("--out-dir", default="plots/paper")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Regenerating F4 (v3)...")
    fig4_v3(args.sweep_alpha, out_dir)
    print(f"Done → {out_dir}/")


if __name__ == "__main__":
    main()
