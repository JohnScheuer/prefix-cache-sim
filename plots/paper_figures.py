#!/usr/bin/env python3
"""
Paper figures — quatro figuras finais para o paper.

F1: Multi-turn vs Single-turn (motivation)
F2: Collapse threshold LFU vs LRU (main result)
F3: Skew paradox — inverse correlation (analysis)
F4: SizeLRU alpha tuning (ablation)

Saídas em plots/paper/{f1..f4}.{png,pdf}
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────
# Paper style
# ─────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
})

COLOR_LRU = "#1f77b4"
COLOR_LFU = "#ff7f0e"
COLOR_FIFO = "#2ca02c"
COLOR_SIZELRU = "#d62728"
COLOR_MULTI = "#8e44ad"
COLOR_SINGLE = "#16a085"


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  → {name}.png + {name}.pdf")


def load(path, cols=None):
    df = pd.read_csv(path)
    if cols is None:
        cols = ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "memory_utilization", "evictions", "cache_max_pages",
                "n_groups", "skew"]
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ─────────────────────────────────────────────────────────
# F1 — Multi-turn vs Single-turn
# ─────────────────────────────────────────────────────────
def fig1_multi_vs_single(sweep_multi_csv, out_dir):
    df = load(sweep_multi_csv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) Partial hit rate vs cache
    ax = axes[0]
    for mode, color, marker in [("multi",  COLOR_MULTI,  "o"),
                                 ("single", COLOR_SINGLE, "s")]:
        sub = df[(df["mode"] == mode) & (df["policy"] == "LFU")].sort_values("cache_max_pages")
        ax.plot(sub["cache_max_pages"], sub["partial_hit_rate"] * 100,
                color=color, marker=marker, label=f"{mode}-turn")

    ax.set_xscale("log", base=2)
    ax.set_xlabel("Cache size (pages)")
    ax.set_ylabel("Partial hit rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Hit rate saturation")
    ax.legend(loc="lower right")

    # Anota ganho no saturado
    sub_m = df[(df["mode"] == "multi") & (df["policy"] == "LFU") &
               (df["cache_max_pages"] == 2000)]
    sub_s = df[(df["mode"] == "single") & (df["policy"] == "LFU") &
               (df["cache_max_pages"] == 2000)]
    if not sub_m.empty and not sub_s.empty:
        phr_m = float(sub_m["partial_hit_rate"].iloc[0]) * 100
        phr_s = float(sub_s["partial_hit_rate"].iloc[0]) * 100
        ax.annotate(f"Δ = {phr_m - phr_s:.1f} pp",
                    xy=(2000, (phr_m + phr_s) / 2),
                    xytext=(700, 50),
                    fontsize=10, color="black",
                    arrowprops=dict(arrowstyle="->", color="black", lw=1))

    # (b) Prefill saved
    ax = axes[1]
    for mode, color, marker in [("multi",  COLOR_MULTI,  "o"),
                                 ("single", COLOR_SINGLE, "s")]:
        sub = df[(df["mode"] == mode) & (df["policy"] == "LFU")].sort_values("cache_max_pages")
        ax.plot(sub["cache_max_pages"], sub["prefill_saved_s"] * 1000,
                color=color, marker=marker, label=f"{mode}-turn")

    ax.set_xscale("log", base=2)
    ax.set_xlabel("Cache size (pages)")
    ax.set_ylabel("Prefill time saved (ms)")
    ax.set_title("(b) Prefill savings")
    ax.legend(loc="lower right")

    # Anota razão
    sub_m = df[(df["mode"] == "multi") & (df["policy"] == "LFU") &
               (df["cache_max_pages"] == 2000)]
    sub_s = df[(df["mode"] == "single") & (df["policy"] == "LFU") &
               (df["cache_max_pages"] == 2000)]
    if not sub_m.empty and not sub_s.empty:
        sav_m = float(sub_m["prefill_saved_s"].iloc[0]) * 1000
        sav_s = float(sub_s["prefill_saved_s"].iloc[0]) * 1000
        ratio = sav_m / sav_s
        ax.text(0.03, 0.95, f"multi/single = {ratio:.2f}×",
                transform=ax.transAxes, fontsize=11, fontweight="bold",
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5",
                          edgecolor="gray", alpha=0.9))

    fig.suptitle("Prefix caching is 2.6× more effective in multi-turn workloads",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "f1_multi_vs_single")


# ─────────────────────────────────────────────────────────
# F2 — Collapse threshold LFU vs LRU
# ─────────────────────────────────────────────────────────
def fig2_collapse(sweep_groups_csv, out_dir,
                  prefix_length=128, tokens_per_page=16):
    df = load(sweep_groups_csv)
    pages_per_group = prefix_length / tokens_per_page

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, mode in zip(axes, ["single", "multi"]):
        caches = sorted(df[df["mode"] == mode]["cache_max_pages"].unique())

        # Grayscale para cache sizes; policy pela linha (solid/dashed)
        cache_alphas = np.linspace(0.4, 1.0, len(caches))

        for cache, alpha in zip(caches, cache_alphas):
            for policy, ls, color in [("LRU", "-", COLOR_LRU),
                                       ("LFU", "--", COLOR_LFU)]:
                sub = df[(df["mode"] == mode) &
                         (df["policy"] == policy) &
                         (df["cache_max_pages"] == cache)].sort_values("n_groups")
                ax.plot(sub["n_groups"], sub["partial_hit_rate"] * 100,
                        color=color, ls=ls, alpha=alpha,
                        marker="o" if policy == "LRU" else "^",
                        label=f"{policy} c={int(cache)}")

        # Linhas verticais de capacidade teórica
        for cache, alpha in zip(caches, cache_alphas):
            theory = cache / pages_per_group
            ax.axvline(theory, color="gray", ls=":", lw=1, alpha=alpha * 0.6)

        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of distinct prefix groups")
        if mode == "single":
            ax.set_ylabel("Partial hit rate (%)")
        ax.set_title(f"({'a' if mode == 'single' else 'b'}) {mode}-turn")
        ax.set_ylim(0, 105)
        ax.legend(loc="lower left", fontsize=8, ncol=2)

    # Anotação no single-turn destacando o achado
    ax_single = axes[0]
    ax_single.text(0.03, 0.05,
                   "LFU sustains 2× more prefixes than LRU\n"
                   "before collapsing below the 90% threshold",
                   transform=ax_single.transAxes,
                   fontsize=9.5, fontweight="bold",
                   verticalalignment="bottom",
                   bbox=dict(boxstyle="round,pad=0.4",
                             facecolor="#fff9e6",
                             edgecolor="#e6a800", alpha=0.9))

    fig.suptitle("LFU sustains 2× more prefixes than LRU before hit-rate collapse",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "f2_collapse")


# ─────────────────────────────────────────────────────────
# F3 — Skew paradox (inverse correlation)
# ─────────────────────────────────────────────────────────
def fig3_skew_paradox(sweep_skew_csv, out_dir):
    df = load(sweep_skew_csv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    # (a) partial hit rate vs skew, por política e modo
    ax = axes[0]
    for mode, marker, ls in [("single", "o", "-"), ("multi", "s", "--")]:
        for policy, color in [("LRU", COLOR_LRU), ("LFU", COLOR_LFU)]:
            sub = df[(df["mode"] == mode) & (df["policy"] == policy)].sort_values("skew")
            alpha = 1.0 if mode == "single" else 0.55
            ax.plot(sub["skew"], sub["partial_hit_rate"] * 100,
                    color=color, marker=marker, ls=ls, alpha=alpha,
                    label=f"{policy} ({mode})")

    ax.set_xlabel("Zipf skew exponent")
    ax.set_ylabel("Partial hit rate (%)")
    ax.set_title("(a) Hit rate vs skew")
    ax.set_ylim(40, 100)
    ax.legend(loc="lower right", fontsize=8, ncol=2)

    # (b) Gap LFU-LRU vs skew — mostra correlação inversa
    ax = axes[1]
    for mode, color, marker in [("single", COLOR_SINGLE, "o"),
                                 ("multi",  COLOR_MULTI,  "s")]:
        skews = sorted(df[df["mode"] == mode]["skew"].unique())
        gaps = []
        for skew in skews:
            lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") & (df["skew"] == skew)]
            lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") & (df["skew"] == skew)]
            if lru.empty or lfu.empty:
                gaps.append(np.nan); continue
            gap = (float(lfu["partial_hit_rate"].iloc[0]) -
                   float(lru["partial_hit_rate"].iloc[0])) * 100
            gaps.append(gap)

        valid = [(s, g) for s, g in zip(skews, gaps) if not np.isnan(g)]
        s_arr, g_arr = zip(*valid)
        corr = np.corrcoef(s_arr, g_arr)[0, 1]

        ax.plot(s_arr, g_arr, color=color, marker=marker,
                label=f"{mode} (r={corr:+.2f})")

    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.set_xlabel("Zipf skew exponent")
    ax.set_ylabel("LFU advantage: partial hit rate gap (pp)")
    ax.set_title("(b) LFU advantage inversely correlated with skew")
    ax.legend(loc="upper right", fontsize=9)

    # Anota o peak em skew=0
    ax.annotate("LFU peak\n(uniform workload)",
                xy=(0.0, 31.3), xytext=(0.7, 27),
                fontsize=9.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=1))

    fig.suptitle("The skew paradox: LFU wins most when workloads are uniform",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "f3_skew_paradox")


# ─────────────────────────────────────────────────────────
# F4 — SizeLRU alpha tuning
# ─────────────────────────────────────────────────────────
def fig4_sizelru_alpha(sweep_alpha_csv, out_dir):
    df = pd.read_csv(sweep_alpha_csv)
    baseline = df[df["alpha"] == "baseline"].copy()
    sweep    = df[df["alpha"] != "baseline"].copy()
    sweep["alpha"] = pd.to_numeric(sweep["alpha"])
    for col in ["partial_hit_rate", "cache_max_pages"]:
        if col in sweep.columns:
            sweep[col] = pd.to_numeric(sweep[col], errors="coerce")
        if col in baseline.columns:
            baseline[col] = pd.to_numeric(baseline[col], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=False)

    for ax, mode in zip(axes, ["single", "multi"]):
        caches = sorted(sweep["cache_max_pages"].unique())
        cache_colors = {64: "#e74c3c", 256: "#2ecc71", 2000: "#3498db"}

        for cache in caches:
            color = cache_colors.get(int(cache), "gray")
            sub = sweep[(sweep["mode"] == mode) &
                        (sweep["cache_max_pages"] == cache)].sort_values("alpha")
            ax.plot(sub["alpha"], sub["partial_hit_rate"] * 100,
                    color=color, marker="D", lw=1.8,
                    label=f"SizeLRU c={int(cache)}")

            # LRU/LFU baselines
            for pol, ls in [("LRU", "--"), ("LFU", ":")]:
                b = baseline[(baseline["mode"] == mode) &
                             (baseline["policy"] == pol) &
                             (baseline["cache_max_pages"] == cache)]
                if not b.empty:
                    val = float(b["partial_hit_rate"].iloc[0]) * 100
                    ax.axhline(val, color=color, ls=ls, lw=1.2, alpha=0.55)

        ax.set_xscale("log")
        ax.set_xlabel(r"SizeLRU $\alpha$")
        if mode == "single":
            ax.set_ylabel("Partial hit rate (%)")
        ax.set_title(f"({'a' if mode == 'single' else 'b'}) {mode}-turn")
        ax.grid(True, alpha=0.25)

        # Marca alpha=5 (default recomendado)
        ax.axvline(5, color="purple", ls="-.", lw=1.5, alpha=0.6)
        ax.text(5.5, ax.get_ylim()[0] + 2, r"default $\alpha$=5",
                fontsize=8, color="purple", rotation=90, va="bottom")

        # Legenda customizada
        from matplotlib.lines import Line2D
        handles = []
        for cache in caches:
            c = cache_colors.get(int(cache), "gray")
            handles.append(Line2D([0], [0], color=c, marker="D", lw=1.8,
                                   label=f"SizeLRU c={int(cache)}"))
        handles.append(Line2D([0], [0], color="gray", ls="--", lw=1.2,
                               alpha=0.7, label="LRU baseline"))
        handles.append(Line2D([0], [0], color="gray", ls=":", lw=1.2,
                               alpha=0.7, label="LFU baseline"))
        ax.legend(handles=handles, loc="lower left", fontsize=7.5)

    # Anota o winner
    axes[0].annotate("Only regime where\nSizeLRU beats LFU:\nsingle-turn, c=256, α=5\n(+3.7 pp)",
                     xy=(5, 81.0), xytext=(0.3, 55),
                     fontsize=9, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="black", lw=1),
                     bbox=dict(boxstyle="round,pad=0.35",
                               facecolor="#e8f5e9",
                               edgecolor="#2e7d32", alpha=0.95))

    fig.suptitle(r"SizeLRU $\alpha$ tuning: useful only in a narrow niche",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "f4_sizelru_alpha")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-multi",
                        default="results/sweep_multi/sweep_multi_results.csv")
    parser.add_argument("--sweep-groups",
                        default="results/sweep_groups/sweep_groups_results.csv")
    parser.add_argument("--sweep-skew",
                        default="results/sweep_skew/sweep_skew_results.csv")
    parser.add_argument("--sweep-alpha",
                        default="results/sweep_alpha/sweep_alpha_results.csv")
    parser.add_argument("--out-dir", default="plots/paper")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating paper figures...\n")

    if Path(args.sweep_multi).exists():
        print("F1: Multi-turn vs Single-turn")
        fig1_multi_vs_single(args.sweep_multi, out_dir)
    else:
        print(f"  SKIP: {args.sweep_multi} not found")

    if Path(args.sweep_groups).exists():
        print("\nF2: Collapse threshold LFU vs LRU")
        fig2_collapse(args.sweep_groups, out_dir)
    else:
        print(f"  SKIP: {args.sweep_groups} not found")

    if Path(args.sweep_skew).exists():
        print("\nF3: Skew paradox")
        fig3_skew_paradox(args.sweep_skew, out_dir)
    else:
        print(f"  SKIP: {args.sweep_skew} not found")

    if Path(args.sweep_alpha).exists():
        print("\nF4: SizeLRU alpha tuning")
        fig4_sizelru_alpha(args.sweep_alpha, out_dir)
    else:
        print(f"  SKIP: {args.sweep_alpha} not found")

    print(f"\nAll paper figures → {out_dir}/")


if __name__ == "__main__":
    main()
