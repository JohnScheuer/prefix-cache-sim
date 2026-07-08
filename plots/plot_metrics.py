#!/usr/bin/env python3
"""
Plots para prefix-cache-sim sweep results.
Gera 4 figuras:
  1. hit_rate vs cache_size (curva de saturação)
  2. partial_hit_rate vs cache_size
  3. evictions vs cache_size
  4. Pareto: cache_pages vs hit_rate (com partial como tamanho do marcador)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

POLICY_STYLE = {
    "LRU":     {"color": "#1f77b4", "marker": "o", "ls": "-"},
    "LFU":     {"color": "#ff7f0e", "marker": "^", "ls": "--"},
    "FIFO":    {"color": "#2ca02c", "marker": "s", "ls": "-."},
    "SizeLRU": {"color": "#d62728", "marker": "D", "ls": ":"},
}

def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "memory_utilization", "p50_s", "p95_s", "p99_s",
                "evictions", "cache_max_pages", "total_requests",
                "full_hits", "partial_hits", "misses"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def fig_hit_rate(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Full hit rate ──
    ax = axes[0]
    for pol, grp in df.groupby("policy"):
        grp = grp.sort_values("cache_max_pages")
        s = POLICY_STYLE.get(pol, {})
        ax.plot(grp["cache_max_pages"], grp["hit_rate"] * 100,
                color=s.get("color"), marker=s.get("marker"),
                ls=s.get("ls"), lw=2, ms=7, label=pol)

    # Linha de saturação
    max_hr = df["hit_rate"].max() * 100
    ax.axhline(max_hr, color="gray", ls="--", lw=1, alpha=0.6,
               label=f"Saturação ({max_hr:.1f}%)")
    ax.set_xlabel("Cache Max Pages", fontsize=12)
    ax.set_ylabel("Full Hit Rate (%)", fontsize=12)
    ax.set_title("Full Hit Rate vs Cache Size", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # ── Partial hit rate ──
    ax = axes[1]
    for pol, grp in df.groupby("policy"):
        grp = grp.sort_values("cache_max_pages")
        s = POLICY_STYLE.get(pol, {})
        ax.plot(grp["cache_max_pages"], grp["partial_hit_rate"] * 100,
                color=s.get("color"), marker=s.get("marker"),
                ls=s.get("ls"), lw=2, ms=7, label=pol)

    ax.set_xlabel("Cache Max Pages", fontsize=12)
    ax.set_ylabel("Partial Hit Rate (%)", fontsize=12)
    ax.set_title("Partial Hit Rate vs Cache Size", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0, top=100)

    fig.suptitle("Prefix Cache: Hit Rate Saturation Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(str(out / "hit_rate_vs_cache_size.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → hit_rate_vs_cache_size.png")


def fig_evictions(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5))

    for pol, grp in df.groupby("policy"):
        grp = grp.sort_values("cache_max_pages")
        s = POLICY_STYLE.get(pol, {})
        ax.plot(grp["cache_max_pages"], grp["evictions"],
                color=s.get("color"), marker=s.get("marker"),
                ls=s.get("ls"), lw=2, ms=7, label=pol)

    ax.axhline(0, color="gray", ls="--", lw=1, alpha=0.5)
    ax.set_xlabel("Cache Max Pages", fontsize=12)
    ax.set_ylabel("Eviction Events", fontsize=12)
    ax.set_title("Evictions vs Cache Size", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out / "evictions_vs_cache_size.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → evictions_vs_cache_size.png")


def fig_pareto(df: pd.DataFrame, out: Path):
    """Pareto: cache_pages (custo) vs hit_rate (benefício).
    Marcadores maiores = partial_hit_rate maior.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    for pol, grp in df.groupby("policy"):
        s = POLICY_STYLE.get(pol, {})
        sizes = (grp["partial_hit_rate"] * 400 + 40).values
        sc = ax.scatter(grp["cache_max_pages"], grp["hit_rate"] * 100,
                        c=s.get("color"), marker=s.get("marker"),
                        s=sizes, alpha=0.85, label=pol,
                        edgecolors="white", linewidths=0.5)

        # Anota cache_size
        for _, row in grp.iterrows():
            ax.annotate(f'{int(row["cache_max_pages"])}',
                        (row["cache_max_pages"], row["hit_rate"] * 100),
                        fontsize=7, color=s.get("color"), alpha=0.8,
                        textcoords="offset points", xytext=(6, 4))

    # Linha de Pareto (LFU domina em cache pequeno)
    ax.set_xlabel("Cache Max Pages (custo de memória)", fontsize=12)
    ax.set_ylabel("Full Hit Rate (%)", fontsize=12)
    ax.set_title("Pareto: Memória vs Hit Rate\n"
                 "(tamanho do marcador ∝ partial hit rate)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out / "pareto_memory_hitrate.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → pareto_memory_hitrate.png")


def fig_prefill_saved(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Prefill saved (ms)
    ax = axes[0]
    for pol, grp in df.groupby("policy"):
        grp = grp.sort_values("cache_max_pages")
        s = POLICY_STYLE.get(pol, {})
        ax.plot(grp["cache_max_pages"], grp["prefill_saved_s"] * 1000,
                color=s.get("color"), marker=s.get("marker"),
                ls=s.get("ls"), lw=2, ms=7, label=pol)
    ax.set_xlabel("Cache Max Pages", fontsize=12)
    ax.set_ylabel("Total Prefill Saved (ms)", fontsize=12)
    ax.set_title("Prefill Time Saved vs Cache Size", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # P95 latency (ms)
    ax = axes[1]
    for pol, grp in df.groupby("policy"):
        grp = grp.sort_values("cache_max_pages")
        s = POLICY_STYLE.get(pol, {})
        ax.plot(grp["cache_max_pages"], grp["p95_s"] * 1000,
                color=s.get("color"), marker=s.get("marker"),
                ls=s.get("ls"), lw=2, ms=7, label=pol)
    ax.set_xlabel("Cache Max Pages", fontsize=12)
    ax.set_ylabel("P95 Latency (ms)", fontsize=12)
    ax.set_title("P95 Latency vs Cache Size", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Prefill Savings & Latency", fontsize=14)
    fig.tight_layout()
    fig.savefig(str(out / "prefill_and_latency.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → prefill_and_latency.png")


def fig_summary_table(df: pd.DataFrame, out: Path):
    """Tabela visual: políticas × cache sizes."""
    pivot = df.pivot_table(
        index="cache_max_pages",
        columns="policy",
        values="hit_rate",
        aggfunc="first"
    ) * 100

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")

    policies = list(pivot.columns)
    cache_sizes = list(pivot.index)

    table_data = []
    for cs in cache_sizes:
        row = [str(cs)]
        for pol in policies:
            val = pivot.loc[cs, pol] if pol in pivot.columns else float("nan")
            row.append(f"{val:.1f}%")
        table_data.append(row)

    col_labels = ["Cache Pages"] + policies
    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.3, 1.8)

    # Colore células pelo valor
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif col > 0:
            try:
                val = float(cell.get_text().get_text().replace("%", ""))
                intensity = val / (df["hit_rate"].max() * 100)
                cell.set_facecolor(plt.cm.YlGn(intensity * 0.8 + 0.1))
            except ValueError:
                pass

    ax.set_title("Full Hit Rate (%) por Política e Cache Size",
                 fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(str(out / "summary_table.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → summary_table.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv", default="results/sweep/sweep_results.csv")
    parser.add_argument("--out-dir",   default="plots/output")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.sweep_csv)
    print(f"Loaded {len(df)} rows, policies: {df['policy'].unique().tolist()}")
    print("Generating plots...")

    fig_hit_rate(df, out)
    fig_evictions(df, out)
    fig_pareto(df, out)
    fig_prefill_saved(df, out)
    fig_summary_table(df, out)

    print(f"\nAll plots → {out}/")


if __name__ == "__main__":
    main()
