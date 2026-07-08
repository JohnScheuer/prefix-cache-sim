#!/usr/bin/env python3
"""
Compara single-turn vs multi-turn:
  - Hit rate vs cache size (por política)
  - Prefill saved vs cache size
  - Tabela de ganho relativo multi/single
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


POLICY_COLOR = {
    "LRU":     "#1f77b4",
    "LFU":     "#ff7f0e",
    "FIFO":    "#2ca02c",
    "SizeLRU": "#d62728",
}
MODE_LS = {"multi": "-", "single": "--"}
MODE_ALPHA = {"multi": 1.0, "single": 0.55}


def load(path):
    df = pd.read_csv(path)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "memory_utilization", "p50_s", "p95_s", "p99_s",
                "evictions", "cache_max_pages"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def fig_comparison(df, out):
    """2×2: partial_hit_rate, prefill_saved, evictions, p95 — multi vs single."""
    metrics = [
        ("partial_hit_rate", "Partial Hit Rate", lambda x: x * 100, "%"),
        ("prefill_saved_s",  "Prefill Saved",    lambda x: x * 1000, "ms"),
        ("evictions",        "Evictions",         lambda x: x,        "count"),
        ("p95_s",            "P95 Latency",       lambda x: x * 1000, "ms"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (col, title, transform, unit) in zip(axes, metrics):
        for policy in ["LRU", "LFU", "FIFO", "SizeLRU"]:
            color = POLICY_COLOR[policy]
            for mode in ["multi", "single"]:
                sub = df[(df["policy"] == policy) & (df["mode"] == mode)]
                sub = sub.sort_values("cache_max_pages")
                if sub.empty:
                    continue
                ax.plot(sub["cache_max_pages"],
                        transform(sub[col]),
                        color=color,
                        ls=MODE_LS[mode],
                        alpha=MODE_ALPHA[mode],
                        marker="o" if mode == "multi" else "s",
                        ms=6, lw=2,
                        label=f"{policy} ({mode})" if col == "partial_hit_rate" else "_")

        ax.set_xlabel("Cache Max Pages", fontsize=11)
        ax.set_ylabel(f"{title} ({unit})", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)

    # Legend only on first subplot
    handles = []
    for policy in ["LRU", "LFU", "FIFO", "SizeLRU"]:
        handles.append(plt.Line2D([0], [0], color=POLICY_COLOR[policy],
                                  lw=2, label=policy))
    handles.append(plt.Line2D([0], [0], color="gray", lw=2,
                               ls="-",  label="multi-turn"))
    handles.append(plt.Line2D([0], [0], color="gray", lw=2,
                               ls="--", alpha=0.55, label="single-turn"))
    axes[0].legend(handles=handles, fontsize=9, loc="lower right")

    fig.suptitle("Multi-turn vs Single-turn: Todas as Métricas",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out / "multi_vs_single_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → multi_vs_single_comparison.png")


def fig_gain_table(df, out):
    """Tabela de ganho relativo: partial_hit_rate(multi) / partial_hit_rate(single)."""
    policies = ["LRU", "LFU", "FIFO", "SizeLRU"]
    cache_sizes = sorted(df["cache_max_pages"].unique())

    gains = {}
    for pol in policies:
        gains[pol] = []
        for cs in cache_sizes:
            m = df[(df["policy"]==pol) & (df["mode"]=="multi") &
                   (df["cache_max_pages"]==cs)]["partial_hit_rate"]
            s = df[(df["policy"]==pol) & (df["mode"]=="single") &
                   (df["cache_max_pages"]==cs)]["partial_hit_rate"]
            if len(m) > 0 and len(s) > 0 and float(s.iloc[0]) > 0:
                gains[pol].append(float(m.iloc[0]) / float(s.iloc[0]))
            else:
                gains[pol].append(float("nan"))

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")

    col_labels = ["Policy"] + [str(int(cs)) for cs in cache_sizes]
    table_data = []
    for pol in policies:
        row = [pol]
        for g in gains[pol]:
            if np.isnan(g):
                row.append("—")
            else:
                row.append(f"{g:.2f}×")
        table_data.append(row)

    table = ax.table(cellText=table_data, colLabels=col_labels,
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 0:
            cell.set_facecolor("#ecf0f1")
            cell.set_text_props(fontweight="bold")
        elif col > 0 and row > 0:
            try:
                val = float(cell.get_text().get_text().replace("×",""))
                # Verde se ganho > 1, vermelho se < 1
                if val >= 2.0:
                    cell.set_facecolor("#27ae60")
                    cell.set_text_props(color="white", fontweight="bold")
                elif val >= 1.5:
                    cell.set_facecolor("#2ecc71")
                elif val >= 1.0:
                    cell.set_facecolor("#a9dfbf")
                else:
                    cell.set_facecolor("#f1948a")
            except ValueError:
                pass

    ax.set_title("Ganho Relativo: partial_hit_rate(multi) / partial_hit_rate(single)\n"
                 "(verde escuro ≥ 2×, verde claro ≥ 1×)",
                 fontsize=12, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(str(out / "gain_table.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  → gain_table.png")


def print_summary(df):
    print("\n" + "="*60)
    print("MULTI-TURN vs SINGLE-TURN — RESUMO")
    print("="*60)

    # Cache saturação por modo
    for mode in ["multi", "single"]:
        sub = df[df["mode"] == mode]
        max_phr = sub["partial_hit_rate"].max()
        sat_rows = sub[sub["partial_hit_rate"] >= 0.99 * max_phr]
        min_sat  = sat_rows["cache_max_pages"].min() if not sat_rows.empty else "?"
        print(f"\n{mode.upper()}: max partial_hit_rate={max_phr:.3f}"
              f"  satura em cache≥{min_sat}")

    # Ganho médio por política
    print("\nGanho médio de partial_hit_rate (multi/single):")
    for pol in ["LRU", "LFU", "FIFO", "SizeLRU"]:
        m_vals = df[(df["policy"]==pol) & (df["mode"]=="multi")]["partial_hit_rate"]
        s_vals = df[(df["policy"]==pol) & (df["mode"]=="single")]["partial_hit_rate"]
        if len(m_vals) > 0 and len(s_vals) > 0:
            gain = m_vals.mean() / max(s_vals.mean(), 1e-9)
            print(f"  {pol:8s}: {gain:.2f}×")

    # Prefill saved
    print("\nPrefill saved total (cache=2000):")
    for mode in ["multi", "single"]:
        for pol in ["LRU", "LFU"]:
            sub = df[(df["mode"]==mode) & (df["policy"]==pol) &
                     (df["cache_max_pages"]==2000)]
            if not sub.empty:
                s = float(sub["prefill_saved_s"].iloc[0]) * 1000
                print(f"  {mode:6s} {pol}: {s:.1f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_multi/sweep_multi_results.csv")
    parser.add_argument("--out-dir", default="plots/output")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.sweep_csv)
    print(f"Loaded {len(df)} rows: modes={df['mode'].unique().tolist()}")

    print_summary(df)

    print("\nGenerating plots...")
    fig_comparison(df, out)
    fig_gain_table(df, out)
    print(f"Plots → {out}/")


if __name__ == "__main__":
    main()
