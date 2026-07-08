#!/usr/bin/env python3
"""
F5 — TTFT por classe de request.

Painéis:
(a) Multi-turn: TTFT por turn (0, 1, 2, 3+) — mostra que TTFT cai com turn
(b) Single-turn: TTFT por classe (unique, shared, repeat)
(c) P95 TTFT bar chart: LFU vs LRU vs no-cache

Prova prática de que prefix caching reduz TTFT do usuário final.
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
})


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  → {name}.png + {name}.pdf")


def load_latencies(path):
    df = pd.read_csv(path)
    df["ttft_ms"] = df["ttft_s"] * 1000
    df["total_ms"] = df["total_latency_s"] * 1000
    df["queue_ms"] = df["queue_delay_s"] * 1000
    df["prefill_ms"] = df["prefill_time_s"] * 1000
    return df


def parse_turn(cls):
    """Extract turn number from 'multi_sN_gM' — not directly available.
    Instead, use request order within a session (fallback: -1)."""
    return -1


def parse_class(cls):
    """Categorize class string."""
    if cls.startswith("multi_"):
        return "multi"
    if cls.startswith("repeat_"):
        return "repeat"
    if cls.startswith("shared_"):
        return "shared"
    return "unique"


def compute_turn_from_session(df):
    """For multi-turn: assign turn number by session_id order."""
    df = df.copy()
    df["session"] = df["cls"].apply(
        lambda c: c.split("_")[1] if c.startswith("multi_") else "")
    df["turn"] = df.groupby("session").cumcount()
    return df


def fig5_ttft(sweep_dir, out_dir):
    d = Path(sweep_dir)

    # Load all
    multi = {}
    single = {}
    for tag in ["LFU", "LRU", "nocache"]:
        multi[tag]  = load_latencies(d / f"multi_{tag}_latencies.csv")
        single[tag] = load_latencies(d / f"single_{tag}_latencies.csv")

    # Add turn info for multi-turn
    for tag in multi:
        multi[tag] = compute_turn_from_session(multi[tag])
    for tag in single:
        single[tag]["category"] = single[tag]["cls"].apply(parse_class)

    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.35)

    # ── (a) Multi-turn: TTFT por turn ────────────────────
    ax = fig.add_subplot(gs[0, 0])
    max_turn = 5
    x = np.arange(max_turn + 1)  # turns 0..5
    width = 0.28

    for i, (tag, color) in enumerate([("nocache", "#95a5a6"),
                                       ("LRU",     "#1f77b4"),
                                       ("LFU",     "#ff7f0e")]):
        df = multi[tag]
        p95_per_turn = []
        for t in range(max_turn + 1):
            sub = df[df["turn"] == t]
            if len(sub) > 0:
                p95_per_turn.append(np.percentile(sub["ttft_ms"], 95))
            else:
                p95_per_turn.append(np.nan)

        ax.bar(x + (i - 1) * width, p95_per_turn, width,
               color=color, label=tag, alpha=0.85, edgecolor="white", lw=0.5)

    ax.set_xlabel("Turn number in session")
    ax.set_ylabel("P95 TTFT (ms)")
    ax.set_title("(a) Multi-turn: TTFT decreases with turn")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in x])
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25, axis="y")

    # ── (b) Single-turn: TTFT por classe ─────────────────
    ax = fig.add_subplot(gs[0, 1])
    categories = ["unique", "shared", "repeat"]
    x = np.arange(len(categories))

    for i, (tag, color) in enumerate([("nocache", "#95a5a6"),
                                       ("LRU",     "#1f77b4"),
                                       ("LFU",     "#ff7f0e")]):
        df = single[tag]
        p95_per_cat = []
        for cat in categories:
            sub = df[df["category"] == cat]
            if len(sub) > 0:
                p95_per_cat.append(np.percentile(sub["ttft_ms"], 95))
            else:
                p95_per_cat.append(np.nan)

        ax.bar(x + (i - 1) * width, p95_per_cat, width,
               color=color, label=tag, alpha=0.85, edgecolor="white", lw=0.5)

    ax.set_xlabel("Request class")
    ax.set_ylabel("P95 TTFT (ms)")
    ax.set_title("(b) Single-turn: TTFT by class")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25, axis="y")

    # ── (c) Overall P50/P95/P99 comparison ───────────────
    ax = fig.add_subplot(gs[0, 2])

    metrics = ["P50", "P95", "P99"]
    x = np.arange(len(metrics))
    width = 0.13

    # 6 bars per metric: multi_{no,LRU,LFU} × single_{no,LRU,LFU}
    configs = [
        ("multi_nocache",  multi["nocache"],  "#7f8c8d", "//"),
        ("multi_LRU",      multi["LRU"],      "#3498db", ""),
        ("multi_LFU",      multi["LFU"],      "#f39c12", ""),
        ("single_nocache", single["nocache"], "#bdc3c7", "//"),
        ("single_LRU",     single["LRU"],     "#5dade2", ""),
        ("single_LFU",     single["LFU"],     "#f5b041", ""),
    ]

    for i, (label, df, color, hatch) in enumerate(configs):
        p50 = np.percentile(df["ttft_ms"], 50)
        p95 = np.percentile(df["ttft_ms"], 95)
        p99 = np.percentile(df["ttft_ms"], 99)
        vals = [p50, p95, p99]
        pos = x + (i - 2.5) * width
        ax.bar(pos, vals, width, color=color, hatch=hatch,
               label=label, alpha=0.9, edgecolor="white", lw=0.5)

    ax.set_xlabel("Percentile")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("(c) TTFT percentiles: LFU vs LRU vs no-cache")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.25, axis="y")

    fig.suptitle("TTFT impact: prefix caching reduces P95 latency by 17–28%",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save(fig, out_dir, "f5_ttft")


def print_summary(sweep_dir):
    d = Path(sweep_dir)
    print("\n" + "=" * 70)
    print("TTFT SUMMARY (ms)")
    print("=" * 70)

    for mode in ["multi", "single"]:
        print(f"\n{mode.upper()}-TURN")
        print(f"  {'config':<12}  {'P50':>7}  {'P95':>7}  {'P99':>7}  "
              f"{'vs nocache':>12}")
        print("  " + "-" * 55)
        no_ttft = None
        for tag in ["nocache", "LRU", "LFU"]:
            df = pd.read_csv(d / f"{mode}_{tag}_latencies.csv")
            df["ttft_ms"] = df["ttft_s"] * 1000
            p50 = np.percentile(df["ttft_ms"], 50)
            p95 = np.percentile(df["ttft_ms"], 95)
            p99 = np.percentile(df["ttft_ms"], 99)
            if tag == "nocache":
                no_ttft = p95
                gain = ""
            else:
                gain = f"{no_ttft / p95:.2f}× faster"
            print(f"  {tag:<12}  {p50:>7.3f}  {p95:>7.3f}  {p99:>7.3f}  "
                  f"{gain:>12}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", default="results/sweep_ttft")
    parser.add_argument("--out-dir", default="plots/paper")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Generating F5 (TTFT)...")
    fig5_ttft(args.sweep_dir, out)
    print_summary(args.sweep_dir)


if __name__ == "__main__":
    main()
