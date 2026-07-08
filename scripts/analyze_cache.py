#!/usr/bin/env python3
"""
Analyze sweep results: identify regimes, compute Pareto frontier,
generate summary table.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compute_pareto(df: pd.DataFrame,
                   x_col: str = "cache_max_pages",
                   y_col: str = "hit_rate") -> pd.DataFrame:
    """
    Compute Pareto frontier: maximize y while minimizing x.
    """
    df = df.sort_values(x_col).reset_index(drop=True)
    pareto = []
    best_y = -np.inf

    for _, row in df.iterrows():
        if row[y_col] > best_y:
            pareto.append(row)
            best_y = row[y_col]

    return pd.DataFrame(pareto)


def identify_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each configuration into regimes:
    - SATURATED: hit_rate > 0.9 × max_hit_rate (diminishing returns)
    - EFFICIENT:  hit_rate > 0.5 × max_hit_rate (good tradeoff)
    - STARVED:   hit_rate < 0.2 × max_hit_rate (cache too small)
    """
    max_hr = df["hit_rate"].max()
    if max_hr == 0:
        df["regime"] = "STARVED"
        return df

    conditions = [
        df["hit_rate"] >= 0.9 * max_hr,
        df["hit_rate"] >= 0.5 * max_hr,
    ]
    choices = ["SATURATED", "EFFICIENT"]
    df["regime"] = np.select(conditions, choices, default="STARVED")
    return df


def main():
    parser = argparse.ArgumentParser(description="Analyze prefix cache sweep")
    parser.add_argument("--sweep-csv", default="results/sweep/sweep_results.csv")
    parser.add_argument("--out-dir", default="results/analysis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.sweep_csv).exists():
        print(f"Sweep CSV not found: {args.sweep_csv}")
        sys.exit(1)

    df = pd.read_csv(args.sweep_csv)

    # Convert types
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                 "memory_utilization", "p50_s", "p95_s", "p99_s",
                 "cache_max_pages", "evictions", "total_requests",
                 "full_hits", "partial_hits", "misses"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print("=" * 60)
    print("PREFIX CACHE SWEEP ANALYSIS")
    print("=" * 60)

    # Per-policy analysis
    for policy in df["policy"].unique():
        pdf = df[df["policy"] == policy].copy()
        pdf = identify_regimes(pdf)

        print(f"\n--- Policy: {policy} ---")
        print(f"  Configs tested: {len(pdf)}")
        print(f"  Hit rate range: {pdf['hit_rate'].min():.3f} – {pdf['hit_rate'].max():.3f}")
        print(f"  Best hit rate at cache_max_pages = "
              f"{pdf.loc[pdf['hit_rate'].idxmax(), 'cache_max_pages']:.0f}")

        # Pareto
        pareto = compute_pareto(pdf, "cache_max_pages", "hit_rate")
        print(f"  Pareto points: {len(pareto)}")

        # Regimes
        for regime in ["SATURATED", "EFFICIENT", "STARVED"]:
            count = (pdf["regime"] == regime).sum()
            if count > 0:
                print(f"    {regime}: {count} configs")

        # Save per-policy results
        pdf.to_csv(str(out_dir / f"{policy}_analysis.csv"), index=False)

    # Cross-policy comparison at each cache size
    print("\n--- Cross-policy comparison ---")
    for cache_size in sorted(df["cache_max_pages"].unique()):
        subset = df[df["cache_max_pages"] == cache_size]
        best = subset.loc[subset["hit_rate"].idxmax()]
        print(f"  cache={cache_size:>5}: best={best['policy']:>7} "
              f"hit_rate={best['hit_rate']:.3f} "
              f"prefill_saved={float(best['prefill_saved_s'])*1000:.2f}ms")

    # Overall Pareto (all policies)
    overall_pareto = compute_pareto(df, "cache_max_pages", "hit_rate")
    overall_pareto.to_csv(str(out_dir / "pareto_frontier.csv"), index=False)

    # Summary table
    summary = df.groupby("policy").agg({
        "hit_rate": ["mean", "max"],
        "prefill_saved_s": "max",
        "evictions": "mean",
        "p95_s": "min",
    }).round(4)
    summary.to_csv(str(out_dir / "policy_summary.csv"))
    print(f"\nSummary table → {out_dir / 'policy_summary.csv'}")

    # LaTeX table
    latex_path = out_dir / "summary_table.tex"
    with open(latex_path, "w") as f:
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\toprule\n")
        f.write("Policy & Mean Hit Rate & Max Hit Rate & "
                "Best P95 (ms) & Max Prefill Saved (ms) \\\\\n")
        f.write("\\midrule\n")
        for policy in df["policy"].unique():
            pdf = df[df["policy"] == policy]
            f.write(f"{policy} & {pdf['hit_rate'].mean():.3f} & "
                    f"{pdf['hit_rate'].max():.3f} & "
                    f"{pdf['p95_s'].min()*1000:.2f} & "
                    f"{pdf['prefill_saved_s'].max()*1000:.2f} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
    print(f"LaTeX table → {latex_path}")

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()