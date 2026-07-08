#!/usr/bin/env python3
"""
Analisa o sweep de n_groups.

Métricas:
- capacidade teórica de grupos por cache
- ponto de colapso observado
- política vencedora por regime
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_groups/sweep_groups_results.csv")
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--prefix-length", type=int, default=128)
    parser.add_argument("--out-dir", default="results/analysis_groups")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.sweep_csv)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "memory_utilization", "evictions", "cache_max_pages", "n_groups"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    pages_per_group = args.prefix_length / args.tokens_per_page
    df["groups_capacity_theory"] = df["cache_max_pages"] / pages_per_group
    df["oversubscription"] = df["n_groups"] / df["groups_capacity_theory"]

    print("=" * 68)
    print("N_GROUPS SWEEP ANALYSIS")
    print("=" * 68)
    print(f"pages_per_group = prefix_length / tokens_per_page = "
          f"{args.prefix_length} / {args.tokens_per_page} = {pages_per_group:.1f}")

    # 1) Política vencedora por regime
    print("\n1. MELHOR POLÍTICA POR REGIME")
    best_rows = []
    for mode in sorted(df["mode"].unique()):
        for cache in sorted(df["cache_max_pages"].unique()):
            sub = df[(df["mode"] == mode) & (df["cache_max_pages"] == cache)]
            for g in sorted(sub["n_groups"].unique()):
                ss = sub[sub["n_groups"] == g].sort_values("partial_hit_rate",
                                                           ascending=False)
                best = ss.iloc[0]
                best_rows.append(best)
                print(f"  mode={mode:6s} cache={int(cache):>3} groups={int(g):>3} "
                      f"best={best['policy']:>3s} phr={best['partial_hit_rate']:.3f}")

    pd.DataFrame(best_rows).to_csv(out_dir / "best_policy_by_regime.csv", index=False)

    # 2) Ponto de colapso por curva
    print("\n2. PONTO DE COLAPSO (partial_hit_rate < 90% do valor em g=1)")
    collapse_rows = []
    for mode in sorted(df["mode"].unique()):
        for policy in sorted(df["policy"].unique()):
            for cache in sorted(df["cache_max_pages"].unique()):
                sub = df[(df["mode"] == mode) &
                         (df["policy"] == policy) &
                         (df["cache_max_pages"] == cache)].sort_values("n_groups")
                if sub.empty:
                    continue

                base = float(sub.iloc[0]["partial_hit_rate"])
                thr90 = 0.90 * base
                thr75 = 0.75 * base

                g90 = None
                g75 = None
                for _, row in sub.iterrows():
                    if g90 is None and row["partial_hit_rate"] < thr90:
                        g90 = int(row["n_groups"])
                    if g75 is None and row["partial_hit_rate"] < thr75:
                        g75 = int(row["n_groups"])

                theory = float(sub.iloc[0]["groups_capacity_theory"])
                collapse_rows.append({
                    "mode": mode,
                    "policy": policy,
                    "cache_max_pages": int(cache),
                    "base_phr_g1": base,
                    "collapse_90pct_n_groups": g90,
                    "collapse_75pct_n_groups": g75,
                    "theory_groups_capacity": theory,
                })

                print(f"  mode={mode:6s} policy={policy:>3s} cache={int(cache):>3} "
                      f"base={base:.3f}  collapse90={g90}  collapse75={g75}  "
                      f"theory={theory:.1f}")

    pd.DataFrame(collapse_rows).to_csv(out_dir / "collapse_summary.csv", index=False)

    # 3) LFU vs LRU gap
    print("\n3. GAP LFU - LRU (partial hit rate, pp)")
    gap_rows = []
    for mode in sorted(df["mode"].unique()):
        for cache in sorted(df["cache_max_pages"].unique()):
            for g in sorted(df["n_groups"].unique()):
                lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                         (df["cache_max_pages"] == cache) &
                         (df["n_groups"] == g)]
                lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                         (df["cache_max_pages"] == cache) &
                         (df["n_groups"] == g)]
                if lfu.empty or lru.empty:
                    continue
                gap = (float(lfu.iloc[0]["partial_hit_rate"]) -
                       float(lru.iloc[0]["partial_hit_rate"])) * 100.0
                gap_rows.append({
                    "mode": mode,
                    "cache_max_pages": int(cache),
                    "n_groups": int(g),
                    "lfu_minus_lru_pp": gap,
                })
                print(f"  mode={mode:6s} cache={int(cache):>3} groups={int(g):>3} "
                      f"LFU-LRU={gap:+.1f}pp")

    pd.DataFrame(gap_rows).to_csv(out_dir / "lfu_minus_lru.csv", index=False)

    # 4) Executive summary
    print("\n4. EXECUTIVE SUMMARY")
    for mode in sorted(df["mode"].unique()):
        sub = df[df["mode"] == mode]
        best_mean = (sub.groupby("policy")["partial_hit_rate"]
                       .mean().sort_values(ascending=False))
        winner = best_mean.index[0]
        print(f"  {mode:6s}: policy with best mean partial_hit_rate = {winner}")

    print(f"\n→ {out_dir / 'best_policy_by_regime.csv'}")
    print(f"→ {out_dir / 'collapse_summary.csv'}")
    print(f"→ {out_dir / 'lfu_minus_lru.csv'}")


if __name__ == "__main__":
    main()
