#!/usr/bin/env python3
"""
Analisa o sweep de skew.

Testa a hipótese: 
  ganho de LFU sobre LRU cresce com skew da distribuição Zipf.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def zipf_hotset_fraction(skew, n_groups=20, top_k=None):
    """
    Fração do tráfego capturada pelos top-k grupos numa distribuição Zipf.
    Se top_k é None, calcula para cada k=1..n_groups.
    """
    if skew == 0:
        weights = np.ones(n_groups) / n_groups
    else:
        ranks = np.arange(1, n_groups + 1, dtype=float)
        weights = 1.0 / (ranks ** skew)
        weights /= weights.sum()
    if top_k is not None:
        return float(weights[:top_k].sum())
    return weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_skew/sweep_skew_results.csv")
    parser.add_argument("--n-groups", type=int, default=20)
    parser.add_argument("--cache-max-pages", type=int, default=256)
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--prefix-length", type=int, default=128)
    parser.add_argument("--out-dir", default="results/analysis_skew")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.sweep_csv)
    for col in ["hit_rate", "partial_hit_rate", "prefill_saved_s",
                "evictions", "cache_max_pages", "skew", "n_groups"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    pages_per_group = args.prefix_length / args.tokens_per_page
    capacity_groups = args.cache_max_pages / pages_per_group

    print("=" * 68)
    print("SKEW SWEEP ANALYSIS")
    print("=" * 68)
    print(f"n_groups        = {args.n_groups}")
    print(f"cache           = {args.cache_max_pages} pages")
    print(f"pages/group     = {pages_per_group:.1f}")
    print(f"capacity_groups = {capacity_groups:.1f}")
    print(f"oversubscription= {args.n_groups / capacity_groups:.2f}x")

    # 1) Efeito do skew na distribuição
    print("\n1. DISTRIBUIÇÃO ZIPF (fração do tráfego nos top-k grupos)")
    print(f"  {'skew':>5}  {'top1':>6}  {'top5':>6}  {'top10':>6}  "
          f"{'hotset_fits_cache':>18}")
    print("  " + "-" * 55)
    for skew in sorted(df["skew"].unique()):
        w = zipf_hotset_fraction(skew, args.n_groups)
        top_k_fits = int(np.floor(capacity_groups))
        hotset = w[:top_k_fits].sum()
        print(f"  {skew:>5.1f}  {w[0]:>6.3f}  {w[:5].sum():>6.3f}  "
              f"{w[:10].sum():>6.3f}  top{top_k_fits}={hotset:.3f}")

    # 2) Partial hit rate por (mode, policy, skew)
    print("\n2. PARTIAL HIT RATE vs SKEW")
    for mode in sorted(df["mode"].unique()):
        print(f"\n  mode={mode}")
        print(f"    {'skew':>5}  {'LRU':>7}  {'LFU':>7}  {'LFU-LRU (pp)':>13}")
        print("    " + "-" * 40)
        for skew in sorted(df["skew"].unique()):
            lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                     (df["skew"] == skew)]
            lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                     (df["skew"] == skew)]
            if lru.empty or lfu.empty:
                continue
            lru_v = float(lru.iloc[0]["partial_hit_rate"])
            lfu_v = float(lfu.iloc[0]["partial_hit_rate"])
            gap = (lfu_v - lru_v) * 100
            print(f"    {skew:>5.1f}  {lru_v:>7.3f}  {lfu_v:>7.3f}  "
                  f"{gap:>+12.1f}pp")

    # 3) Correlação skew vs gap
    print("\n3. CORRELAÇÃO SKEW vs GAP (LFU-LRU)")
    for mode in sorted(df["mode"].unique()):
        skews = []
        gaps = []
        for skew in sorted(df["skew"].unique()):
            lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                     (df["skew"] == skew)]
            lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                     (df["skew"] == skew)]
            if lru.empty or lfu.empty:
                continue
            skews.append(skew)
            gaps.append((float(lfu.iloc[0]["partial_hit_rate"]) -
                         float(lru.iloc[0]["partial_hit_rate"])) * 100)
        if len(skews) < 2:
            continue
        corr = np.corrcoef(skews, gaps)[0, 1]
        mean_gap = np.mean(gaps)
        max_gap = np.max(gaps)
        skew_max = skews[np.argmax(gaps)]
        print(f"  mode={mode:6s}: corr={corr:+.3f}  "
              f"mean_gap={mean_gap:+.1f}pp  "
              f"max_gap={max_gap:+.1f}pp @ skew={skew_max}")

    # 4) Prefill saved
    print("\n4. PREFILL SAVED (ms) vs SKEW")
    for mode in sorted(df["mode"].unique()):
        print(f"\n  mode={mode}")
        print(f"    {'skew':>5}  {'LRU (ms)':>10}  {'LFU (ms)':>10}  "
              f"{'ganho LFU':>10}")
        print("    " + "-" * 45)
        for skew in sorted(df["skew"].unique()):
            lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                     (df["skew"] == skew)]
            lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                     (df["skew"] == skew)]
            if lru.empty or lfu.empty:
                continue
            lru_ms = float(lru.iloc[0]["prefill_saved_s"]) * 1000
            lfu_ms = float(lfu.iloc[0]["prefill_saved_s"]) * 1000
            gain = lfu_ms - lru_ms
            print(f"    {skew:>5.1f}  {lru_ms:>10.1f}  {lfu_ms:>10.1f}  "
                  f"{gain:>+9.1f}ms")

    # 5) Executive summary
    print("\n5. EXECUTIVE SUMMARY")
    for mode in sorted(df["mode"].unique()):
        sub = df[df["mode"] == mode]
        # Best skew (highest gap)
        best_gap = -np.inf
        best_skew = None
        for skew in sorted(sub["skew"].unique()):
            lru = sub[(sub["policy"] == "LRU") & (sub["skew"] == skew)]
            lfu = sub[(sub["policy"] == "LFU") & (sub["skew"] == skew)]
            if lru.empty or lfu.empty:
                continue
            gap = (float(lfu.iloc[0]["partial_hit_rate"]) -
                   float(lru.iloc[0]["partial_hit_rate"])) * 100
            if gap > best_gap:
                best_gap = gap
                best_skew = skew
        print(f"  {mode:6s}: best gap = {best_gap:+.1f}pp @ skew={best_skew}")

    # 6) Save analysis CSV
    analysis_rows = []
    for mode in sorted(df["mode"].unique()):
        for skew in sorted(df["skew"].unique()):
            lru = df[(df["mode"] == mode) & (df["policy"] == "LRU") &
                     (df["skew"] == skew)]
            lfu = df[(df["mode"] == mode) & (df["policy"] == "LFU") &
                     (df["skew"] == skew)]
            if lru.empty or lfu.empty:
                continue
            analysis_rows.append({
                "mode": mode,
                "skew": skew,
                "lru_phr": float(lru.iloc[0]["partial_hit_rate"]),
                "lfu_phr": float(lfu.iloc[0]["partial_hit_rate"]),
                "gap_pp": (float(lfu.iloc[0]["partial_hit_rate"]) -
                           float(lru.iloc[0]["partial_hit_rate"])) * 100,
                "lru_prefill_ms": float(lru.iloc[0]["prefill_saved_s"]) * 1000,
                "lfu_prefill_ms": float(lfu.iloc[0]["prefill_saved_s"]) * 1000,
            })
    pd.DataFrame(analysis_rows).to_csv(out_dir / "skew_analysis.csv", index=False)
    print(f"\n→ {out_dir / 'skew_analysis.csv'}")


if __name__ == "__main__":
    main()
