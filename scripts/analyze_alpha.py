#!/usr/bin/env python3
"""
Analisa o sweep de alpha do SizeLRU.

Responde:
  1. Qual alpha maximiza partial_hit_rate por (mode, cache_size)?
  2. Em quais regimes SizeLRU supera LRU e LFU?
  3. Qual o melhor alpha global (menor perda máxima)?
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def load(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def to_float(v, default=0.0):
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-csv",
                        default="results/sweep_alpha/sweep_alpha_results.csv")
    parser.add_argument("--out-dir", default="results/analysis_alpha")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load(args.sweep_csv)

    # Separa baselines e SizeLRU
    baselines = [r for r in rows if r["alpha"] == "baseline"]
    sizelru   = [r for r in rows if r["alpha"] != "baseline"]

    # Indexa baselines: (mode, policy, cache_size) → partial_hit_rate
    base_idx = {}
    for r in baselines:
        key = (r["mode"], r["policy"], int(r["cache_max_pages"]))
        base_idx[key] = to_float(r["partial_hit_rate"])

    modes       = sorted(set(r["mode"]        for r in rows))
    cache_sizes = sorted(set(int(r["cache_max_pages"]) for r in rows))
    alphas      = sorted(set(to_float(r["alpha"]) for r in sizelru))

    print("=" * 70)
    print("ANÁLISE DO SWEEP DE ALPHA — SizeLRU")
    print("=" * 70)

    # ── 1. Melhor alpha por (mode, cache_size) ──────────────────────
    print("\n1. MELHOR ALPHA POR REGIME")
    print(f"   {'modo':8s}  {'cache':>6}  {'best_alpha':>10}  "
          f"{'phr_best':>9}  {'phr_LRU':>8}  {'phr_LFU':>8}  "
          f"{'vs_LRU':>7}  {'vs_LFU':>7}")
    print("   " + "-" * 68)

    best_alpha_table = []

    for mode in modes:
        for cs in cache_sizes:
            # SizeLRU values
            candidates = [
                (to_float(r["alpha"]),
                 to_float(r["partial_hit_rate"]))
                for r in sizelru
                if r["mode"] == mode and int(r["cache_max_pages"]) == cs
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda x: x[0])

            best_a, best_phr = max(candidates, key=lambda x: x[1])

            lru = base_idx.get((mode, "LRU", cs), 0.0)
            lfu = base_idx.get((mode, "LFU", cs), 0.0)

            vs_lru = (best_phr - lru) * 100  # pp
            vs_lfu = (best_phr - lfu) * 100

            marker = ""
            if vs_lru > 0 and vs_lfu > 0:
                marker = "★ BEST"
            elif vs_lru > 0:
                marker = "↑ LRU"

            print(f"   {mode:8s}  {cs:>6}  {best_a:>10.1f}  "
                  f"{best_phr:>9.3f}  {lru:>8.3f}  {lfu:>8.3f}  "
                  f"{vs_lru:>+6.1f}pp  {vs_lfu:>+6.1f}pp  {marker}")

            best_alpha_table.append({
                "mode": mode, "cache_max_pages": cs,
                "best_alpha": best_a, "phr_best": best_phr,
                "phr_lru": lru, "phr_lfu": lfu,
                "vs_lru_pp": vs_lru, "vs_lfu_pp": vs_lfu,
            })

    # ── 2. Regimes onde SizeLRU supera ambos ───────────────────────
    print("\n2. REGIMES ONDE SizeLRU SUPERA LRU E LFU")
    wins = [r for r in best_alpha_table
            if r["vs_lru_pp"] > 0 and r["vs_lfu_pp"] > 0]
    if wins:
        for w in wins:
            print(f"   mode={w['mode']:8s}  cache={w['cache_max_pages']:>6}  "
                  f"alpha={w['best_alpha']:>6.1f}  "
                  f"phr={w['phr_best']:.3f}  "
                  f"vs_LRU={w['vs_lru_pp']:+.1f}pp  "
                  f"vs_LFU={w['vs_lfu_pp']:+.1f}pp")
    else:
        print("   Nenhum regime — SizeLRU nunca supera ambos simultaneamente.")

    # ── 3. Melhor alpha global (minimax de perda) ───────────────────
    print("\n3. MELHOR ALPHA GLOBAL (minimiza perda máxima vs LFU)")
    print(f"   {'alpha':>8}  {'max_loss_pp':>12}  {'mean_loss_pp':>13}  "
          f"{'n_wins_vs_LRU':>14}")
    print("   " + "-" * 55)

    alpha_stats = []
    for alpha in alphas:
        losses = []
        wins_vs_lru = 0
        for mode in modes:
            for cs in cache_sizes:
                sz_rows = [r for r in sizelru
                           if r["mode"] == mode
                           and int(r["cache_max_pages"]) == cs
                           and abs(to_float(r["alpha"]) - alpha) < 1e-9]
                if not sz_rows:
                    continue
                phr_sz  = to_float(sz_rows[0]["partial_hit_rate"])
                phr_lfu = base_idx.get((mode, "LFU", cs), 0.0)
                phr_lru = base_idx.get((mode, "LRU", cs), 0.0)
                losses.append((phr_sz - phr_lfu) * 100)
                if phr_sz > phr_lru:
                    wins_vs_lru += 1

        if not losses:
            continue
        max_loss  = min(losses)   # pior caso (mais negativo)
        mean_loss = np.mean(losses)
        alpha_stats.append((alpha, max_loss, mean_loss, wins_vs_lru))

    # Ordena por max_loss decrescente (menor perda no pior caso)
    alpha_stats.sort(key=lambda x: -x[1])

    for alpha, max_loss, mean_loss, wins in alpha_stats:
        marker = " ← RECOMENDADO" if alpha == alpha_stats[0][0] else ""
        print(f"   {alpha:>8.1f}  {max_loss:>+12.2f}pp  {mean_loss:>+13.2f}pp  "
              f"{wins:>14d}{marker}")

    best_alpha_global = alpha_stats[0][0]
    print(f"\n   → Melhor alpha global: {best_alpha_global}")

    # ── 4. Onde fica SizeLRU? ───────────────────────────────────────
    print("\n4. VEREDICTO: ONDE USAR SizeLRU?")

    # Regimes por alpha=best_global e alpha=5
    for test_alpha in [best_alpha_global, 5.0]:
        print(f"\n   Com alpha={test_alpha}:")
        better_than_lru = 0
        better_than_lfu = 0
        total = 0
        for mode in modes:
            for cs in cache_sizes:
                sz = [r for r in sizelru
                      if r["mode"] == mode
                      and int(r["cache_max_pages"]) == cs
                      and abs(to_float(r["alpha"]) - test_alpha) < 1e-9]
                if not sz:
                    continue
                phr_sz  = to_float(sz[0]["partial_hit_rate"])
                phr_lru = base_idx.get((mode, "LRU", cs), 0.0)
                phr_lfu = base_idx.get((mode, "LFU", cs), 0.0)
                total += 1
                if phr_sz > phr_lru: better_than_lru += 1
                if phr_sz > phr_lfu: better_than_lfu += 1

        print(f"     supera LRU em {better_than_lru}/{total} regimes")
        print(f"     supera LFU em {better_than_lfu}/{total} regimes")

    # ── 5. Salva CSV ────────────────────────────────────────────────
    out_csv = str(out_dir / "best_alpha_per_regime.csv")
    keys = list(best_alpha_table[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(best_alpha_table)
    print(f"\n→ {out_csv}")

    # ── 6. LaTeX ────────────────────────────────────────────────────
    latex = out_dir / "alpha_table.tex"
    with open(latex, "w") as f:
        f.write("\\begin{tabular}{llrrrrrr}\n\\toprule\n")
        f.write("Mode & Cache & Best $\\alpha$ & PHR & vs LRU & vs LFU \\\\\n")
        f.write("\\midrule\n")
        for r in best_alpha_table:
            f.write(f"{r['mode']} & {r['cache_max_pages']} & "
                    f"{r['best_alpha']:.0f} & {r['phr_best']:.3f} & "
                    f"{r['vs_lru_pp']:+.1f}pp & {r['vs_lfu_pp']:+.1f}pp \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"→ {latex}")


if __name__ == "__main__":
    main()
