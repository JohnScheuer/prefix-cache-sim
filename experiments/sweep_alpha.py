#!/usr/bin/env python3
"""
Sweep de alpha do SizeLRU.

Varre alpha em escala log e compara com LRU e LFU como baseline.
Testa nos dois modos (multi e single) e em 3 cache sizes (pequeno/médio/grande).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path


def parse_summary(path):
    result = {}
    with open(path) as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                result[row[0]] = row[1]
    return result


def run_one(binary, trace, out_prefix, policy, cache_size,
            total_pages, max_ticks, prefix_length, n_groups,
            user_msg_tokens, alpha=100.0, timeout=120):
    cmd = [
        binary,
        "--trace",           trace,
        "--out",             out_prefix,
        "--strategy",        policy,
        "--cache-max-pages", str(cache_size),
        "--total-pages",     str(total_pages),
        "--prefix-length",   str(prefix_length),
        "--n-prefix-groups", str(n_groups),
        "--user-msg-tokens", str(user_msg_tokens),
        "--max-ticks",       str(max_ticks),
        "--size-lru-alpha",  str(alpha),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary",          default="build/prefix_cache_sim")
    parser.add_argument("--trace-multi",     default="experiments/trace_multi.csv")
    parser.add_argument("--trace-single",    default="experiments/trace_single.csv")
    parser.add_argument("--alphas",          nargs="+", type=float,
                        default=[0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500])
    parser.add_argument("--cache-sizes",     nargs="+", type=int,
                        default=[64, 256, 2000])
    parser.add_argument("--total-pages",     type=int, default=4096)
    parser.add_argument("--prefix-length",   type=int, default=128)
    parser.add_argument("--n-prefix-groups", type=int, default=5)
    parser.add_argument("--user-msg-tokens", type=int, default=32)
    parser.add_argument("--max-ticks",       type=int, default=50000)
    parser.add_argument("--out-dir",         default="results/sweep_alpha")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [("multi", args.trace_multi), ("single", args.trace_single)]
    # Baselines: LRU e LFU (alpha não importa para eles)
    baselines = [("LRU", None), ("LFU", None)]

    all_results = []

    # ── Baselines ──────────────────────────────────────────
    print("=== Baselines (LRU, LFU) ===")
    for (mode, trace) in modes:
        for (pol, _) in baselines:
            for cs in args.cache_sizes:
                tag = f"{mode}_{pol}_c{cs}"
                out = str(out_dir / tag)
                print(f"  [{tag:28s}] ", end="", flush=True)

                ok = run_one(args.binary, trace, out, pol, cs,
                             args.total_pages, args.max_ticks,
                             args.prefix_length, args.n_prefix_groups,
                             args.user_msg_tokens)
                if not ok:
                    print("FAIL"); continue

                try:
                    s = parse_summary(out + "_summary.csv")
                    s["mode"] = mode; s["policy"] = pol
                    s["alpha"] = "baseline"; s["cache_max_pages"] = str(cs)
                    all_results.append(s)
                    phr = float(s.get("partial_hit_rate", 0))
                    print(f"partial={phr:.3f}")
                except Exception as e:
                    print(f"ERR: {e}")

    # ── SizeLRU alpha sweep ────────────────────────────────
    print("\n=== SizeLRU alpha sweep ===")
    for (mode, trace) in modes:
        for cs in args.cache_sizes:
            for alpha in args.alphas:
                tag = f"{mode}_SizeLRU_a{alpha}_c{cs}"
                out = str(out_dir / tag)
                print(f"  [{tag:32s}] ", end="", flush=True)

                ok = run_one(args.binary, trace, out, "SizeLRU", cs,
                             args.total_pages, args.max_ticks,
                             args.prefix_length, args.n_prefix_groups,
                             args.user_msg_tokens, alpha=alpha)
                if not ok:
                    print("FAIL"); continue

                try:
                    s = parse_summary(out + "_summary.csv")
                    s["mode"] = mode; s["policy"] = "SizeLRU"
                    s["alpha"] = str(alpha); s["cache_max_pages"] = str(cs)
                    all_results.append(s)
                    phr = float(s.get("partial_hit_rate", 0))
                    print(f"partial={phr:.3f}")
                except Exception as e:
                    print(f"ERR: {e}")

    if not all_results:
        print("No results!"); sys.exit(1)

    out_csv = str(out_dir / "sweep_alpha_results.csv")
    keys = list(all_results[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n→ {out_csv}  ({len(all_results)} runs)")


if __name__ == "__main__":
    main()
