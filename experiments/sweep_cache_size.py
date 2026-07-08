#!/usr/bin/env python3
"""
Sweep: eviction_policy × cache_max_pages.
Cache sizes escolhidos para cobrir de 3% a 100%+ do workload.
"""
import argparse
import csv
import itertools
import subprocess
import sys
from pathlib import Path


def parse_summary(path: str) -> dict:
    result = {}
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                result[row[0]] = row[1]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary",          default="build/prefix_cache_sim")
    parser.add_argument("--trace",           default="experiments/trace.csv")
    parser.add_argument("--policies",        nargs="+",
                        default=["LRU", "LFU", "FIFO", "SizeLRU"])
    parser.add_argument("--cache-sizes",     nargs="+", type=int,
                        default=[40, 80, 160, 320, 640, 1280, 1600])
    parser.add_argument("--total-pages",     type=int, default=2048)
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--prefix-length",   type=int, default=128)
    parser.add_argument("--n-prefix-groups", type=int, default=5)
    parser.add_argument("--shared-ratio",    type=float, default=0.7)
    parser.add_argument("--max-ticks",       type=int, default=10000)
    parser.add_argument("--out-dir",         default="results/sweep")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(args.policies, args.cache_sizes))
    print(f"Running {len(combos)} configurations "
          f"({len(args.policies)} policies × {len(args.cache_sizes)} cache sizes)...")

    all_results = []

    for policy, cache_size in combos:
        tag        = f"{policy}_c{cache_size}"
        out_prefix = str(out_dir / tag)

        cmd = [
            args.binary,
            "--trace",           args.trace,
            "--out",             out_prefix,
            "--strategy",        policy,
            "--cache-max-pages", str(cache_size),
            "--total-pages",     str(args.total_pages),
            "--tokens-per-page", str(args.tokens_per_page),
            "--prefix-length",   str(args.prefix_length),
            "--n-prefix-groups", str(args.n_prefix_groups),
            "--shared-ratio",    str(args.shared_ratio),
            "--max-ticks",       str(args.max_ticks),
        ]

        print(f"  [{tag:20s}] ", end="", flush=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                print(f"FAIL  stderr: {r.stderr[:120]}")
                continue
        except subprocess.TimeoutExpired:
            print("TIMEOUT")
            continue

        try:
            summary = parse_summary(out_prefix + "_summary.csv")
            summary["policy"]         = policy
            summary["cache_max_pages"] = str(cache_size)
            all_results.append(summary)

            hr  = float(summary.get("hit_rate", 0))
            phr = float(summary.get("partial_hit_rate", 0))
            ev  = int(summary.get("evictions", 0))
            util= float(summary.get("memory_utilization", 0))
            print(f"hit={hr:.3f}  partial={phr:.3f}  evict={ev:4d}  util={util:.2f}")
        except Exception as e:
            print(f"PARSE ERROR: {e}")

    if not all_results:
        print("No successful runs!")
        sys.exit(1)

    combined = str(out_dir / "sweep_results.csv")
    keys = list(all_results[0].keys())
    with open(combined, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in all_results:
            writer.writerow(row)

    print(f"\nSweep results → {combined}  ({len(all_results)} runs)")


if __name__ == "__main__":
    main()
