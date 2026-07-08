#!/usr/bin/env python3
"""
Sweep multi-turn: compara políticas × cache sizes × workload mode.
Gera um CSV combinado com coluna 'mode' para comparação direta.
"""
import argparse
import csv
import itertools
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
            total_pages, tokens_per_page, prefix_length,
            n_groups, max_ticks, user_msg_tokens, timeout=120):
    cmd = [
        binary,
        "--trace",           trace,
        "--out",             out_prefix,
        "--strategy",        policy,
        "--cache-max-pages", str(cache_size),
        "--total-pages",     str(total_pages),
        "--tokens-per-page", str(tokens_per_page),
        "--prefix-length",   str(prefix_length),
        "--n-prefix-groups", str(n_groups),
        "--user-msg-tokens", str(user_msg_tokens),
        "--max-ticks",       str(max_ticks),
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
    parser.add_argument("--policies",        nargs="+",
                        default=["LRU", "LFU", "FIFO", "SizeLRU"])
    parser.add_argument("--cache-sizes",     nargs="+", type=int,
                        default=[64, 128, 256, 512, 1024, 2000])
    parser.add_argument("--total-pages",     type=int, default=4096)
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--prefix-length",   type=int, default=128)
    parser.add_argument("--n-prefix-groups", type=int, default=5)
    parser.add_argument("--user-msg-tokens", type=int, default=32)
    parser.add_argument("--max-ticks",       type=int, default=50000)
    parser.add_argument("--out-dir",         default="results/sweep_multi")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [
        ("multi",  args.trace_multi),
        ("single", args.trace_single),
    ]

    all_results = []
    combos = list(itertools.product(modes, args.policies, args.cache_sizes))
    print(f"Running {len(combos)} configurations...")

    for (mode, trace), policy, cache_size in combos:
        tag        = f"{mode}_{policy}_c{cache_size}"
        out_prefix = str(out_dir / tag)

        print(f"  [{tag:28s}] ", end="", flush=True)

        ok = run_one(args.binary, trace, out_prefix, policy, cache_size,
                     args.total_pages, args.tokens_per_page,
                     args.prefix_length, args.n_prefix_groups,
                     args.max_ticks, args.user_msg_tokens)

        if not ok:
            print("FAIL")
            continue

        try:
            s = parse_summary(out_prefix + "_summary.csv")
            s["mode"]           = mode
            s["policy"]         = policy
            s["cache_max_pages"] = str(cache_size)
            all_results.append(s)

            hr  = float(s.get("hit_rate", 0))
            phr = float(s.get("partial_hit_rate", 0))
            sav = float(s.get("prefill_saved_s", 0)) * 1000
            ev  = int(s.get("evictions", 0))
            print(f"hit={hr:.3f}  partial={phr:.3f}  "
                  f"saved={sav:.1f}ms  evict={ev:4d}")
        except Exception as e:
            print(f"PARSE ERROR: {e}")

    if not all_results:
        print("No results!")
        sys.exit(1)

    out_csv = str(out_dir / "sweep_multi_results.csv")
    keys = list(all_results[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n→ {out_csv}  ({len(all_results)} runs)")


if __name__ == "__main__":
    main()
