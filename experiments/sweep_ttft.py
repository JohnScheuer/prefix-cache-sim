#!/usr/bin/env python3
"""
Sweep para F5: TTFT por classe de request.

Roda cenários fixos e coleta latencies.csv de cada.
Foca em comparar LRU vs LFU nos dois modos, cache médio.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, r.stderr
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="build/prefix_cache_sim")
    parser.add_argument("--trace-multi", default="experiments/trace_multi.csv")
    parser.add_argument("--trace-single", default="experiments/trace_single.csv")
    parser.add_argument("--cache-size", type=int, default=256)
    parser.add_argument("--total-pages", type=int, default=4096)
    parser.add_argument("--max-ticks", type=int, default=80000)
    parser.add_argument("--out-dir", default="results/sweep_ttft")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6 runs: 2 modes × 3 policies (LRU, LFU, no-cache via cache=1)
    configs = [
        # (mode, trace, policy, cache_pages, tag)
        ("multi",  args.trace_multi,  "LFU", args.cache_size, "multi_LFU"),
        ("multi",  args.trace_multi,  "LRU", args.cache_size, "multi_LRU"),
        ("multi",  args.trace_multi,  "LRU", 1,               "multi_nocache"),
        ("single", args.trace_single, "LFU", args.cache_size, "single_LFU"),
        ("single", args.trace_single, "LRU", args.cache_size, "single_LRU"),
        ("single", args.trace_single, "LRU", 1,               "single_nocache"),
    ]

    for mode, trace, policy, cache, tag in configs:
        out_prefix = str(out_dir / tag)
        print(f"  [{tag:20s}] ", end="", flush=True)

        cmd = [
            args.binary,
            "--trace", trace,
            "--out", out_prefix,
            "--strategy", policy,
            "--cache-max-pages", str(cache),
            "--total-pages", str(args.total_pages),
            "--max-ticks", str(args.max_ticks),
            "--prefix-length", "128",
            "--n-prefix-groups", "5",
            "--user-msg-tokens", "32",
        ]

        ok, err = run(cmd)
        if not ok:
            print(f"FAIL: {err[:120]}")
            continue

        # Read summary
        summary_path = out_prefix + "_summary.csv"
        with open(summary_path) as f:
            for line in f:
                if line.startswith("partial_hit_rate,"):
                    phr = float(line.split(",")[1])
                elif line.startswith("prefill_saved_s,"):
                    sav = float(line.split(",")[1]) * 1000
                    break
        print(f"partial={phr:.3f}  prefill_saved={sav:.1f}ms")

    print(f"\nAll latencies files → {out_dir}/*_latencies.csv")


if __name__ == "__main__":
    main()
