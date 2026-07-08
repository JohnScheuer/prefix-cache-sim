#!/usr/bin/env python3
"""
Sweep de n_groups:
  - gera workloads para diferentes números de prefix groups
  - roda simulator para múltiplos cache sizes e políticas
  - compara single-turn vs multi-turn

Default:
  modes   = single, multi
  policy  = LRU, LFU
  cache   = 128, 256, 512
  groups  = 1, 2, 5, 10, 20, 40, 80

Total default: 2 × 2 × 3 × 7 = 84 runs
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
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0] != "metric":
                result[row[0]] = row[1]
    return result


def run_cmd(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return False, "", "TIMEOUT"


def gen_trace(mode, n_groups, out_path, args):
    if mode == "single":
        cmd = [
            "python3", "experiments/workload_gen.py",
            "--mode", "single",
            "--n-requests", str(args.n_requests_single),
            "--shared-prefix-ratio", str(args.shared_prefix_ratio),
            "--repeat-ratio", str(args.repeat_ratio),
            "--prompt-mean", str(args.prompt_mean),
            "--prompt-std", str(args.prompt_std),
            "--gen-mean", str(args.gen_mean_single),
            "--gen-std", str(args.gen_std_single),
            "--prefix-length", str(args.prefix_length),
            "--n-prefix-groups", str(n_groups),
            "--skew", str(args.skew),
            "--seed", str(args.seed),
            "--out", str(out_path),
        ]
    else:
        cmd = [
            "python3", "experiments/workload_gen.py",
            "--mode", "multi",
            "--n-sessions", str(args.n_sessions_multi),
            "--turns-per-session", str(args.turns_per_session),
            "--max-turns", str(args.max_turns),
            "--arrival-rate", str(args.arrival_rate_multi),
            "--prefix-length", str(args.prefix_length),
            "--n-prefix-groups", str(n_groups),
            "--user-msg-tokens", str(args.user_msg_tokens),
            "--gen-mean", str(args.gen_mean_multi),
            "--gen-std", str(args.gen_std_multi),
            "--think-time", str(args.think_time),
            "--skew", str(args.skew),
            "--seed", str(args.seed),
            "--out", str(out_path),
        ]
    return run_cmd(cmd, timeout=120)


def run_sim(binary, trace, out_prefix, mode, policy, cache_size, n_groups, args):
    cmd = [
        binary,
        "--trace", str(trace),
        "--out", str(out_prefix),
        "--strategy", policy,
        "--cache-max-pages", str(cache_size),
        "--total-pages", str(args.total_pages),
        "--tokens-per-page", str(args.tokens_per_page),
        "--max-ticks", str(args.max_ticks),
        "--prefix-length", str(args.prefix_length),
        "--n-prefix-groups", str(n_groups),
        "--user-msg-tokens", str(args.user_msg_tokens),
        "--tick-us", str(args.tick_us),
        "--gpu-tflops", str(args.gpu_tflops),
        "--flops-per-token", str(args.flops_per_token),
    ]
    return run_cmd(cmd, timeout=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="build/prefix_cache_sim")
    parser.add_argument("--policies", nargs="+", default=["LRU", "LFU"])
    parser.add_argument("--cache-sizes", nargs="+", type=int,
                        default=[128, 256, 512])
    parser.add_argument("--n-groups-values", nargs="+", type=int,
                        default=[1, 2, 5, 10, 20, 40, 80])

    # Common sim params
    parser.add_argument("--total-pages", type=int, default=4096)
    parser.add_argument("--tokens-per-page", type=int, default=16)
    parser.add_argument("--prefix-length", type=int, default=128)
    parser.add_argument("--user-msg-tokens", type=int, default=32)
    parser.add_argument("--max-ticks", type=int, default=80000)
    parser.add_argument("--tick-us", type=int, default=100)
    parser.add_argument("--gpu-tflops", type=float, default=312.0)
    parser.add_argument("--flops-per-token", type=float, default=2e6)

    # Workload shape
    parser.add_argument("--skew", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)

    # Single-turn workload params
    parser.add_argument("--n-requests-single", type=int, default=1000)
    parser.add_argument("--shared-prefix-ratio", type=float, default=0.55)
    parser.add_argument("--repeat-ratio", type=float, default=0.15)
    parser.add_argument("--prompt-mean", type=int, default=256)
    parser.add_argument("--prompt-std", type=int, default=64)
    parser.add_argument("--gen-mean-single", type=int, default=64)
    parser.add_argument("--gen-std-single", type=int, default=16)

    # Multi-turn workload params
    parser.add_argument("--n-sessions-multi", type=int, default=150)
    parser.add_argument("--turns-per-session", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--arrival-rate-multi", type=float, default=0.5)
    parser.add_argument("--gen-mean-multi", type=int, default=64)
    parser.add_argument("--gen-std-multi", type=int, default=16)
    parser.add_argument("--think-time", type=int, default=50)

    parser.add_argument("--out-dir", default="results/sweep_groups")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    modes = ["single", "multi"]
    combos = list(itertools.product(modes, args.n_groups_values,
                                    args.policies, args.cache_sizes))

    print(f"Generating traces for n_groups={args.n_groups_values} ...")
    trace_paths = {}

    for mode in modes:
        for n_groups in args.n_groups_values:
            trace_path = trace_dir / f"{mode}_g{n_groups}.csv"
            print(f"  [trace {mode:6s} g={n_groups:>3}] ", end="", flush=True)
            ok, out, err = gen_trace(mode, n_groups, trace_path, args)
            if not ok:
                print("FAIL")
                print(err[:300])
                sys.exit(1)
            trace_paths[(mode, n_groups)] = trace_path
            print("OK")

    print(f"\nRunning {len(combos)} simulations...")
    for mode, n_groups, policy, cache_size in combos:
        tag = f"{mode}_{policy}_g{n_groups}_c{cache_size}"
        out_prefix = out_dir / tag
        trace = trace_paths[(mode, n_groups)]

        print(f"  [{tag:28s}] ", end="", flush=True)
        ok, out, err = run_sim(args.binary, trace, out_prefix,
                               mode, policy, cache_size, n_groups, args)
        if not ok:
            print("FAIL")
            print(err[:300])
            continue

        try:
            s = parse_summary(str(out_prefix) + "_summary.csv")
            s["mode"] = mode
            s["policy"] = policy
            s["n_groups"] = str(n_groups)
            s["cache_max_pages"] = str(cache_size)
            s["skew"] = str(args.skew)
            rows.append(s)

            phr = float(s.get("partial_hit_rate", 0))
            hr  = float(s.get("hit_rate", 0))
            ev  = int(float(s.get("evictions", 0)))
            print(f"hit={hr:.3f} partial={phr:.3f} evict={ev:4d}")
        except Exception as e:
            print(f"PARSE ERROR: {e}")

    if not rows:
        print("No successful runs.")
        sys.exit(1)

    out_csv = out_dir / "sweep_groups_results.csv"
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n→ {out_csv}  ({len(rows)} runs)")


if __name__ == "__main__":
    main()
