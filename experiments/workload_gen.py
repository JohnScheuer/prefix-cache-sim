#!/usr/bin/env python3
"""
Workload generator para prefix-cache-sim.

Classes de request:
  shared_gN   — prefix compartilhado (grupo N) + sufixo único
  repeat_gN   — prompt IDÊNTICO ao primeiro request do grupo N  (full hit)
  unique      — prompt completamente único (miss)
"""
import argparse
import csv
import numpy as np
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-requests",          type=int,   default=500)
    parser.add_argument("--arrival-rate",         type=float, default=0.5)
    parser.add_argument("--prompt-mean",          type=int,   default=256)
    parser.add_argument("--prompt-std",           type=int,   default=64)
    parser.add_argument("--gen-mean",             type=int,   default=128)
    parser.add_argument("--gen-std",              type=int,   default=32)
    parser.add_argument("--prefix-length",        type=int,   default=128)
    parser.add_argument("--n-prefix-groups",      type=int,   default=5)
    parser.add_argument("--shared-prefix-ratio",  type=float, default=0.6,
                        help="Fração de requests com prefix compartilhado (parcial)")
    parser.add_argument("--repeat-ratio",         type=float, default=0.15,
                        help="Fração de requests com prompt IDÊNTICO (full hit)")
    parser.add_argument("--skew",                 type=float, default=0.8)
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument("--out",                  type=str,   default="experiments/trace.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Inter-arrival (Poisson)
    inter = rng.exponential(1.0 / max(args.arrival_rate, 1e-9), args.n_requests)
    arrivals = np.cumsum(inter).astype(int)

    # Prompt/gen lengths
    prompts = np.clip(
        rng.normal(args.prompt_mean, args.prompt_std, args.n_requests).astype(int),
        args.prefix_length + 1, 2048)
    gens = np.clip(
        rng.normal(args.gen_mean, args.gen_std, args.n_requests).astype(int),
        1, 1024)

    # Zipf weights para grupos
    if args.skew > 0 and args.n_prefix_groups > 1:
        ranks = np.arange(1, args.n_prefix_groups + 1, dtype=float)
        w = 1.0 / (ranks ** args.skew)
        w /= w.sum()
    else:
        w = np.ones(args.n_prefix_groups) / args.n_prefix_groups

    # Prompts canônicos por grupo (para repeat)
    # Cada grupo tem um prompt fixo de tamanho prompt_mean
    canonical_prompts = []
    for g in range(args.n_prefix_groups):
        p_len = args.prompt_mean
        tokens = [10000 + g * 1000 + t for t in range(p_len)]
        canonical_prompts.append(tokens)

    rows = []
    counts = {"shared": 0, "repeat": 0, "unique": 0}

    for i in range(args.n_requests):
        r = rng.random()

        if r < args.repeat_ratio:
            # Full-hit candidate: prompt idêntico ao canônico do grupo
            g = int(rng.choice(args.n_prefix_groups, p=w))
            cls = f"repeat_g{g}"
            prompt_count = args.prompt_mean  # tamanho fixo = canônico
            counts["repeat"] += 1

        elif r < args.repeat_ratio + args.shared_prefix_ratio:
            # Partial-hit: prefix compartilhado + sufixo único
            g = int(rng.choice(args.n_prefix_groups, p=w))
            cls = f"shared_g{g}"
            prompt_count = int(prompts[i])
            counts["shared"] += 1

        else:
            # Miss: único
            cls = "unique"
            prompt_count = int(prompts[i])
            counts["unique"] += 1

        rows.append({
            "arrival_tick": int(arrivals[i]),
            "prompt_tokens": prompt_count,
            "gen_tokens":    int(gens[i]),
            "cls":           cls,
        })

    with open(args.out, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=["arrival_tick","prompt_tokens","gen_tokens","cls"])
        w_csv.writeheader()
        w_csv.writerows(rows)

    total = args.n_requests
    print(f"Generated {total} requests → {args.out}")
    print(f"  repeat  (full-hit candidates): {counts['repeat']:4d} ({100*counts['repeat']/total:.1f}%)")
    print(f"  shared  (partial-hit):         {counts['shared']:4d} ({100*counts['shared']/total:.1f}%)")
    print(f"  unique  (miss):                {counts['unique']:4d} ({100*counts['unique']/total:.1f}%)")
    print(f"  prefix_length={args.prefix_length}, groups={args.n_prefix_groups}, skew={args.skew}")


if __name__ == "__main__":
    main()
