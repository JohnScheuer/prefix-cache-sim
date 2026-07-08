#!/usr/bin/env python3
"""
Workload generator para prefix-cache-sim.

Dois modos:
  single-turn: requests independentes com prefixes compartilhados (v1)
  multi-turn:  sessões conversacionais onde cada turn estende o histórico

Formato do CSV:
  arrival_tick,prompt_tokens,gen_tokens,cls,session_id,turn

multi-turn model:
  - N sessões, cada uma com T turns
  - Turn k do session s tem prompt = system + user_1 + assistant_1 + ... + user_k
  - Tokens acumulam: o turn 3 contém todos os tokens dos turns 1 e 2
  - O simulador constrói os token_ids a partir de session_id + turn
"""
import argparse
import csv
import numpy as np
from pathlib import Path


def gen_single_turn(args, rng):
    """Gera requests single-turn (v1)."""
    inter = rng.exponential(1.0 / max(args.arrival_rate, 1e-9), args.n_requests)
    arrivals = np.cumsum(inter).astype(int)

    prompts = np.clip(
        rng.normal(args.prompt_mean, args.prompt_std, args.n_requests).astype(int),
        args.prefix_length + 1, 2048)
    gens = np.clip(
        rng.normal(args.gen_mean, args.gen_std, args.n_requests).astype(int), 1, 1024)

    if args.skew > 0 and args.n_prefix_groups > 1:
        ranks = np.arange(1, args.n_prefix_groups + 1, dtype=float)
        w = 1.0 / (ranks ** args.skew); w /= w.sum()
    else:
        w = np.ones(args.n_prefix_groups) / args.n_prefix_groups

    rows = []
    counts = {"shared": 0, "repeat": 0, "unique": 0}

    for i in range(args.n_requests):
        r = rng.random()
        if r < args.repeat_ratio:
            g = int(rng.choice(args.n_prefix_groups, p=w))
            cls = f"repeat_g{g}"
            prompt_count = args.prompt_mean
            counts["repeat"] += 1
        elif r < args.repeat_ratio + args.shared_prefix_ratio:
            g = int(rng.choice(args.n_prefix_groups, p=w))
            cls = f"shared_g{g}"
            prompt_count = int(prompts[i])
            counts["shared"] += 1
        else:
            cls = "unique"
            prompt_count = int(prompts[i])
            counts["unique"] += 1

        rows.append({
            "arrival_tick": int(arrivals[i]),
            "prompt_tokens": prompt_count,
            "gen_tokens": int(gens[i]),
            "cls": cls,
            "session_id": -1,
            "turn": 0,
        })

    return rows, counts


def gen_multi_turn(args, rng):
    """
    Gera sessões multi-turn.

    Cada sessão:
      - system_prompt: tokens compartilhados entre sessões do mesmo grupo
      - turns: user_msg + assistant_response acumulativos
      - Turn k inclui todo o histórico de turns 1..k-1

    Token budget por turn:
      system_prompt (fixo) + sum(user_i + assistant_i for i in 1..k-1) + user_k
    """
    n_sessions     = args.n_sessions
    turns_mean     = args.turns_per_session
    turns_std      = max(1, args.turns_per_session // 3)
    system_len     = args.prefix_length       # system prompt = shared prefix
    user_msg_mean  = args.user_msg_tokens
    user_msg_std   = max(1, user_msg_mean // 3)
    asst_msg_mean  = args.gen_mean
    asst_msg_std   = max(1, args.gen_std)
    n_groups       = args.n_prefix_groups

    # Arrival model: sessions start at Poisson intervals,
    # turns within a session have think-time gaps
    session_gap   = 1.0 / max(args.arrival_rate, 1e-9)  # ticks between sessions
    think_time    = args.think_time  # ticks between turns in same session

    # Zipf for group assignment
    if args.skew > 0 and n_groups > 1:
        ranks = np.arange(1, n_groups + 1, dtype=float)
        w = 1.0 / (ranks ** args.skew); w /= w.sum()
    else:
        w = np.ones(n_groups) / n_groups

    rows = []
    counts = {"multi_turn": 0, "unique": 0}

    tick = 0
    for s in range(n_sessions):
        # Session parameters
        n_turns = max(1, int(rng.normal(turns_mean, turns_std)))
        n_turns = min(n_turns, args.max_turns)
        group = int(rng.choice(n_groups, p=w))

        # Pre-generate user/assistant message lengths for this session
        user_lens = np.clip(
            rng.normal(user_msg_mean, user_msg_std, n_turns).astype(int),
            8, 512)
        asst_lens = np.clip(
            rng.normal(asst_msg_mean, asst_msg_std, n_turns).astype(int),
            4, 512)

        # Cumulative prompt length: system + history + current_user
        # history = sum of (user_i + assistant_i) for all previous turns
        cumulative_history = system_len  # start with system prompt

        for t in range(n_turns):
            prompt_len = cumulative_history + int(user_lens[t])

            rows.append({
                "arrival_tick": tick,
                "prompt_tokens": prompt_len,
                "gen_tokens": int(asst_lens[t]),
                "cls": f"multi_s{s}_g{group}",
                "session_id": s,
                "turn": t,
            })
            counts["multi_turn"] += 1

            # After this turn, add user + assistant to history
            cumulative_history += int(user_lens[t]) + int(asst_lens[t])

            # Think time before next turn
            tick += max(1, int(rng.exponential(think_time)))

        # Gap before next session
        tick += max(1, int(rng.exponential(session_gap)))

    return rows, counts


def main():
    parser = argparse.ArgumentParser()
    # Mode
    parser.add_argument("--mode", choices=["single", "multi", "mixed"],
                        default="multi",
                        help="Workload mode")
    # Common
    parser.add_argument("--n-requests",          type=int,   default=500,
                        help="Total requests (single-turn mode)")
    parser.add_argument("--arrival-rate",         type=float, default=0.5)
    parser.add_argument("--prompt-mean",          type=int,   default=256)
    parser.add_argument("--prompt-std",           type=int,   default=64)
    parser.add_argument("--gen-mean",             type=int,   default=64)
    parser.add_argument("--gen-std",              type=int,   default=16)
    parser.add_argument("--prefix-length",        type=int,   default=128)
    parser.add_argument("--n-prefix-groups",      type=int,   default=5)
    parser.add_argument("--skew",                 type=float, default=0.8)
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument("--out",                  type=str,   default="experiments/trace.csv")
    # Single-turn specific
    parser.add_argument("--shared-prefix-ratio",  type=float, default=0.55)
    parser.add_argument("--repeat-ratio",         type=float, default=0.15)
    # Multi-turn specific
    parser.add_argument("--n-sessions",           type=int,   default=60)
    parser.add_argument("--turns-per-session",    type=int,   default=5)
    parser.add_argument("--max-turns",            type=int,   default=10)
    parser.add_argument("--user-msg-tokens",      type=int,   default=32)
    parser.add_argument("--think-time",           type=int,   default=50,
                        help="Mean ticks between turns in a session")
    # Mixed mode
    parser.add_argument("--multi-fraction",       type=float, default=0.7,
                        help="Fraction multi-turn (mixed mode)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "single":
        rows, counts = gen_single_turn(args, rng)
    elif args.mode == "multi":
        rows, counts = gen_multi_turn(args, rng)
    else:  # mixed
        # Multi-turn portion
        multi_sessions = int(args.n_sessions * args.multi_fraction)
        args_multi = argparse.Namespace(**vars(args))
        args_multi.n_sessions = multi_sessions
        multi_rows, multi_counts = gen_multi_turn(args_multi, rng)

        # Single-turn portion
        n_single = max(1, args.n_requests - len(multi_rows))
        args_single = argparse.Namespace(**vars(args))
        args_single.n_requests = n_single
        single_rows, single_counts = gen_single_turn(args_single, rng)

        # Merge and sort by arrival_tick
        rows = multi_rows + single_rows
        rows.sort(key=lambda r: r["arrival_tick"])
        counts = {**multi_counts, **single_counts}

    # Sort by arrival
    rows.sort(key=lambda r: r["arrival_tick"])

    # Write
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f,
            fieldnames=["arrival_tick","prompt_tokens","gen_tokens",
                        "cls","session_id","turn"])
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    print(f"Generated {total} requests → {args.out}  (mode={args.mode})")
    for k, v in counts.items():
        print(f"  {k:15s}: {v:4d}  ({100*v/total:.1f}%)")

    # Stats
    prompt_lens = [r["prompt_tokens"] for r in rows]
    gen_lens    = [r["gen_tokens"]    for r in rows]
    sessions    = set(r["session_id"] for r in rows if r["session_id"] >= 0)
    max_turn    = max(r["turn"] for r in rows)
    print(f"  prompt range: {min(prompt_lens)}–{max(prompt_lens)} (μ={np.mean(prompt_lens):.0f})")
    print(f"  gen range:    {min(gen_lens)}–{max(gen_lens)} (μ={np.mean(gen_lens):.0f})")
    if sessions:
        turns_per = [sum(1 for r in rows if r["session_id"]==s) for s in sessions]
        print(f"  sessions: {len(sessions)}, turns/session: {min(turns_per)}–{max(turns_per)} (μ={np.mean(turns_per):.1f})")
    print(f"  max turn index: {max_turn}")


if __name__ == "__main__":
    main()
