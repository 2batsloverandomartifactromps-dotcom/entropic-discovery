"""CLI Runner for Phase 3 Autonomous Research Harness Experiments (Experiments A, B, C, and D).

Supports all three frontier reasoning agent platforms:
- `neon`  -> Gemini 4 Neon (`agy --model gemini-4-neon-low`)
- `opus`  -> Claude Opus 5.5 (`claude -p --model opus --effort low`)
- `astra` -> GPT 6.3 Astra (`codex exec -m gpt-6.3-astra -c model_reasoning_effort="low"`)

Balanced Cross-Family Adversarial Pairing (for `A4_cross_family_adversary` and `D4_omega_cross_family_harness`):
- `neon`  builder  <-- falsified by `astra` adversary
- `opus`  builder  <-- falsified by `neon`  adversary
- `astra` builder  <-- falsified by `opus`  adversary
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entropic_exp.harness import prune_and_load_completed_chains
from entropic_exp.metrics import MemoryCollapseEmbedder
from entropic_exp.providers import (
    ClaudeOpusProvider,
    CodexAstraProvider,
    GeminiNeonProvider,
    LLMBackend,
    QuotaCapReachedError,
    query_agy_gemini_used_pct,
    query_codex_used_pct,
)
from entropic_exp.research_harness import (
    EXP_A_ARMS,
    EXP_B_ARMS,
    EXP_C_ARMS,
    EXP_D_ARMS,
    run_control_harness_trajectory,
    run_exp_a_trajectory,
    run_exp_d_trajectory,
)


CROSS_FAMILY_ADVERSARY_MAP = {
    "neon": "astra",
    "opus": "neon",
    "astra": "opus",
}


def make_frontier_provider(key: str, max_concurrency: int, max_quota_delta: float) -> Any:
    if key == "neon":
        return GeminiNeonProvider(
            model_id="gemini-4-neon-low",
            start_used_pct=query_agy_gemini_used_pct(),
            max_delta_pct=max_quota_delta,
            max_concurrency=max_concurrency,
        )
    if key == "opus":
        return ClaudeOpusProvider(
            model_id="opus",
            effort="low",
            start_used_pct=None,
            max_delta_pct=max_quota_delta,
            max_concurrency=max_concurrency,
        )
    if key == "astra":
        return CodexAstraProvider(
            model_id="gpt-6.3-astra",
            effort="low",
            start_used_pct=query_codex_used_pct(),
            max_delta_pct=max_quota_delta,
            max_concurrency=max_concurrency,
        )
    raise ValueError(f"Unknown frontier key '{key}'")


async def async_main(args: argparse.Namespace) -> None:
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    builder = make_frontier_provider(args.builder, args.api_concurrency, args.max_quota_delta)
    adv_key = CROSS_FAMILY_ADVERSARY_MAP[args.builder]
    need_adversary = args.exp in ("A", "D")
    adversary: LLMBackend | None = (
        make_frontier_provider(adv_key, max(2, args.api_concurrency // 2), args.max_quota_delta)
        if need_adversary
        else None
    )

    if args.exp == "A":
        arms = EXP_A_ARMS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
        turns = args.turns or 20
        compact_k = args.compact_k or 5
    elif args.exp == "B":
        arms = EXP_B_ARMS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
        turns = args.turns or 24
        compact_k = args.compact_k or 4
    elif args.exp == "C":
        arms = EXP_C_ARMS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
        turns = args.turns or 32
        compact_k = args.compact_k or 4
    elif args.exp == "D":
        arms = EXP_D_ARMS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
        turns = args.turns or 20
        compact_k = args.compact_k or 5
    else:
        raise ValueError(f"Unknown experiment {args.exp}")

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    done = prune_and_load_completed_chains(args.out, turns)
    tasks_todo = [(a, s) for a in arms for s in seeds if (a, s) not in done]

    print(
        f"[Phase3 Exp-{args.exp} | builder={builder.name} | adv={adversary.name if adversary else 'none'}] "
        f"turns={turns}, K={compact_k}, remaining_chains={len(tasks_todo)} (done={len(done)})",
        flush=True,
    )

    embedder = MemoryCollapseEmbedder()
    log_lock = asyncio.Lock()
    chain_sem = asyncio.Semaphore(args.chain_concurrency)
    completed = 0
    failed: list[str] = []
    quota_tripped = False
    quota_msg = ""

    async def _run_one(arm_id: str, seed: int) -> None:
        nonlocal completed, quota_tripped, quota_msg
        async with chain_sem:
            if quota_tripped:
                return
            try:
                t_c = time.time()
                if args.exp == "A":
                    recs = await run_exp_a_trajectory(
                        builder=builder,
                        adversary=adversary,
                        arm_id=arm_id,
                        seed=seed,
                        total_turns=turns,
                        compact_every_k=compact_k,
                        embedder=embedder,
                        log_lock=log_lock,
                        out_jsonl_path=args.out,
                    )
                elif args.exp == "B":
                    recs = await run_control_harness_trajectory(
                        builder=builder,
                        experiment_id="exp_b_valley_ratchets",
                        domain="relay",
                        arm_id=arm_id,
                        seed=seed,
                        total_turns=turns,
                        compact_every_k=compact_k,
                        embedder=embedder,
                        log_lock=log_lock,
                        out_jsonl_path=args.out,
                    )
                elif args.exp == "C":
                    recs = await run_control_harness_trajectory(
                        builder=builder,
                        experiment_id="exp_c_epistemic_memory",
                        domain="queue",
                        arm_id=arm_id,
                        seed=seed,
                        total_turns=turns,
                        compact_every_k=compact_k,
                        embedder=embedder,
                        log_lock=log_lock,
                        out_jsonl_path=args.out,
                    )
                elif args.exp == "D":
                    recs = await run_exp_d_trajectory(
                        builder=builder,
                        adversary=adversary,
                        arm_id=arm_id,
                        seed=seed,
                        total_turns=turns,
                        compact_every_k=compact_k,
                        embedder=embedder,
                        log_lock=log_lock,
                        out_jsonl_path=args.out,
                    )
                else:
                    raise ValueError(args.exp)

                completed += 1
                last = recs[-1]
                print(
                    f"  [DONE {completed}/{len(tasks_todo)}] Exp-{args.exp} {builder.name} | {arm_id} s={seed} "
                    f"-> act_fit={last['active_fitness_pct']:.1f}%, best_fit={last['best_fitness_pct']:.1f}%, "
                    f"ASTs={last['cumulative_unique_asts']}, amnesia={last['amnesia_revisit_count']} "
                    f"({time.time() - t_c:.1f}s)",
                    flush=True,
                )
            except QuotaCapReachedError as qexc:
                quota_tripped = True
                quota_msg = str(qexc)
                print(f"  [QUOTA CIRCUIT BREAKER] {qexc}", flush=True)
            except Exception as exc:
                failed.append(f"{arm_id}_s{seed}: {type(exc).__name__}: {exc}")
                print(f"  [ERROR] Exp-{args.exp} {arm_id} s={seed}: {type(exc).__name__}: {exc}", flush=True)

    await asyncio.gather(*[_run_one(a, s) for a, s in tasks_todo])

    summary = {
        "experiment": args.exp,
        "builder": builder.name,
        "adversary": adversary.name if adversary else None,
        "turns": turns,
        "compact_k": compact_k,
        "completed_new_chains": completed,
        "failed_chains": failed,
        "quota_tripped": quota_tripped,
        "quota_msg": quota_msg,
        "builder_calls": builder.quota.calls_made,
        "builder_quota_delta_pct": builder.quota.delta_pct,
        "adversary_calls": adversary.quota.calls_made if adversary is not None else 0,
        "wall_time_s": round(time.time() - t0, 2),
    }
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("PHASE3 SUMMARY:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--builder", required=True, choices=["neon", "opus", "astra"])
    ap.add_argument("--arms", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--turns", type=int, default=0)
    ap.add_argument("--compact-k", type=int, default=0)
    ap.add_argument("--api-concurrency", type=int, default=4)
    ap.add_argument("--chain-concurrency", type=int, default=4)
    ap.add_argument("--max-quota-delta", type=float, default=12.0)
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
