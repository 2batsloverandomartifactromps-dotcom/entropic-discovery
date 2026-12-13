"""CLI Entrypoint to Execute Multi-Domain Exact-Temperature, Mechanistic Ablation, and Frontier Agent Suites."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entropic_exp.arms import (
    ALL_7_ARM_IDS,
    CORE_6_ARM_IDS,
    FRONTIER_2X2_ARM_IDS,
    MECHANISTIC_ABLATION_ARM_IDS,
)
from entropic_exp.envs import SUPPORTED_DOMAINS
from entropic_exp.harness import run_experiment_matrix
from entropic_exp.providers import (
    ClaudeOpusProvider,
    CodexAstraProvider,
    GeminiNeonProvider,
    OpenAICompatProvider,
    query_agy_gemini_used_pct,
    query_codex_used_pct,
)


def resolve_arm_list(arm_group: str) -> list[str]:
    if arm_group == "7arm":
        return ALL_7_ARM_IDS
    if arm_group == "6arm":
        return CORE_6_ARM_IDS
    if arm_group == "2x2":
        return FRONTIER_2X2_ARM_IDS
    if arm_group == "ablations":
        return MECHANISTIC_ABLATION_ARM_IDS
    return [a.strip() for a in arm_group.split(",") if a.strip()]


async def async_main(args: argparse.Namespace) -> None:
    t_start = time.time()
    arms = resolve_arm_list(args.arms)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    if args.suite == "primary_7arm":
        provider = OpenAICompatProvider.fireworks_deepseek(max_concurrency=args.api_concurrency)
        try:
            summary = await run_experiment_matrix(
                provider=provider,
                arm_ids=arms,
                seeds=seeds,
                out_jsonl_path=args.out,
                domain=args.domain,
                total_turns=args.turns,
                compact_every_k=args.compact_k,
                chain_concurrency=args.chain_concurrency,
            )
            summary["total_calls"] = provider.total_calls
            summary["total_prompt_tokens"] = provider.total_prompt_tokens
            summary["total_completion_tokens"] = provider.total_completion_tokens
        finally:
            await provider.aclose()

    elif args.suite == "frontier_neon":
        start_used = query_agy_gemini_used_pct()
        provider_g = GeminiNeonProvider(
            model_id="gemini-4-neon-low",
            start_used_pct=start_used,
            max_delta_pct=args.max_quota_delta,
            max_concurrency=args.api_concurrency,
        )
        summary = await run_experiment_matrix(
            provider=provider_g,
            arm_ids=arms,
            seeds=seeds,
            out_jsonl_path=args.out,
            domain=args.domain,
            total_turns=args.turns,
            compact_every_k=args.compact_k,
            chain_concurrency=args.chain_concurrency,
        )
        await provider_g.refresh_quota()
        summary["quota_start_pct"] = provider_g.quota.start_used_pct
        summary["quota_end_pct"] = provider_g.quota.current_used_pct
        summary["quota_delta_pct"] = provider_g.quota.delta_pct
        summary["calls_made"] = provider_g.quota.calls_made

    elif args.suite == "frontier_opus":
        provider_c = ClaudeOpusProvider(
            model_id="opus",
            effort="low",
            start_used_pct=None,
            max_delta_pct=args.max_quota_delta,
            max_concurrency=args.api_concurrency,
        )
        summary = await run_experiment_matrix(
            provider=provider_c,
            arm_ids=arms,
            seeds=seeds,
            out_jsonl_path=args.out,
            domain=args.domain,
            total_turns=args.turns,
            compact_every_k=args.compact_k,
            chain_concurrency=args.chain_concurrency,
        )
        summary["quota_start_pct"] = provider_c.quota.start_used_pct
        summary["quota_end_pct"] = provider_c.quota.current_used_pct
        summary["quota_delta_pct"] = provider_c.quota.delta_pct
        summary["calls_made"] = provider_c.quota.calls_made

    elif args.suite == "frontier_astra":
        start_used = query_codex_used_pct()
        provider_x = CodexAstraProvider(
            model_id="gpt-6.3-astra",
            effort="low",
            start_used_pct=start_used,
            max_delta_pct=args.max_quota_delta,
            max_concurrency=args.api_concurrency,
        )
        summary = await run_experiment_matrix(
            provider=provider_x,
            arm_ids=arms,
            seeds=seeds,
            out_jsonl_path=args.out,
            domain=args.domain,
            total_turns=args.turns,
            compact_every_k=args.compact_k,
            chain_concurrency=args.chain_concurrency,
        )
        summary["quota_start_pct"] = provider_x.quota.start_used_pct
        summary["quota_end_pct"] = provider_x.quota.current_used_pct
        summary["quota_delta_pct"] = provider_x.quota.delta_pct
        summary["calls_made"] = provider_x.quota.calls_made
    else:
        raise ValueError(f"Unknown suite {args.suite}")

    summary["wall_time_s"] = round(time.time() - t_start, 2)
    meta_path = args.out + ".summary.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        required=True,
        choices=["primary_7arm", "frontier_neon", "frontier_opus", "frontier_astra"],
    )
    ap.add_argument("--domain", default="perishable", choices=list(SUPPORTED_DOMAINS))
    ap.add_argument("--arms", default="7arm", help="7arm | 6arm | 2x2 | ablations | comma-separated arm IDs")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--compact-k", type=int, default=5)
    ap.add_argument("--api-concurrency", type=int, default=18)
    ap.add_argument("--chain-concurrency", type=int, default=16)
    ap.add_argument("--max-quota-delta", type=float, default=12.0)
    args = ap.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
