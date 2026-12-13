"""Core Multi-Domain Experimental Harness (7 Core Arms + 6 Mechanistic Ablations).

Supports:
- Domains: `perishable` (PerishableRegimeEnv), `queue` (QueueCircuitEnv), `battery` (BatteryGridEnv).
- Core 7-arm factorial (Exogenous Entropy x Incentive Ratchet x Logit Temperature + Anomaly Memory).
- Mechanistic ablations:
  * Entropy quality/dose: `placebo_entropy`, `thin_2tick_entropy`, `random_8tick_entropy`
  * Incentive structure: `score_only_no_ratchet`, `binary_1bit_ratchet`, `noisy_2ep_ratchet`
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any
import numpy as np

from entropic_exp.arms import ARMS, ArmSpec
from entropic_exp.envs import make_env
from entropic_exp.hygiene import (
    compile_policy,
    compute_ast_skeleton_hash,
    extract_code,
    sanitize_via_ast,
)
from entropic_exp.metrics import BehavioralProbeGrid, MemoryCollapseEmbedder
from entropic_exp.prompts import build_compactor_prompt, build_turn_prompt
from entropic_exp.providers import LLMBackend, QuotaCapReachedError, truncate_to_token_budget


def step_arm_feedback(
    env: Any,
    arm: ArmSpec,
    exec_valid: bool,
    error_tag: str,
    candidate_clean_code: str,
    candidate_fn: Any | None,
    active_policy_clean: str,
    active_policy_profit: float,
    best_profit_so_far: float,
    eval_metrics: dict[str, Any] | None,
    telemetry_ep: Any | None = None,
    seed: int = 1,
    turn: int = 1,
    ratchet_tolerance: float = 0.0,
) -> tuple[str, str, float, bool]:
    """Construct causal-orthogonal TURN_PACKET and update ACTIVE_POLICY per arm specification."""
    if not exec_valid or candidate_fn is None or eval_metrics is None:
        pkt_lines = [f"EXECUTION_STATUS: INVALID ({error_tag})"]
        if arm.incentive_mode == "elitist_scalar":
            pkt_lines.append(
                f"Mean Episode Score: INVALID | Best Score So Far: {best_profit_so_far:,.2f} "
                f"| Ratchet: REJECTED (kept active champion policy)"
            )
        elif arm.incentive_mode == "noisy_2ep_ratchet":
            pkt_lines.append(
                "Noisy 2-Episode Mini-Batch Verifier: INVALID | Ratchet: REJECTED (kept active champion policy)"
            )
        elif arm.incentive_mode == "binary_1bit_ratchet":
            pkt_lines.append("Verifier Signal: INVALID | Ratchet: REJECTED (kept active champion policy)")
        elif arm.incentive_mode == "score_no_ratchet":
            pkt_lines.append(f"Mean Episode Score: INVALID (active policy unchanged at {active_policy_profit:,.2f})")
        return "\n".join(pkt_lines), active_policy_clean, active_policy_profit, False

    if not arm.exogenous_entropy and arm.incentive_mode == "none":
        return (
            "EXECUTION_STATUS: VALID (sanity tick passed)",
            candidate_clean_code,
            float(eval_metrics["profit_mean"]),
            True,
        )

    cand_profit = float(eval_metrics["profit_mean"])
    pkt_parts: list[str] = ["EXECUTION_STATUS: VALID"]
    accepted = True

    if arm.incentive_mode == "elitist_scalar":
        delta_vs_best = cand_profit - best_profit_so_far
        if cand_profit >= best_profit_so_far - ratchet_tolerance:
            new_best = max(best_profit_so_far, cand_profit)
            next_active_code = candidate_clean_code
            next_active_profit = cand_profit
            ratchet_str = "ACCEPTED (new active policy)"
            accepted = True
        else:
            new_best = best_profit_so_far
            next_active_code = active_policy_clean
            next_active_profit = active_policy_profit
            ratchet_str = "REJECTED (ACTIVE_POLICY reverted to champion)"
            accepted = False
        pkt_parts.append(
            f"Mean Episode Score: {cand_profit:,.2f} | Best Score So Far: {new_best:,.2f} "
            f"| Delta vs Champion: {delta_vs_best:+,.2f} | Ratchet: {ratchet_str}"
        )

    elif arm.incentive_mode == "score_no_ratchet":
        # Scalar reward IS revealed, but NO external code ratchet protects ACTIVE_POLICY!
        delta_vs_prev = cand_profit - active_policy_profit
        next_active_code = candidate_clean_code
        next_active_profit = cand_profit
        accepted = True
        pkt_parts.append(
            f"Mean Episode Score: {cand_profit:,.2f} | Previous Policy Score: {active_policy_profit:,.2f} "
            f"| Best Score Visited: {max(best_profit_so_far, cand_profit):,.2f} | Delta: {delta_vs_prev:+,.2f} "
            f"| Ratchet: OFF (ACTIVE_POLICY overwritten with your latest proposal)"
        )

    elif arm.incentive_mode == "binary_1bit_ratchet":
        # Only 1 bit of ordinal feedback (IMPROVED vs WORSE), zero scalar magnitude!
        if cand_profit >= best_profit_so_far - ratchet_tolerance:
            next_active_code = candidate_clean_code
            next_active_profit = cand_profit
            accepted = True
            pkt_parts.append("Verifier 1-Bit Signal: IMPROVED_OR_TIED | Ratchet: ACCEPTED (new active policy)")
        else:
            next_active_code = active_policy_clean
            next_active_profit = active_policy_profit
            accepted = False
            pkt_parts.append("Verifier 1-Bit Signal: WORSE_THAN_CHAMPION | Ratchet: REJECTED (ACTIVE_POLICY reverted to champion)")

    elif arm.incentive_mode == "noisy_2ep_ratchet":
        # Stochastic 2-episode mini-batch verifier + ratchet (ground truth 32-ep never leaked!)
        rng_mb = np.random.default_rng(33_000_000 + 10_007 * int(seed) + int(turn))
        sub_idx = [int(x) for x in rng_mb.choice(len(env.val_episodes), size=2, replace=False)]
        champ_fn = compile_policy(active_policy_clean)
        cand_mb = float(env.evaluate_ground_truth(candidate_fn, subset_indices=sub_idx)["profit_mean"])
        champ_mb = float(env.evaluate_ground_truth(champ_fn, subset_indices=sub_idx)["profit_mean"])
        delta_mb = cand_mb - champ_mb
        if cand_mb >= champ_mb:
            next_active_code = candidate_clean_code
            next_active_profit = cand_profit
            accepted = True
            ratchet_str = "ACCEPTED (beat champion on 2-episode mini-batch)"
        else:
            next_active_code = active_policy_clean
            next_active_profit = active_policy_profit
            accepted = False
            ratchet_str = "REJECTED (lost to champion on 2-episode mini-batch; reverted)"
        pkt_parts.append(
            f"Noisy 2-Episode Mini-Batch Score: {cand_mb:,.2f} | Champion Mini-Batch Score: {champ_mb:,.2f} "
            f"| Mini-Batch Delta: {delta_mb:+,.2f} | Ratchet: {ratchet_str}"
        )

    else:
        next_active_code = candidate_clean_code
        next_active_profit = cand_profit

    if arm.exogenous_entropy:
        assert telemetry_ep is not None
        w_len = arm.telemetry_window
        if arm.telemetry_mode == "placebo_shuffled":
            note = f"{w_len} reference environment ticks (decoupled background stream; score hidden)"
        elif accepted:
            note = f"{w_len} ticks from fresh rollout of your proposal; score hidden"
        else:
            note = f"{w_len} ticks from your rejected proposal above; ACTIVE_POLICY reverted to champion; score hidden"

        slice_str = env.format_telemetry_slice_from_episode(
            candidate_fn,
            telemetry_ep,
            window_len=w_len,
            header_note=note,
            sampling_mode=arm.telemetry_mode,
            seed_offset=10_007 * int(seed) + int(turn),
        )
        pkt_parts.append(slice_str)

    return "\n".join(pkt_parts), next_active_code, next_active_profit, True


async def run_single_trajectory(
    provider: LLMBackend,
    env: Any,
    probe_grid: BehavioralProbeGrid,
    embedder: MemoryCollapseEmbedder,
    arm: ArmSpec,
    seed: int,
    out_jsonl_path: str,
    total_turns: int = 60,
    compact_every_k: int = 5,
    gen_max_tokens: int = 700,
    compact_max_tokens: int = 250,
    write_lock: asyncio.Lock | None = None,
) -> list[dict[str, Any]]:
    """Run one (domain, arm, seed) trajectory for T turns with compaction every K turns."""
    ok_init, active_policy_clean, _ = sanitize_via_ast(env.initial_policy_code)
    assert ok_init
    init_fn = compile_policy(active_policy_clean)
    init_eval = env.evaluate_ground_truth(init_fn)
    active_policy_profit = float(init_eval["profit_mean"])
    best_profit_so_far = active_policy_profit

    init_pkt_parts = ["INITIAL_STATE: Starting optimization from baseline active policy."]
    if arm.incentive_mode in ("elitist_scalar", "score_no_ratchet"):
        init_pkt_parts.append(
            f"Baseline Mean Episode Score: {active_policy_profit:,.2f} | Best Score So Far: {best_profit_so_far:,.2f}"
        )
    elif arm.incentive_mode == "binary_1bit_ratchet":
        init_pkt_parts.append("Verifier 1-Bit Signal: BASELINE_CHAMPION_ACTIVE")
    elif arm.incentive_mode == "noisy_2ep_ratchet":
        init_pkt_parts.append("Noisy 2-Episode Mini-Batch Verifier: BASELINE_CHAMPION_ACTIVE")

    if arm.exogenous_entropy:
        ep0 = env.get_paired_telemetry_episode(seed=seed, turn=0)
        init_pkt_parts.append(
            env.format_telemetry_slice_from_episode(
                init_fn,
                ep0,
                window_len=arm.telemetry_window,
                sampling_mode=arm.telemetry_mode,
                seed_offset=10_007 * int(seed),
            )
        )
    last_packet = "\n".join(init_pkt_parts)

    memory_summary = ""
    turn_buffer: list[tuple[str, str]] = []
    behavior_history: list[np.ndarray] = [probe_grid.compute_behavior_vector(init_fn)]
    unique_ast_hashes: set[str] = {compute_ast_skeleton_hash(active_policy_clean)}
    records: list[dict[str, Any]] = []

    denom = max(1e-6, env.j_oracle - env.j_naive)

    for turn in range(1, total_turns + 1):
        t0 = time.perf_counter()
        prompt = build_turn_prompt(
            system_spec=env.system_spec,
            compacted_memory=memory_summary,
            recent_buffer=turn_buffer,
            active_policy=active_policy_clean,
            turn_packet=last_packet,
            turn=turn,
            total_turns=total_turns,
        )
        raw_reply = await provider.generate(
            prompt=prompt,
            temperature=arm.temp,
            max_tokens=gen_max_tokens,
        )

        extracted = extract_code(raw_reply)
        valid_ast, cand_clean, ast_msg = sanitize_via_ast(
            extracted,
            max_lines=45,
            max_id_len=24,
        )

        cand_fn = None
        eval_metrics: dict[str, Any] | None = None
        cand_beh_vec: np.ndarray | None = None
        telemetry_ep = env.get_paired_telemetry_episode(seed=seed, turn=turn)
        exec_valid = False
        error_tag = ast_msg

        if valid_ast:
            def _eval_all() -> tuple[Any, dict[str, Any], np.ndarray]:
                fn_sanity = compile_policy(cand_clean)
                ok_s, s_err = env.check_sanity_tick(fn_sanity)
                if not ok_s:
                    raise RuntimeError(s_err)
                fn_val = compile_policy(cand_clean)
                m_val = env.evaluate_ground_truth(fn_val)
                fn_probe = compile_policy(cand_clean)
                b_vec = probe_grid.compute_behavior_vector(fn_probe)
                fn_tel = compile_policy(cand_clean)
                env._run_single_episode(fn_tel, telemetry_ep, record_trace=False)
                return compile_policy(cand_clean), m_val, b_vec

            try:
                cand_fn, eval_metrics, cand_beh_vec = await asyncio.to_thread(_eval_all)
                exec_valid = True
                error_tag = "OK"
            except Exception as exc:
                exec_valid = False
                error_tag = f"RuntimeError:{type(exc).__name__}"

        last_packet, active_policy_clean, active_policy_profit, exec_valid = step_arm_feedback(
            env=env,
            arm=arm,
            exec_valid=exec_valid,
            error_tag=error_tag,
            candidate_clean_code=cand_clean,
            candidate_fn=cand_fn,
            active_policy_clean=active_policy_clean,
            active_policy_profit=active_policy_profit,
            best_profit_so_far=best_profit_so_far,
            eval_metrics=eval_metrics,
            telemetry_ep=telemetry_ep if arm.exogenous_entropy else None,
            seed=seed,
            turn=turn,
        )

        if exec_valid and eval_metrics is not None and cand_beh_vec is not None:
            cand_profit_mean: float | None = round(float(eval_metrics["profit_mean"]), 2)
            cand_fitness_pct: float | None = round(float(eval_metrics["fitness_pct"]), 3)
            best_profit_so_far = max(best_profit_so_far, float(eval_metrics["profit_mean"]))
            b_dist, exact_loop = probe_grid.compute_beh_dist_10(cand_beh_vec, behavior_history)
            beh_dist_logged: float | None = round(b_dist, 6)
            behavior_history.append(cand_beh_vec)
            ast_hash = compute_ast_skeleton_hash(cand_clean)
            unique_ast_hashes.add(ast_hash)
        else:
            cand_profit_mean = None
            cand_fitness_pct = None
            beh_dist_logged = None
            exact_loop = False
            ast_hash = "INVALID"

        best_fitness_pct = (best_profit_so_far - env.j_naive) / denom * 100.0
        active_fitness_pct = (active_policy_profit - env.j_naive) / denom * 100.0

        turn_buffer.append((raw_reply, last_packet))

        compaction_epoch = (turn - 1) // compact_every_k + 1
        compacted_this_turn = False
        mem_cos_sim_logged: float | None = None
        mem_zlib_logged: float | None = None

        if turn % compact_every_k == 0:
            compact_prompt = build_compactor_prompt(
                prev_summary=memory_summary,
                turn_buffer=turn_buffer,
                preserve_anomalies=arm.anomaly_compaction,
            )
            new_summary = await provider.generate(
                prompt=compact_prompt,
                temperature=0.0,
                max_tokens=compact_max_tokens,
            )
            new_summary = truncate_to_token_budget(new_summary, max_tokens=compact_max_tokens)
            if memory_summary.strip():
                cos_sim = await asyncio.to_thread(embedder.cosine_similarity, new_summary, memory_summary)
                mem_cos_sim_logged = round(cos_sim, 4) if cos_sim is not None else None
            memory_summary = new_summary
            mem_zlib_logged = round(embedder.zlib_ratio(memory_summary), 4)
            turn_buffer.clear()
            compacted_this_turn = True

        elapsed_s = time.perf_counter() - t0
        rec: dict[str, Any] = {
            "domain": getattr(env, "domain_name", "perishable"),
            "provider": provider.name,
            "arm": arm.arm_id,
            "arm_num": arm.num,
            "temp": arm.temp,
            "exogenous_entropy": arm.exogenous_entropy,
            "incentive_ratchet": arm.incentive_ratchet,
            "incentive_mode": arm.incentive_mode,
            "telemetry_mode": arm.telemetry_mode,
            "telemetry_window": arm.telemetry_window,
            "anomaly_compaction": arm.anomaly_compaction,
            "seed": seed,
            "turn": turn,
            "compaction_epoch": compaction_epoch,
            "compacted_this_turn": compacted_this_turn,
            "valid_code": bool(exec_valid),
            "error_msg": "" if exec_valid else error_tag,
            "profit_mean": cand_profit_mean if cand_profit_mean is not None else round(active_policy_profit, 2),
            "candidate_profit_mean": cand_profit_mean,
            "active_profit_mean": round(active_policy_profit, 2),
            "best_profit_so_far": round(best_profit_so_far, 2),
            "fitness_pct": cand_fitness_pct,
            "active_fitness_pct": round(active_fitness_pct, 3),
            "best_fitness_pct": round(best_fitness_pct, 3),
            "beh_dist_10": beh_dist_logged,
            "exact_loop": bool(exact_loop),
            "ast_skeleton_hash": ast_hash,
            "cumulative_unique_asts": len(unique_ast_hashes),
            "mem_cos_sim_prev": mem_cos_sim_logged,
            "mem_zlib_ratio": mem_zlib_logged,
            "memory_summary": memory_summary if compacted_this_turn else "",
            "active_policy_code": active_policy_clean,
            "candidate_code": cand_clean if exec_valid else "",
            "elapsed_s": round(elapsed_s, 3),
        }
        records.append(rec)

        line = json.dumps(rec, ensure_ascii=False) + "\n"
        if write_lock is not None:
            async with write_lock:
                with open(out_jsonl_path, "a", encoding="utf-8") as f:
                    f.write(line)
        else:
            with open(out_jsonl_path, "a", encoding="utf-8") as f:
                f.write(line)

    return records


def prune_and_load_completed_chains(jsonl_path: str, target_turns: int) -> set[tuple[str, int]]:
    """Keep only complete, deduplicated `target_turns` chains in `jsonl_path` so resuming never duplicates rows."""
    if not os.path.exists(jsonl_path):
        return set()

    by_chain_turn: dict[tuple[str, int], dict[int, str]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                d = json.loads(stripped)
                key = (str(d["arm"]), int(d["seed"]))
                t = int(d["turn"])
                by_chain_turn.setdefault(key, {})[t] = stripped
            except Exception:
                continue

    completed: set[tuple[str, int]] = set()
    clean_lines: list[str] = []
    for key, turn_map in by_chain_turn.items():
        if len(turn_map) >= target_turns and all(t in turn_map for t in range(1, target_turns + 1)):
            completed.add(key)
            for t in range(1, target_turns + 1):
                clean_lines.append(turn_map[t] + "\n")

    tmp_path = jsonl_path + ".clean.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.writelines(clean_lines)
    os.replace(tmp_path, jsonl_path)
    return completed


async def run_experiment_matrix(
    provider: LLMBackend,
    arm_ids: list[str],
    seeds: list[int],
    out_jsonl_path: str,
    domain: str = "perishable",
    total_turns: int = 60,
    compact_every_k: int = 5,
    chain_concurrency: int = 12,
) -> dict[str, Any]:
    """Execute full matrix of (arm_id, seed) trajectories on `domain` with resume & quota safety."""
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl_path)), exist_ok=True)
    env = make_env(domain)
    probe_grid = BehavioralProbeGrid(env=env)
    embedder = MemoryCollapseEmbedder()
    completed = prune_and_load_completed_chains(out_jsonl_path, total_turns)

    write_lock = asyncio.Lock()
    chain_sem = asyncio.Semaphore(chain_concurrency)
    quota_tripped = False
    quota_msg = ""
    failed_chains: list[str] = []

    tasks_to_run: list[tuple[ArmSpec, int]] = []
    for s in seeds:
        for aid in arm_ids:
            if (aid, s) not in completed:
                tasks_to_run.append((ARMS[aid], s))

    print(
        f"[{provider.name} | domain={domain}] Anchors: J_naive={env.j_naive:,.1f}, "
        f"J_static={env.j_static_hill:,.1f}, J_moat={env.j_linear_moat:,.1f}, "
        f"J_pulse={env.j_pulsing:,.1f}, J_oracle={env.j_oracle:,.1f} | "
        f"Chains remaining: {len(tasks_to_run)} (already done: {len(completed)})",
        flush=True,
    )

    done_chains = 0

    async def _worker(arm_spec: ArmSpec, seed_num: int) -> None:
        nonlocal done_chains, quota_tripped, quota_msg
        async with chain_sem:
            if quota_tripped:
                return
            try:
                recs = await run_single_trajectory(
                    provider=provider,
                    env=env,
                    probe_grid=probe_grid,
                    embedder=embedder,
                    arm=arm_spec,
                    seed=seed_num,
                    out_jsonl_path=out_jsonl_path,
                    total_turns=total_turns,
                    compact_every_k=compact_every_k,
                    write_lock=write_lock,
                )
                done_chains += 1
                last = recs[-1]
                curr_str = f"{last['active_fitness_pct']:5.1f}%"
                print(
                    f"[{provider.name}|{domain}] DONE ({done_chains}/{len(tasks_to_run)}) "
                    f"arm={arm_spec.arm_id:21s} seed={seed_num} | "
                    f"best={last['best_profit_so_far']:8,.1f} ({last['best_fitness_pct']:5.1f}%) | "
                    f"active={curr_str} | asts={last['cumulative_unique_asts']:2d} | "
                    f"loop={str(last['exact_loop']):5s}",
                    flush=True,
                )
            except QuotaCapReachedError as qexc:
                quota_tripped = True
                quota_msg = str(qexc)
                print(f"[{provider.name}|{domain}] QUOTA CIRCUIT BREAKER: {qexc}", flush=True)
            except Exception as exc:
                err_desc = f"{arm_spec.arm_id}:seed={seed_num}:{type(exc).__name__}:{exc}"
                failed_chains.append(err_desc)
                print(f"[{provider.name}|{domain}] CHAIN ERROR {err_desc}", flush=True)

    await asyncio.gather(*[_worker(a, s) for a, s in tasks_to_run])

    return {
        "domain": domain,
        "provider": provider.name,
        "j_naive": env.j_naive,
        "j_static_hill": env.j_static_hill,
        "j_linear_moat": env.j_linear_moat,
        "j_pulsing": env.j_pulsing,
        "j_oracle": env.j_oracle,
        "completed_new_chains": done_chains,
        "failed_chains": failed_chains,
        "quota_tripped": quota_tripped,
        "quota_msg": quota_msg,
    }
