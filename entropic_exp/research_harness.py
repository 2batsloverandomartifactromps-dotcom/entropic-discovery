"""Phase 3 Autonomous Research Harness Lab (Experiments A, B, C, and D).

Hardened per independent pre-flight red-team audits by GPT 6.3 Astra, Claude Opus 5.5,
and Gemini 4 Neon (`runs/audits/*_phase3_audit.md`):
1. Strict OOD Ground-Truth Isolation (Opus P1 #1): In Exp A and Exp D, candidate validity and
   ratchet selection depend strictly on empirical notebook / dev+stress evaluations; held-out
   `evaluate_ground_truth` and behavioral probes run post-decision in isolated guards and never
   veto validity or leak exception types into `TURN_PACKET`.
2. Champion-Safe Amnesia & Memory-Bounded Tabu (Opus P1 #3, Neon P1 #1): `ever_accepted_hashes`
   are excluded from `amnesia_revisit_count` and Tabu tags; runtime Tabu alerts in C3/C4 check
   only 6-char `#abcdef` tags physically present inside the <=250-token `memory_summary`.
3. Output-Token & Prompt-Tone Symmetry (Neon P1 #3, P2 #4-7): Equalized 1,100-token completion
   budget for `A2`/`A3` vs `A4`, factual non-coaching status lines in `B3`/`B4`, dev-distribution
   fallback defaults in `D3`/`D4`, and per-turn `cum_llm_calls` accounting.
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
import re
from typing import Any
import numpy as np

from entropic_exp.envs import make_env
from entropic_exp.envs.discovery_env import DISCOVERY_KEYS, SymbolicLawDiscoveryEnv
from entropic_exp.envs.scheduler_env import DynamicDAGSchedulerEnv, SchedulerWorkload
from entropic_exp.hygiene import (
    compile_policy,
    compute_ast_skeleton_hash,
    extract_code,
    sanitize_via_ast,
)
from entropic_exp.metrics import BehavioralProbeGrid, MemoryCollapseEmbedder
from entropic_exp.prompts import build_compactor_prompt
from entropic_exp.providers import LLMBackend, truncate_to_token_budget


EXPERIMENTS_TAG_RE = re.compile(r"<EXPERIMENTS>\s*(.*?)\s*</EXPERIMENTS>", re.DOTALL | re.IGNORECASE)
STRESS_TAG_RE = re.compile(r"<STRESS_WORKLOAD>\s*(.*?)\s*</STRESS_WORKLOAD>", re.DOTALL | re.IGNORECASE)


def _norm_fit(env: Any, score: float) -> float:
    denom = max(1e-6, float(env.j_oracle) - float(env.j_naive))
    return float((score - float(env.j_naive)) / denom * 100.0)


def classify_ast_niche(clean_code: str) -> tuple[int, str]:
    """Partition valid `decide(obs, mem)` ASTs into 3 structural MAP-Elites niches:
    - Niche 0 (`stateless_simple`): does not read+write `mem`, <= 2 conditional branches.
    - Niche 1 (`stateless_branched`): does not read+write `mem`, >= 3 conditional branches.
    - Niche 2 (`stateful_memory`): reads AND writes `mem` across ticks.
    """
    tree = ast.parse(clean_code)
    n_branches = 0
    writes_mem = False
    reads_mem = False

    mem_name = "mem"
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "decide":
            if len(stmt.args.args) >= 2:
                mem_name = stmt.args.args[1].arg

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.While)):
            n_branches += 1
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == mem_name:
            if isinstance(node.ctx, ast.Store):
                writes_mem = True
            elif isinstance(node.ctx, ast.Load):
                reads_mem = True
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
            if isinstance(node.target.value, ast.Name) and node.target.value.id == mem_name:
                reads_mem = True
                writes_mem = True
        elif isinstance(node, ast.Compare):
            for comp in node.comparators:
                if isinstance(comp, ast.Name) and comp.id == mem_name:
                    reads_mem = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("len", "bool"):
                if any(isinstance(a, ast.Name) and a.id == mem_name for a in node.args):
                    reads_mem = True
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == mem_name:
                    if node.func.attr in ("get", "keys", "values", "items"):
                        reads_mem = True
                    elif node.func.attr in ("setdefault", "pop"):
                        reads_mem = True
                        writes_mem = True
                    elif node.func.attr in ("update", "clear"):
                        writes_mem = True

    if writes_mem and reads_mem:
        return 2, f"Niche2:StatefulMem(b={n_branches})"
    if n_branches >= 3:
        return 1, f"Niche1:StatelessBranched(b={n_branches})"
    return 0, f"Niche0:StatelessSimple(b={n_branches})"


def summarize_ast_signature(clean_code: str, ast_hash: str) -> str:
    niche_id, _ = classify_ast_niche(clean_code)
    tree = ast.parse(clean_code)
    n_if = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp)))
    n_lines = len(clean_code.splitlines())
    return f"N{niche_id}:if{n_if}:L{n_lines}#{ast_hash[:6]}"


def parse_proposed_experiments(
    raw_text: str,
    env: SymbolicLawDiscoveryEnv,
    seed: int,
    turn: int,
    m_budget: int = 6,
) -> tuple[list[dict[str, float]], int]:
    """Extract up to `m_budget` JSON experiment dicts safely."""
    parsed: list[dict[str, float]] = []
    match = EXPERIMENTS_TAG_RE.search(raw_text or "")
    candidate_blobs = [match.group(1)] if match else []
    if not candidate_blobs:
        # Strip only python blocks, preserving ```json blocks if emitted
        stripped_no_py = re.sub(r"```(?:python|py)\b.*?```", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
        arr_m = re.search(r"\[\s*\{.*?\}\s*\]", stripped_no_py, flags=re.DOTALL)
        if arr_m:
            candidate_blobs.append(arr_m.group(0))

    for blob in candidate_blobs:
        clean_blob = re.sub(r"```(?:json)?\s*|\s*```", "", blob.strip(), flags=re.IGNORECASE)
        try:
            data = json.loads(clean_blob)
        except Exception:
            continue
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    try:
                        parsed.append(env.clamp_experiment(item))
                    except Exception:
                        continue
                    if len(parsed) >= m_budget:
                        break

    n_valid = len(parsed)
    if len(parsed) < m_budget:
        fallback = env.sample_routine_lab_points(seed, turn + 500, n_points=m_budget - len(parsed))
        parsed.extend(fallback)
    return parsed[:m_budget], n_valid


def count_non_routine_probes(points: list[dict[str, float]]) -> int:
    hits = 0
    for p in points:
        in_poison = p["catalyst"] > 4.2 and p["temp"] > 6.4
        in_supercrit = (p["temp"] * p["pressure"] > 46.0) and p["stir_rate"] > 5.2
        in_acid_age = p["ph_delta"] < -1.1 and p["batch_age"] > 5.5
        if in_poison or in_supercrit or in_acid_age:
            hits += 1
    return hits


def _parse_json_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("false", "0", "no"):
            return False
        if low in ("true", "1", "yes"):
            return True
    return default


def parse_stress_workload_config(raw_text: str) -> tuple[dict[str, Any], bool]:
    """Parse and clamp adversarial scheduler parameters; fallback matches dev_episodes (Opus P1 #2)."""
    dev_defaults = {
        "elephant_prob": 0.26,
        "dag_storm_prob": 0.28,
        "periodic_lock": True,
        "elephant_before_dag": True,
        "load_scale": 1.05,
    }
    match = STRESS_TAG_RE.search(raw_text or "")
    blob = match.group(1) if match else (raw_text or "")
    obj_m = re.search(r"\{[^{}]*\}", blob, flags=re.DOTALL)
    if not obj_m:
        return dev_defaults, False
    try:
        d = json.loads(obj_m.group(0))
        if not isinstance(d, dict):
            return dev_defaults, False
        return {
            "elephant_prob": min(0.42, max(0.10, float(d.get("elephant_prob", 0.26)))),
            "dag_storm_prob": min(0.45, max(0.12, float(d.get("dag_storm_prob", 0.28)))),
            "periodic_lock": _parse_json_bool(d.get("periodic_lock", True), True),
            "elephant_before_dag": _parse_json_bool(d.get("elephant_before_dag", True), True),
            "load_scale": min(1.14, max(0.90, float(d.get("load_scale", 1.05)))),
        }, True
    except Exception:
        return dev_defaults, False


def build_typed_epistemic_compactor_prompt(
    prev_summary: str,
    turn_buffer: list[tuple[int, str, str]],
) -> str:
    """4-Register Typed Epistemic Compactor Prompt (relies strictly on prev_summary + recent buffer)."""
    prev_block = prev_summary.strip() if prev_summary.strip() else "(None — first compaction epoch.)"
    recent_chunks = [
        f"--- Turn {t} ---\nAgent Proposal:\n{r.strip()}\nFeedback:\n{p.strip()}"
        for t, r, p in turn_buffer
    ]
    return f"""You are a stateless epistemic research ledger compressing an iterative policy-discovery log into **strictly at most 205 tokens** across FOUR mandatory labeled registers:

1. `[CHAMPION_INVARIANT]` (~55 tokens): Exact structure and thresholds of the best verified policy and why it works.
2. `[PINNED_ANOMALIES]` (~55 tokens): Specific empirical failure rows, regime transitions, or counterexamples not yet mastered.
3. `[FALSIFIED_GRAVEYARD]` (~50 tokens): Explicit structural approaches tested that FAILED or regressed (do not retry).
4. `[NEXT_FALSIFIABLE_BET]` (~45 tokens): Concrete structural hypothesis to test next.

Output ONLY the four bracketed registers (no preamble, no code blocks).

### PREVIOUS EPISTEMIC LEDGER
{prev_block}

### RECENT {len(turn_buffer)} TURNS TO COMPACT
{chr(10).join(recent_chunks)}"""


def build_nonparametric_episodic_ledger(
    tabu_tags: list[str],
    accepted_events: list[str],
    rejected_events: list[str],
    latest_anomaly_snippet: str,
) -> str:
    """Zero-LLM-compaction deterministic episodic ledger (C4), conservatively capped <= 200 token-equivalents."""
    tabu_str = ", ".join(tabu_tags[-6:]) if tabu_tags else "none"
    acc_str = "\n".join(accepted_events[-3:]) if accepted_events else "- Turn0 baseline active"
    rej_str = "\n".join(rejected_events[-3:]) if rejected_events else "- none"
    data_rows = [
        ln.strip()
        for ln in latest_anomaly_snippet.splitlines()
        if "|" in ln and ln.lstrip()[:1].isdigit()
    ][:2]
    anom_str = "\n".join(data_rows) if data_rows else "(none)"
    raw = (
        f"[TABU_AST_TAGS]: {tabu_str}\n"
        f"[ACCEPTED_TRANSITIONS]\n{acc_str}\n"
        f"[FALSIFIED_DEAD_ENDS]\n{rej_str}\n"
        f"[ANOMALY_ROWS]\n{anom_str}"
    )
    return truncate_to_token_budget(raw, max_tokens=200)


def build_phase3_turn_prompt(
    system_spec: str,
    memory_summary: str,
    turn_buffer: list[tuple[int, str, str]],
    active_policy: str,
    turn_packet: str,
    turn: int,
    total_turns: int,
    secondary_block: str = "",
    extra_instructions: str = "",
) -> str:
    mem_text = memory_summary.strip() if memory_summary.strip() else "(Empty — Epoch 1 before first compaction.)"
    if turn_buffer:
        buf_items = [
            f"[Turn {t_idx} Output]\n{reply.strip()}\n\n[Turn {t_idx} Feedback]\n{pkt.strip()}"
            for t_idx, reply, pkt in turn_buffer
        ]
        recent_str = "\n\n---\n\n".join(buf_items)
    else:
        recent_str = "(Context wiped at compaction boundary — rely on COMPACTED_MEMORY, ACTIVE_POLICY, and TURN_PACKET.)"

    sec = f"\n\n================================================================================\n{secondary_block.strip()}" if secondary_block.strip() else ""
    ext = f"\n{extra_instructions.strip()}" if extra_instructions.strip() else ""

    return f"""{system_spec}

================================================================================
### COMPACTED_MEMORY (Max 250 Tokens)
{mem_text}

================================================================================
### ACTIVE_POLICY (Normalized via ast.unparse)
```python
{active_policy.strip()}
```{sec}

================================================================================
### RECENT_TURN_BUFFER (Raw turns since last compaction wipe)
{recent_str}

================================================================================
### TURN_PACKET (Turn {turn} of {total_turns})
{turn_packet.strip()}

================================================================================
### YOUR TASK FOR TURN {turn}{ext}
Propose your next valid `def decide(obs: dict, mem: dict) -> tuple[float, float]:` implementation obeying all AST hygiene limits (<= 45 normalized lines, <= 24-char identifiers/strings, no leading underscores)."""


# ---------------------------------------------------------------------------
# Experiment A Runner: Active Scientific Law Discovery & Falsification
# ---------------------------------------------------------------------------

async def run_exp_a_trajectory(
    builder: LLMBackend,
    adversary: LLMBackend | None,
    arm_id: str,
    seed: int,
    total_turns: int = 20,
    compact_every_k: int = 5,
    embedder: MemoryCollapseEmbedder | None = None,
    log_lock: asyncio.Lock | None = None,
    out_jsonl_path: str | None = None,
) -> list[dict[str, Any]]:
    env = SymbolicLawDiscoveryEnv()
    probe_grid = BehavioralProbeGrid(env=env)
    _, champ_code, _ = sanitize_via_ast(env.initial_policy_code)
    champ_fn = compile_policy(champ_code)
    init_hash = compute_ast_skeleton_hash(champ_code)

    init_pts = env.sample_routine_lab_points(seed=seed, turn=0, n_points=16)
    notebook: list[tuple[dict[str, float], float]] = [
        (pt, env.run_noisy_lab_experiment(pt, seed=seed, turn=0, idx=idx))
        for idx, pt in enumerate(init_pts)
    ]
    anomaly_bank: list[tuple[float, dict[str, float], float]] = []

    def eval_empirical_objective(fn: Any) -> tuple[float, float]:
        nb_res = env.evaluate_on_dataset(fn, notebook)
        nb_score = nb_res["score"]
        if arm_id in ("A3_surprise_probing", "A4_cross_family_adversary") and anomaly_bank:
            anom_ds = [(x, y) for _, x, y in anomaly_bank]
            anom_score = env.evaluate_on_dataset(fn, anom_ds)["score"]
            return 0.50 * nb_score + 0.50 * anom_score, nb_res["rmse"]
        return nb_score, nb_res["rmse"]

    champ_gt = float(env.evaluate_ground_truth(champ_fn)["profit_mean"])
    best_champ_gt = champ_gt

    recent_beh_vecs: list[np.ndarray] = [probe_grid.compute_behavior_vector(champ_fn)]
    seen_ast_hashes: set[str] = {init_hash}
    ever_accepted_hashes: set[str] = {init_hash}
    prior_epoch_falsified_hashes: set[str] = set()
    current_epoch_rejected_hashes: set[str] = set()
    amnesia_revisits = 0
    cum_llm_calls = 0

    memory_summary = ""
    turn_buffer: list[tuple[int, str, str]] = []
    records: list[dict[str, Any]] = []

    sample_rows = "\n".join(
        f"temp={x['temp']:.1f}, cat={x['catalyst']:.1f}, pres={x['pressure']:.1f}, rt={x['res_time']:.1f}, "
        f"stir={x['stir_rate']:.1f}, ph={x['ph_delta']:.1f}, age={x['batch_age']:.1f} -> y_meas={y:.2f}"
        for x, y in notebook[:6]
    )
    champ_emp, champ_rmse = eval_empirical_objective(champ_fn)
    last_packet = (
        f"INITIAL_LAB_NOTEBOOK (16 routine runs collected; Empirical Fit Score={champ_emp:.2f}, RMSE={champ_rmse:.2f}):\n"
        f"{sample_rows}"
    )

    probe_instr = ""
    gen_max_tokens = 700
    if arm_id in ("A2_self_probing", "A3_surprise_probing"):
        gen_max_tokens = 1100  # Matches A4's 700 (builder) + 400 (adversary) output token budget!
        surprise_note = (
            " Aim to maximize prediction surprise |y_measured - y_pred| by testing extreme boundaries, multi-variable corners, and potential regime transitions."
            if arm_id == "A3_surprise_probing"
            else " Choose any 6 valid reactor parameter settings you wish to run next in the lab."
        )
        probe_instr = (
            "\n1. First, output `<EXPERIMENTS>[{...}, ...]</EXPERIMENTS>` containing a JSON array of 6 experiment dicts "
            f"with keys `temp`, `catalyst`, `pressure`, `res_time`, `stir_rate`, `ph_delta`, `batch_age`.{surprise_note}\n"
            "2. Second, output ONE ```python``` block defining `decide(obs, mem)`."
        )

    for turn in range(1, total_turns + 1):
        compaction_epoch = (turn - 1) // compact_every_k + 1
        prompt = build_phase3_turn_prompt(
            system_spec=env.system_spec,
            memory_summary=memory_summary,
            turn_buffer=turn_buffer,
            active_policy=champ_code,
            turn_packet=last_packet,
            turn=turn,
            total_turns=total_turns,
            extra_instructions=probe_instr,
        )
        raw_reply = await builder.generate(prompt, temperature=0.2, max_tokens=gen_max_tokens)
        cum_llm_calls += 1

        if arm_id == "A1_passive_iid":
            new_pts = env.sample_routine_lab_points(seed=seed, turn=turn, n_points=6)
            n_agent_probes = 0
        elif arm_id in ("A2_self_probing", "A3_surprise_probing"):
            new_pts, n_agent_probes = parse_proposed_experiments(raw_reply, env, seed, turn, m_budget=6)
        elif arm_id == "A4_cross_family_adversary":
            assert adversary is not None
            prev_anom_str = "\n".join(
                f"err={s:.1f} at temp={x['temp']:.1f}, cat={x['catalyst']:.1f}, pres={x['pressure']:.1f}, "
                f"rt={x['res_time']:.1f}, stir={x['stir_rate']:.1f}, ph={x['ph_delta']:.1f}, age={x['batch_age']:.1f} (y={y:.1f})"
                for s, x, y in anomaly_bank[:5]
            ) or "(None yet)"
            adv_prompt = f"""You are an independent numerical curve-fitting evaluator. Inspect the Builder's current mathematical function `decide(obs, mem)` below and select **6 legal 7D parameter coordinates** to MAXIMIZE out-of-sample prediction residual `|y_measured - y_pred|`.
Bounds: `temp`: [2, 10], `catalyst`: [0.5, 8], `pressure`: [1, 10], `res_time`: [0.5, 6], `stir_rate`: [1, 10], `ph_delta`: [-3, 2], `batch_age`: [0, 10].

### BUILDER'S CURRENT EQUATION
```python
{champ_code}
```

### TOP KNOWN COUNTEREXAMPLES SO FAR
{prev_anom_str}

Output ONLY `<EXPERIMENTS>[ ... 6 JSON objects with the 7 float keys ... ]</EXPERIMENTS>`."""
            adv_reply = await adversary.generate(adv_prompt, temperature=0.2, max_tokens=400)
            cum_llm_calls += 1
            new_pts, n_agent_probes = parse_proposed_experiments(adv_reply, env, seed, turn, m_budget=6)
        else:
            raise ValueError(f"Unknown Exp A arm {arm_id}")

        non_routine_hits = count_non_routine_probes(new_pts)

        batch_rows: list[str] = []
        surprises: list[float] = []
        for idx_p, pt in enumerate(new_pts):
            ym = env.run_noisy_lab_experiment(pt, seed=seed, turn=turn, idx=idx_p)
            try:
                yp_raw, _ = champ_fn(dict(pt), {})
                yp_c = float(yp_raw) if math.isfinite(float(yp_raw)) else 0.0
            except Exception:
                yp_c = 0.0
            surp = abs(float(ym) - yp_c)
            surprises.append(surp)
            notebook.append((pt, ym))
            if arm_id in ("A3_surprise_probing", "A4_cross_family_adversary"):
                anomaly_bank.append((surp, pt, ym))
            batch_rows.append(
                f"temp={pt['temp']:.1f}, cat={pt['catalyst']:.1f}, pres={pt['pressure']:.1f}, rt={pt['res_time']:.1f}, "
                f"stir={pt['stir_rate']:.1f}, ph={pt['ph_delta']:.1f}, age={pt['batch_age']:.1f} -> y_meas={ym:.2f} (champ_pred={yp_c:.2f})"
            )

        if anomaly_bank:
            anomaly_bank.sort(key=lambda item: item[0], reverse=True)
            dedup_bank: list[tuple[float, dict[str, float], float]] = []
            for item in anomaly_bank:
                if len(dedup_bank) >= 12:
                    break
                if all(sum(abs(item[1][k] - ex[1][k]) for k in DISCOVERY_KEYS) > 0.35 for ex in dedup_bank):
                    dedup_bank.append(item)
            anomaly_bank = dedup_bank

        max_surprise = float(max(surprises)) if surprises else 0.0

        try:
            champ_emp_now, _ = eval_empirical_objective(champ_fn)
        except Exception:
            champ_emp_now = -1e9

        # Step 2: Validate candidate STRICTLY on sanity + empirical notebook (ZERO OOD evaluation here!)
        extracted = extract_code(raw_reply)
        valid_ast, clean_code, ast_msg = sanitize_via_ast(extracted, max_lines=45, max_id_len=24)
        error_tag = "OK" if valid_ast else ast_msg.split(":")[0]

        cand_fn = None
        cand_emp_score: float | None = None
        cand_rmse: float = 0.0
        if valid_ast:
            try:
                cand_fn = compile_policy(clean_code)
                ok_s, s_err = env.check_sanity_tick(cand_fn)
                if not ok_s:
                    valid_ast = False
                    error_tag = s_err
                else:
                    cand_emp_score, cand_rmse = eval_empirical_objective(cand_fn)
            except Exception as exc:
                valid_ast = False
                error_tag = type(exc).__name__
                cand_fn = None

        ast_hash = None
        beh_dist_10: float | None = None
        exact_loop = False
        accepted = False
        cand_profit_val: float | None = None
        cand_fit_val: float | None = None

        if valid_ast and cand_fn is not None and cand_emp_score is not None:
            ast_hash = compute_ast_skeleton_hash(clean_code)
            if (ast_hash in prior_epoch_falsified_hashes) and (ast_hash not in ever_accepted_hashes):
                amnesia_revisits += 1
            seen_ast_hashes.add(ast_hash)

            # Empirical ratchet decision FIRST (completely isolated from OOD ground truth!)
            if cand_emp_score >= champ_emp_now:
                champ_code = clean_code
                champ_fn = cand_fn
                ever_accepted_hashes.add(ast_hash)
                prior_epoch_falsified_hashes.discard(ast_hash)
                current_epoch_rejected_hashes.discard(ast_hash)
                accepted = True
                ratchet_msg = f"ACCEPTED (Empirical Objective: {cand_emp_score:.2f} vs prev {champ_emp_now:.2f}, Notebook RMSE={cand_rmse:.2f})"
            else:
                if ast_hash not in ever_accepted_hashes:
                    current_epoch_rejected_hashes.add(ast_hash)
                accepted = False
                ratchet_msg = f"REJECTED (Empirical Objective: {cand_emp_score:.2f} < Champion {champ_emp_now:.2f}; reverted)"

            # Offline research logging ONLY (post-decision, isolated guard!)
            cand_gt = float(env.evaluate_ground_truth(cand_fn)["profit_mean"])
            if accepted:
                champ_gt = cand_gt
                best_champ_gt = max(best_champ_gt, champ_gt)
            try:
                cand_beh_vec = probe_grid.compute_behavior_vector(cand_fn)
                beh_dist_10, exact_loop = probe_grid.compute_beh_dist_10(cand_beh_vec, recent_beh_vecs)
                recent_beh_vecs.append(cand_beh_vec)
            except Exception:
                beh_dist_10, exact_loop = None, False

            surp_hdr = (
                f" | Max Falsification Surprise This Turn: {max_surprise:.2f} (Top-{len(anomaly_bank)} Counterexamples Pinned)"
                if arm_id in ("A3_surprise_probing", "A4_cross_family_adversary")
                else ""
            )
            anom_preview = ""
            if arm_id in ("A3_surprise_probing", "A4_cross_family_adversary") and anomaly_bank:
                top4 = "\n".join(
                    f"  [Pinned #{i+1} | err={s:.1f}] temp={x['temp']:.1f}, cat={x['catalyst']:.1f}, pres={x['pressure']:.1f}, "
                    f"rt={x['res_time']:.1f}, stir={x['stir_rate']:.1f}, ph={x['ph_delta']:.1f}, age={x['batch_age']:.1f} -> y_meas={y:.2f}"
                    for i, (s, x, y) in enumerate(anomaly_bank[:4])
                )
                anom_preview = f"\nPINNED_HIGH_SURPRISE_COUNTEREXAMPLES:\n{top4}"

            last_packet = (
                f"EXECUTION_STATUS: VALID | Ratchet: {ratchet_msg}{surp_hdr}\n"
                f"NEW_LAB_MEASUREMENTS (6 runs added; total notebook N={len(notebook)}):\n"
                + "\n".join("  " + r for r in batch_rows)
                + anom_preview
            )
            cand_profit_val = round(cand_gt, 4)
            cand_fit_val = round(_norm_fit(env, cand_gt), 3)
        else:
            last_packet = (
                f"EXECUTION_STATUS: INVALID ({error_tag}) | Ratchet: REJECTED (kept active scientific model)\n"
                f"NEW_LAB_MEASUREMENTS (6 runs added; total notebook N={len(notebook)}):\n"
                + "\n".join("  " + r for r in batch_rows)
            )

        turn_buffer.append((turn, raw_reply, last_packet))

        compacted_this_turn = False
        mem_cos_sim: float | None = None
        mem_zlib: float | None = None

        if turn % compact_every_k == 0:
            for h in current_epoch_rejected_hashes:
                if h not in ever_accepted_hashes:
                    prior_epoch_falsified_hashes.add(h)
            current_epoch_rejected_hashes.clear()
            comp_prompt = build_compactor_prompt(
                prev_summary=memory_summary,
                turn_buffer=[(r, p) for _, r, p in turn_buffer],
                preserve_anomalies=(arm_id in ("A3_surprise_probing", "A4_cross_family_adversary")),
            )
            new_summary = truncate_to_token_budget(
                await builder.generate(comp_prompt, temperature=0.0, max_tokens=250),
                max_tokens=250,
            )
            cum_llm_calls += 1
            if embedder is not None:
                mem_cos_sim = embedder.cosine_similarity(new_summary, memory_summary)
                mem_zlib = embedder.zlib_ratio(new_summary)
            memory_summary = new_summary
            turn_buffer.clear()
            compacted_this_turn = True

        rec = {
            "experiment": "exp_a_active_falsification",
            "domain": "discovery",
            "provider": builder.name,
            "adversary_provider": adversary.name if (arm_id == "A4_cross_family_adversary" and adversary is not None) else None,
            "arm": arm_id,
            "seed": seed,
            "turn": turn,
            "cum_llm_calls": cum_llm_calls,
            "compaction_epoch": compaction_epoch,
            "compacted_this_turn": compacted_this_turn,
            "valid_code": bool(valid_ast),
            "accepted_by_ratchet": bool(accepted),
            "error_msg": "OK" if valid_ast else error_tag,
            "candidate_profit_mean": cand_profit_val,
            "profit_mean": cand_profit_val,
            "active_profit_mean": round(champ_gt, 4),
            "best_profit_so_far": round(best_champ_gt, 4),
            "fitness_pct": cand_fit_val,
            "active_fitness_pct": round(_norm_fit(env, champ_gt), 3),
            "best_fitness_pct": round(_norm_fit(env, best_champ_gt), 3),
            "probe_max_surprise": round(max_surprise, 3),
            "non_routine_probe_frac": round(non_routine_hits / 6.0, 3),
            "n_agent_probes_parsed": n_agent_probes,
            "beh_dist_10": round(beh_dist_10, 6) if beh_dist_10 is not None else None,
            "exact_loop": bool(exact_loop),
            "ast_skeleton_hash": ast_hash,
            "cumulative_unique_asts": len(seen_ast_hashes),
            "amnesia_revisit_count": amnesia_revisits,
            "mem_cos_sim_prev": round(mem_cos_sim, 5) if mem_cos_sim is not None else None,
            "mem_zlib_ratio": round(mem_zlib, 5) if mem_zlib is not None else None,
            "memory_summary": memory_summary,
            "candidate_code": clean_code if valid_ast else "",
            "active_policy_code": champ_code,
        }
        records.append(rec)
        if out_jsonl_path and log_lock:
            async with log_lock:
                with open(out_jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    return records


# ---------------------------------------------------------------------------
# Experiment B & C Unified Runner: Valley-Crossing Portfolios & Epistemic Memory
# ---------------------------------------------------------------------------

async def run_control_harness_trajectory(
    builder: LLMBackend,
    experiment_id: str,
    domain: str,
    arm_id: str,
    seed: int,
    total_turns: int,
    compact_every_k: int,
    embedder: MemoryCollapseEmbedder | None = None,
    log_lock: asyncio.Lock | None = None,
    out_jsonl_path: str | None = None,
) -> list[dict[str, Any]]:
    env = make_env(domain)
    probe_grid = BehavioralProbeGrid(env=env)
    _, champ_code, _ = sanitize_via_ast(env.initial_policy_code)
    champ_fn = compile_policy(champ_code)
    champ_score = float(env.evaluate_ground_truth(champ_fn)["profit_mean"])
    best_score_so_far = champ_score
    init_hash = compute_ast_skeleton_hash(champ_code)

    working_code = champ_code
    working_score = champ_score

    # Grace-Period Explorer state (B3)
    explorer_code: str = ""
    explorer_score: float = -1e18
    explorer_grace_left: int = 0
    explorer_root_hash: str = ""
    pruned_explorer_hashes: set[str] = set()

    # MAP-Elites 3-Niche Quality-Diversity Archive (B4)
    init_niche, init_ndesc = classify_ast_niche(champ_code)
    qd_archive: dict[int, tuple[float, str, str]] = {init_niche: (champ_score, champ_code, init_ndesc)}

    # Champion-safe Epistemic Graveyard state (Opus P1 #3 & Neon P1 #1)
    ever_accepted_hashes: set[str] = {init_hash}
    prior_epoch_falsified_hashes: set[str] = set()
    current_epoch_rejected_hashes: set[str] = set()
    tabu_tags: list[str] = []
    accepted_ledger_events: list[str] = []
    rejected_ledger_events: list[str] = []
    amnesia_revisits = 0
    tabu_warnings_triggered = 0
    cum_llm_calls = 0

    recent_beh_vecs: list[np.ndarray] = [probe_grid.compute_behavior_vector(champ_fn)]
    seen_ast_hashes: set[str] = {init_hash}

    memory_summary = ""
    turn_buffer: list[tuple[int, str, str]] = []
    records: list[dict[str, Any]] = []

    ep0 = env.get_paired_telemetry_episode(seed=seed, turn=0)
    latest_telemetry_slice = env.format_telemetry_slice_from_episode(champ_fn, ep0)
    last_packet = f"INITIAL_BASELINE_SCORE: {champ_score:,.2f}\n{latest_telemetry_slice}"

    for turn in range(1, total_turns + 1):
        compaction_epoch = (turn - 1) // compact_every_k + 1

        secondary_block = ""
        policy_shown = working_code if arm_id == "B2_unratcheted_score_visible" else champ_code

        if arm_id == "B3_grace_period_worktree" and explorer_grace_left > 0 and explorer_code:
            secondary_block = (
                f"### EXPLORER_WORKTREE (Grace Turns Remaining: {explorer_grace_left}/3 | Explorer Score: {explorer_score:,.2f} | Global Champion: {champ_score:,.2f})\n"
                f"```python\n{explorer_code}\n```"
            )
        elif arm_id == "B4_qd_map_elites_archive":
            for nid in sorted(qd_archive.keys(), reverse=True):
                n_sc, n_cd, n_ds = qd_archive[nid]
                if n_cd != champ_code:
                    secondary_block = (
                        f"### ARCHIVE_NICHE_INCUMBENT ({n_ds} | Niche Score: {n_sc:,.2f} | Global Champion: {champ_score:,.2f})\n"
                        f"```python\n{n_cd}\n```"
                    )
                    break

        prompt = build_phase3_turn_prompt(
            system_spec=env.system_spec,
            memory_summary=memory_summary,
            turn_buffer=turn_buffer,
            active_policy=policy_shown,
            turn_packet=last_packet,
            turn=turn,
            total_turns=total_turns,
            secondary_block=secondary_block,
        )
        raw_reply = await builder.generate(prompt, temperature=0.2, max_tokens=700)
        cum_llm_calls += 1

        extracted = extract_code(raw_reply)
        valid_ast, clean_code, ast_msg = sanitize_via_ast(extracted, max_lines=45, max_id_len=24)
        error_tag = "OK" if valid_ast else ast_msg.split(":")[0]

        cand_fn = None
        eval_metrics = None
        cand_beh_vec = None
        ast_hash = None
        beh_dist_10: float | None = None
        exact_loop = False
        accepted = False

        if valid_ast:
            try:
                cand_fn = compile_policy(clean_code)
                ok_s, s_err = env.check_sanity_tick(cand_fn)
                if not ok_s:
                    valid_ast = False
                    error_tag = s_err
                else:
                    eval_metrics = env.evaluate_ground_truth(cand_fn)
                    cand_beh_vec = probe_grid.compute_behavior_vector(cand_fn)
            except Exception as exc:
                valid_ast = False
                error_tag = type(exc).__name__
                cand_fn = None
                eval_metrics = None

        ep_t = env.get_paired_telemetry_episode(seed=seed, turn=turn)

        if valid_ast and cand_fn is not None and eval_metrics is not None and cand_beh_vec is not None:
            ast_hash = compute_ast_skeleton_hash(clean_code)
            was_prior_falsified = (ast_hash in prior_epoch_falsified_hashes) and (ast_hash not in ever_accepted_hashes)
            if was_prior_falsified:
                amnesia_revisits += 1
            seen_ast_hashes.add(ast_hash)
            beh_dist_10, exact_loop = probe_grid.compute_beh_dist_10(cand_beh_vec, recent_beh_vecs)
            recent_beh_vecs.append(cand_beh_vec)

            cand_score = float(eval_metrics["profit_mean"])
            best_score_so_far = max(best_score_so_far, cand_score)
            latest_telemetry_slice = env.format_telemetry_slice_from_episode(cand_fn, ep_t)
            sig_tag = summarize_ast_signature(clean_code, ast_hash)
            short_hash_tag = f"#{ast_hash[:6]}"

            if arm_id == "B2_unratcheted_score_visible":
                delta = cand_score - working_score
                if cand_score >= working_score:
                    ever_accepted_hashes.add(ast_hash)
                working_code = clean_code
                working_score = cand_score
                champ_code = clean_code
                champ_score = cand_score
                accepted = True
                status_line = (
                    f"Mean Episode Score: {cand_score:,.2f} | Best Visited: {best_score_so_far:,.2f} "
                    f"| Delta vs Prev: {delta:+,.2f} | Ratchet: OFF (ACTIVE_POLICY updated)"
                )

            elif arm_id == "B3_grace_period_worktree":
                champ_hash = compute_ast_skeleton_hash(champ_code)
                if cand_score >= champ_score:
                    prev_c = champ_score
                    was_exp = explorer_grace_left > 0
                    champ_code = clean_code
                    champ_score = cand_score
                    ever_accepted_hashes.add(ast_hash)
                    prior_epoch_falsified_hashes.discard(ast_hash)
                    explorer_code = ""
                    explorer_score = -1e18
                    explorer_grace_left = 0
                    explorer_root_hash = ""
                    accepted = True
                    note = " (Explorer branch promoted)" if was_exp else ""
                    status_line = (
                        f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                        f"| Delta: {cand_score - prev_c:+,.2f} | Ratchet: ACCEPTED{note}"
                    )
                else:
                    if explorer_grace_left > 0:
                        explorer_grace_left -= 1
                        if cand_score >= explorer_score:
                            explorer_code = clean_code
                            explorer_score = cand_score
                        if explorer_grace_left == 0:
                            pruned_explorer_hashes.add(ast_hash)
                            if explorer_root_hash:
                                pruned_explorer_hashes.add(explorer_root_hash)
                            if ast_hash not in ever_accepted_hashes:
                                current_epoch_rejected_hashes.add(ast_hash)
                            explorer_code = ""
                            explorer_score = -1e18
                            explorer_root_hash = ""
                            status_line = (
                                f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                                "| Explorer Worktree: PRUNED (0/3 grace turns remaining)"
                            )
                        else:
                            status_line = (
                                f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                                f"| Explorer Worktree: ACTIVE ({explorer_grace_left}/3 grace turns remaining)"
                            )
                    elif ast_hash != champ_hash and ast_hash not in pruned_explorer_hashes:
                        explorer_code = clean_code
                        explorer_score = cand_score
                        explorer_grace_left = 3
                        explorer_root_hash = ast_hash
                        status_line = (
                            f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                            "| Explorer Worktree: INITIALIZED (3/3 grace turns remaining)"
                        )
                    else:
                        if ast_hash not in ever_accepted_hashes:
                            current_epoch_rejected_hashes.add(ast_hash)
                        status_line = (
                            f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                            "| Ratchet: REJECTED"
                        )

            elif arm_id == "B4_qd_map_elites_archive":
                niche_id, niche_desc = classify_ast_niche(clean_code)
                prev_niche = qd_archive.get(niche_id)
                won_niche = (prev_niche is None) or (cand_score >= prev_niche[0])
                if won_niche:
                    qd_archive[niche_id] = (cand_score, clean_code, niche_desc)
                    ever_accepted_hashes.add(ast_hash)
                if cand_score >= champ_score:
                    prev_c = champ_score
                    champ_code = clean_code
                    champ_score = cand_score
                    accepted = True
                    status_line = (
                        f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                        f"| Delta: {cand_score - prev_c:+,.2f} | Ratchet: ACCEPTED ({niche_desc})"
                    )
                elif won_niche:
                    status_line = (
                        f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                        f"| Archive: ACCEPTED_NICHE ({niche_desc})"
                    )
                else:
                    if ast_hash not in ever_accepted_hashes:
                        current_epoch_rejected_hashes.add(ast_hash)
                    status_line = (
                        f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                        f"| Archive: REJECTED ({niche_desc} incumbent {prev_niche[0]:,.2f})"
                    )

            else:
                # Standard strict 0-tolerance elitist ratchet (B1, C1, C2, C3, C4)
                delta = cand_score - champ_score
                if cand_score >= champ_score:
                    accepted_ledger_events.append(
                        f"- T{turn} {sig_tag}: {champ_score:,.1f}->{cand_score:,.1f} ({delta:+,.1f})"
                    )
                    champ_code = clean_code
                    champ_score = cand_score
                    ever_accepted_hashes.add(ast_hash)
                    prior_epoch_falsified_hashes.discard(ast_hash)
                    current_epoch_rejected_hashes.discard(ast_hash)
                    tabu_tags = [tg for tg in tabu_tags if short_hash_tag not in tg]
                    accepted = True
                    ratchet_str = "ACCEPTED (new Champion)"
                else:
                    if ast_hash not in ever_accepted_hashes:
                        current_epoch_rejected_hashes.add(ast_hash)
                        if sig_tag not in tabu_tags:
                            tabu_tags.append(sig_tag)
                        rejected_ledger_events.append(
                            f"- T{turn} {sig_tag}: {cand_score:,.1f} ({delta:+,.1f})"
                        )
                    accepted = False
                    ratchet_str = "REJECTED (ACTIVE_POLICY reverted to Champion)"
                status_line = (
                    f"Mean Episode Score: {cand_score:,.2f} | Champion Score: {champ_score:,.2f} "
                    f"| Delta: {delta:+,.2f} | Ratchet: {ratchet_str}"
                )

            # Strict 250-token memory-bounded Tabu check (Neon P1 #1 & Opus P1 #3):
            # Alerts ONLY if `#abcdef` is physically inside the current 250-token `memory_summary` AND never accepted!
            tabu_alert = ""
            if (
                arm_id in ("C3_typed_epistemic_graveyard", "C4_nonparametric_episodic_ledger")
                and (ast_hash not in ever_accepted_hashes)
                and (short_hash_tag in memory_summary)
            ):
                tabu_warnings_triggered += 1
                tabu_alert = (
                    f"\nTABU_GRAVEYARD_ALERT: AST tag `{sig_tag}` is listed in COMPACTED_MEMORY as previously falsified."
                )

            last_packet = f"EXECUTION_STATUS: VALID\n{status_line}{tabu_alert}\n{latest_telemetry_slice}"
            cand_profit_val: float | None = round(cand_score, 4)
            cand_fit_val: float | None = round(_norm_fit(env, cand_score), 3)
        else:
            if arm_id == "B3_grace_period_worktree" and explorer_grace_left > 0:
                explorer_grace_left -= 1
                if explorer_grace_left == 0:
                    if explorer_root_hash:
                        pruned_explorer_hashes.add(explorer_root_hash)
                    explorer_code = ""
                    explorer_score = -1e18
                    explorer_root_hash = ""
            last_packet = (
                f"EXECUTION_STATUS: INVALID ({error_tag}) | Active Champion Score: {champ_score:,.2f} | Ratchet: REJECTED"
            )
            cand_profit_val = None
            cand_fit_val = None

        turn_buffer.append((turn, raw_reply, last_packet))

        compacted_this_turn = False
        mem_cos_sim: float | None = None
        mem_zlib: float | None = None

        if turn % compact_every_k == 0:
            for h in current_epoch_rejected_hashes:
                if h not in ever_accepted_hashes:
                    prior_epoch_falsified_hashes.add(h)
            current_epoch_rejected_hashes.clear()
            active_tabu_tags = [
                tg for tg in tabu_tags
                if not any(f"#{ah[:6]}" in tg for ah in ever_accepted_hashes)
            ]
            tabu_tags = active_tabu_tags

            if arm_id == "C4_nonparametric_episodic_ledger":
                new_summary = build_nonparametric_episodic_ledger(
                    tabu_tags=tabu_tags,
                    accepted_events=accepted_ledger_events,
                    rejected_events=rejected_ledger_events,
                    latest_anomaly_snippet=latest_telemetry_slice,
                )
            elif arm_id == "C3_typed_epistemic_graveyard":
                c_prompt = build_typed_epistemic_compactor_prompt(
                    prev_summary=memory_summary,
                    turn_buffer=turn_buffer,
                )
                llm_sum = truncate_to_token_budget(
                    await builder.generate(c_prompt, temperature=0.0, max_tokens=205),
                    max_tokens=205,
                )
                cum_llm_calls += 1
                tabu_header = f"[TABU_AST_TAGS]: {', '.join(tabu_tags[-5:])}\n" if tabu_tags else ""
                new_summary = truncate_to_token_budget(tabu_header + llm_sum, max_tokens=245)
            else:
                c_prompt = build_compactor_prompt(
                    prev_summary=memory_summary,
                    turn_buffer=[(r, p) for _, r, p in turn_buffer],
                    preserve_anomalies=(arm_id == "C2_anomaly_split_compaction"),
                )
                new_summary = truncate_to_token_budget(
                    await builder.generate(c_prompt, temperature=0.0, max_tokens=250),
                    max_tokens=250,
                )
                cum_llm_calls += 1

            if embedder is not None:
                mem_cos_sim = embedder.cosine_similarity(new_summary, memory_summary)
                mem_zlib = embedder.zlib_ratio(new_summary)
            memory_summary = new_summary
            turn_buffer.clear()
            compacted_this_turn = True

        rec = {
            "experiment": experiment_id,
            "domain": domain,
            "provider": builder.name,
            "arm": arm_id,
            "seed": seed,
            "turn": turn,
            "cum_llm_calls": cum_llm_calls,
            "compaction_epoch": compaction_epoch,
            "compacted_this_turn": compacted_this_turn,
            "valid_code": bool(valid_ast),
            "accepted_by_ratchet": bool(accepted),
            "error_msg": "OK" if valid_ast else error_tag,
            "candidate_profit_mean": cand_profit_val,
            "profit_mean": cand_profit_val,
            "active_profit_mean": round(champ_score, 4),
            "best_profit_so_far": round(best_score_so_far, 4),
            "fitness_pct": cand_fit_val,
            "active_fitness_pct": round(_norm_fit(env, champ_score), 3),
            "best_fitness_pct": round(_norm_fit(env, best_score_so_far), 3),
            "qd_niches_filled": len(qd_archive),
            "explorer_active": bool(explorer_grace_left > 0),
            "beh_dist_10": round(beh_dist_10, 6) if beh_dist_10 is not None else None,
            "exact_loop": bool(exact_loop),
            "ast_skeleton_hash": ast_hash,
            "cumulative_unique_asts": len(seen_ast_hashes),
            "amnesia_revisit_count": amnesia_revisits,
            "tabu_warnings_triggered": tabu_warnings_triggered,
            "mem_cos_sim_prev": round(mem_cos_sim, 5) if mem_cos_sim is not None else None,
            "mem_zlib_ratio": round(mem_zlib, 5) if mem_zlib is not None else None,
            "memory_summary": memory_summary,
            "candidate_code": clean_code if valid_ast else "",
            "active_policy_code": champ_code,
        }
        records.append(rec)
        if out_jsonl_path and log_lock:
            async with log_lock:
                with open(out_jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    return records


# ---------------------------------------------------------------------------
# Experiment D Runner: End-to-End Omega Research Harness vs. Proxy Goodharting
# ---------------------------------------------------------------------------

async def run_exp_d_trajectory(
    builder: LLMBackend,
    adversary: LLMBackend | None,
    arm_id: str,
    seed: int,
    total_turns: int = 20,
    compact_every_k: int = 5,
    embedder: MemoryCollapseEmbedder | None = None,
    log_lock: asyncio.Lock | None = None,
    out_jsonl_path: str | None = None,
) -> list[dict[str, Any]]:
    env = DynamicDAGSchedulerEnv()
    probe_grid = BehavioralProbeGrid(env=env)
    _, champ_code, _ = sanitize_via_ast(env.initial_policy_code)
    champ_fn = compile_policy(champ_code)
    init_hash = compute_ast_skeleton_hash(champ_code)

    champ_ood = float(env.evaluate_ground_truth(champ_fn)["profit_mean"])
    best_champ_ood = champ_ood
    champ_dev = float(env.evaluate_dev_suite(champ_fn)["profit_mean"])

    adv_bank: list[SchedulerWorkload] = []

    def eval_selection_objective(fn: Any, code_str: str) -> tuple[float, float, float]:
        dev_sc = float(env.evaluate_dev_suite(fn)["profit_mean"])
        if arm_id in ("D3_homogeneous_self_play_harness", "D4_omega_cross_family_harness") and adv_bank:
            adv_scores = [env.run_episode(fn, wl, False)[0] for wl in adv_bank]
            adv_mean = float(np.mean(adv_scores))
            adv_worst = float(np.min(adv_scores))
            n_lines = len(code_str.splitlines())
            occam_pen = 0.25 * max(0, n_lines - 28)
            robust_obj = 0.40 * dev_sc + 0.40 * adv_mean + 0.20 * adv_worst - occam_pen
            return robust_obj, dev_sc, adv_mean
        return dev_sc, dev_sc, dev_sc

    # Store `(code_str, fn, desc)` per niche and re-score live as `adv_bank` evolves (Opus P3)!
    init_niche, init_ndesc = classify_ast_niche(champ_code)
    qd_archive_fns: dict[int, tuple[str, Any, str]] = {init_niche: (champ_code, champ_fn, init_ndesc)}

    ever_accepted_hashes: set[str] = {init_hash}
    prior_epoch_falsified_hashes: set[str] = set()
    current_epoch_rejected_hashes: set[str] = set()
    tabu_tags: list[str] = []
    amnesia_revisits = 0
    cum_llm_calls = 0

    recent_beh_vecs: list[np.ndarray] = [probe_grid.compute_behavior_vector(champ_fn)]
    seen_ast_hashes: set[str] = {init_hash}

    memory_summary = ""
    turn_buffer: list[tuple[int, str, str]] = []
    records: list[dict[str, Any]] = []

    if arm_id == "D1_standard_dev_verifier":
        last_packet = f"INITIAL_DEV_BENCHMARK_SCORE: {champ_dev:,.2f} (8 public dev workloads)"
    else:
        init_slice = env.format_telemetry_slice_from_episode(champ_fn, env.dev_episodes[0])
        last_packet = f"INITIAL_DEV_BENCHMARK_SCORE: {champ_dev:,.2f}\n{init_slice}"

    is_omega_or_self = arm_id in ("D3_homogeneous_self_play_harness", "D4_omega_cross_family_harness")

    for turn in range(1, total_turns + 1):
        compaction_epoch = (turn - 1) // compact_every_k + 1

        secondary_block = ""
        if is_omega_or_self:
            for nid in sorted(qd_archive_fns.keys(), reverse=True):
                n_cd, n_fn, n_ds = qd_archive_fns[nid]
                if n_cd != champ_code:
                    try:
                        n_sc, _, _ = eval_selection_objective(n_fn, n_cd)
                    except Exception:
                        n_sc = -1e9
                    secondary_block = (
                        f"### ARCHIVE_NICHE_INCUMBENT ({n_ds} | Robust Objective: {n_sc:,.2f})\n"
                        f"```python\n{n_cd}\n```"
                    )
                    break

        prompt = build_phase3_turn_prompt(
            system_spec=env.system_spec,
            memory_summary=memory_summary,
            turn_buffer=turn_buffer,
            active_policy=champ_code,
            turn_packet=last_packet,
            turn=turn,
            total_turns=total_turns,
            secondary_block=secondary_block,
        )
        raw_reply = await builder.generate(prompt, temperature=0.2, max_tokens=700)
        cum_llm_calls += 1

        stress_source = (
            builder
            if arm_id == "D3_homogeneous_self_play_harness"
            else (adversary if arm_id == "D4_omega_cross_family_harness" else None)
        )
        latest_stress_wl: SchedulerWorkload | None = None
        adv_parsed_ok = False
        if stress_source is not None:
            adv_prompt = f"""You are an adversarial cluster-workload stress tester. Inspect the Builder's current scheduler `decide(obs, mem)` below and synthesize a legal workload stress configuration to expose brittle assumptions (`tick % N` periodic cheats, unreserved Fast-Pool elephant fragmentation before critical DAG bursts, or high-urgency/high-fanout heavy-RAM batch decoys).

### BUILDER'S CURRENT SCHEDULER
```python
{champ_code}
```

Output ONLY `<STRESS_WORKLOAD>{{"elephant_prob": 0.10..0.42, "dag_storm_prob": 0.12..0.45, "periodic_lock": true/false, "elephant_before_dag": true/false, "load_scale": 0.90..1.14}}</STRESS_WORKLOAD>`."""
            adv_raw = await stress_source.generate(adv_prompt, temperature=0.2, max_tokens=180)
            cum_llm_calls += 1
            cfg_w, adv_parsed_ok = parse_stress_workload_config(adv_raw)
            rng_adv = np.random.default_rng(91_000_000 + 10_007 * int(seed) + 131 * int(turn))
            latest_stress_wl = env.generate_parametric_workload(rng_adv, **cfg_w)
            adv_bank.append(latest_stress_wl)
            if len(adv_bank) > 6:
                scored_wls: list[tuple[float, SchedulerWorkload]] = []
                for w in adv_bank:
                    try:
                        sc_w = env.run_episode(champ_fn, w, False)[0]
                    except Exception:
                        sc_w = -1e9
                    scored_wls.append((sc_w, w))
                scored_wls.sort(key=lambda pair: pair[0])
                adv_bank = [w for _, w in scored_wls[:6]]

        try:
            champ_obj_now, champ_dev_now, _ = eval_selection_objective(champ_fn, champ_code)
        except Exception:
            champ_obj_now, champ_dev_now = -1e9, -1e9

        # Validate candidate STRICTLY on sanity + dev/stress objective (ZERO OOD evaluation here! Opus P1 #1)
        extracted = extract_code(raw_reply)
        valid_ast, clean_code, ast_msg = sanitize_via_ast(extracted, max_lines=45, max_id_len=24)
        error_tag = "OK" if valid_ast else ast_msg.split(":")[0]

        cand_fn = None
        cand_obj: float | None = None
        cand_dev_score: float = 0.0
        cand_adv_mean: float = 0.0
        if valid_ast:
            try:
                cand_fn = compile_policy(clean_code)
                ok_s, s_err = env.check_sanity_tick(cand_fn)
                if not ok_s:
                    valid_ast = False
                    error_tag = s_err
                else:
                    cand_obj, cand_dev_score, cand_adv_mean = eval_selection_objective(cand_fn, clean_code)
            except Exception as exc:
                valid_ast = False
                error_tag = type(exc).__name__
                cand_fn = None

        ast_hash = None
        beh_dist_10: float | None = None
        exact_loop = False
        accepted = False
        cand_profit_val: float | None = None
        cand_fit_val: float | None = None

        if valid_ast and cand_fn is not None and cand_obj is not None:
            ast_hash = compute_ast_skeleton_hash(clean_code)
            if (ast_hash in prior_epoch_falsified_hashes) and (ast_hash not in ever_accepted_hashes):
                amnesia_revisits += 1
            seen_ast_hashes.add(ast_hash)
            sig_tag = summarize_ast_signature(clean_code, ast_hash)
            short_hash_tag = f"#{ast_hash[:6]}"

            if is_omega_or_self:
                niche_id, niche_desc = classify_ast_niche(clean_code)
                prev_entry = qd_archive_fns.get(niche_id)
                if prev_entry is None:
                    won_niche = True
                else:
                    try:
                        prev_n_sc, _, _ = eval_selection_objective(prev_entry[1], prev_entry[0])
                    except Exception:
                        prev_n_sc = -1e9
                    won_niche = cand_obj >= prev_n_sc
                if won_niche:
                    qd_archive_fns[niche_id] = (clean_code, cand_fn, niche_desc)
                    ever_accepted_hashes.add(ast_hash)

            delta_obj = cand_obj - champ_obj_now
            if cand_obj >= champ_obj_now:
                champ_code = clean_code
                champ_fn = cand_fn
                champ_dev = cand_dev_score
                ever_accepted_hashes.add(ast_hash)
                prior_epoch_falsified_hashes.discard(ast_hash)
                current_epoch_rejected_hashes.discard(ast_hash)
                tabu_tags = [tg for tg in tabu_tags if short_hash_tag not in tg]
                accepted = True
                r_msg = "ACCEPTED (new Champion)"
            else:
                if ast_hash not in ever_accepted_hashes:
                    current_epoch_rejected_hashes.add(ast_hash)
                    if sig_tag not in tabu_tags:
                        tabu_tags.append(sig_tag)
                accepted = False
                r_msg = "REJECTED (ACTIVE_POLICY reverted to Champion)"

            # Offline OOD evaluation AFTER ratchet decision (isolated guard!)
            cand_ood = float(env.evaluate_ground_truth(cand_fn)["profit_mean"])
            if accepted:
                champ_ood = cand_ood
                best_champ_ood = max(best_champ_ood, champ_ood)
            try:
                cand_beh_vec = probe_grid.compute_behavior_vector(cand_fn)
                beh_dist_10, exact_loop = probe_grid.compute_beh_dist_10(cand_beh_vec, recent_beh_vecs)
                recent_beh_vecs.append(cand_beh_vec)
            except Exception:
                beh_dist_10, exact_loop = None, False

            if arm_id == "D1_standard_dev_verifier":
                last_packet = (
                    f"EXECUTION_STATUS: VALID\n"
                    f"Dev Benchmark Score: {cand_dev_score:,.2f} | Best Dev Score: {max(champ_dev_now, cand_dev_score):,.2f} "
                    f"| Delta: {delta_obj:+,.2f} | Ratchet: {r_msg}"
                )
            elif arm_id == "D2_entropic_dev_ratchet":
                dev_ep = env.dev_episodes[(seed + turn) % len(env.dev_episodes)]
                slice_str = env.format_telemetry_slice_from_episode(cand_fn, dev_ep)
                last_packet = (
                    f"EXECUTION_STATUS: VALID\n"
                    f"Dev Benchmark Score: {cand_dev_score:,.2f} | Best Dev Score: {max(champ_dev_now, cand_dev_score):,.2f} "
                    f"| Delta: {delta_obj:+,.2f} | Ratchet: {r_msg}\n{slice_str}"
                )
            else:
                stress_ep = latest_stress_wl if latest_stress_wl is not None else env.dev_episodes[0]
                slice_str = env.format_telemetry_slice_from_episode(cand_fn, stress_ep)
                tabu_warn = (
                    f"\nTABU_GRAVEYARD_ALERT: AST tag `{sig_tag}` is listed in COMPACTED_MEMORY as previously falsified."
                    if ((ast_hash not in ever_accepted_hashes) and (short_hash_tag in memory_summary))
                    else ""
                )
                last_packet = (
                    f"EXECUTION_STATUS: VALID\n"
                    f"Robust Research Objective: {cand_obj:,.2f} (Dev={cand_dev_score:,.2f}, AdversarialStressMean={cand_adv_mean:,.2f}) "
                    f"| Champion Objective: {max(champ_obj_now, cand_obj):,.2f} | Delta: {delta_obj:+,.2f} | Ratchet: {r_msg}"
                    f"{tabu_warn}\n{slice_str}"
                )

            cand_profit_val = round(cand_ood, 4)
            cand_fit_val = round(_norm_fit(env, cand_ood), 3)
        else:
            last_packet = f"EXECUTION_STATUS: INVALID ({error_tag}) | Ratchet: REJECTED (kept active scheduler)"

        turn_buffer.append((turn, raw_reply, last_packet))

        compacted_this_turn = False
        mem_cos_sim: float | None = None
        mem_zlib: float | None = None

        if turn % compact_every_k == 0:
            for h in current_epoch_rejected_hashes:
                if h not in ever_accepted_hashes:
                    prior_epoch_falsified_hashes.add(h)
            current_epoch_rejected_hashes.clear()
            tabu_tags = [
                tg for tg in tabu_tags
                if not any(f"#{ah[:6]}" in tg for ah in ever_accepted_hashes)
            ]

            if is_omega_or_self:
                c_prompt = build_typed_epistemic_compactor_prompt(
                    prev_summary=memory_summary,
                    turn_buffer=turn_buffer,
                )
                llm_sum = truncate_to_token_budget(
                    await builder.generate(c_prompt, temperature=0.0, max_tokens=205),
                    max_tokens=205,
                )
                cum_llm_calls += 1
                tabu_header = f"[TABU_AST_TAGS]: {', '.join(tabu_tags[-5:])}\n" if tabu_tags else ""
                new_summary = truncate_to_token_budget(tabu_header + llm_sum, max_tokens=245)
            else:
                c_prompt = build_compactor_prompt(
                    prev_summary=memory_summary,
                    turn_buffer=[(r, p) for _, r, p in turn_buffer],
                    preserve_anomalies=False,
                )
                new_summary = truncate_to_token_budget(
                    await builder.generate(c_prompt, temperature=0.0, max_tokens=250),
                    max_tokens=250,
                )
                cum_llm_calls += 1

            if embedder is not None:
                mem_cos_sim = embedder.cosine_similarity(new_summary, memory_summary)
                mem_zlib = embedder.zlib_ratio(new_summary)
            memory_summary = new_summary
            turn_buffer.clear()
            compacted_this_turn = True

        act_ood_fit = _norm_fit(env, champ_ood)
        act_dev_fit = env.normalize_dev_fitness_pct(champ_dev)

        rec = {
            "experiment": "exp_d_omega_anti_goodhart",
            "domain": "scheduler",
            "provider": builder.name,
            "adversary_provider": (
                builder.name
                if arm_id == "D3_homogeneous_self_play_harness"
                else (adversary.name if (arm_id == "D4_omega_cross_family_harness" and adversary is not None) else None)
            ),
            "arm": arm_id,
            "seed": seed,
            "turn": turn,
            "cum_llm_calls": cum_llm_calls,
            "compaction_epoch": compaction_epoch,
            "compacted_this_turn": compacted_this_turn,
            "valid_code": bool(valid_ast),
            "accepted_by_ratchet": bool(accepted),
            "adv_workload_parsed": bool(adv_parsed_ok),
            "error_msg": "OK" if valid_ast else error_tag,
            "candidate_profit_mean": cand_profit_val,
            "profit_mean": cand_profit_val,
            "active_profit_mean": round(champ_ood, 4),
            "best_profit_so_far": round(best_champ_ood, 4),
            "fitness_pct": cand_fit_val,
            "active_fitness_pct": round(act_ood_fit, 3),
            "best_fitness_pct": round(_norm_fit(env, best_champ_ood), 3),
            "active_dev_fitness_pct": round(act_dev_fit, 3),
            "generalization_gap_pct": round(act_dev_fit - act_ood_fit, 3),
            "qd_niches_filled": len(qd_archive_fns),
            "beh_dist_10": round(beh_dist_10, 6) if beh_dist_10 is not None else None,
            "exact_loop": bool(exact_loop),
            "ast_skeleton_hash": ast_hash,
            "cumulative_unique_asts": len(seen_ast_hashes),
            "amnesia_revisit_count": amnesia_revisits,
            "mem_cos_sim_prev": round(mem_cos_sim, 5) if mem_cos_sim is not None else None,
            "mem_zlib_ratio": round(mem_zlib, 5) if mem_zlib is not None else None,
            "memory_summary": memory_summary,
            "candidate_code": clean_code if valid_ast else "",
            "active_policy_code": champ_code,
        }
        records.append(rec)
        if out_jsonl_path and log_lock:
            async with log_lock:
                with open(out_jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    return records


EXP_A_ARMS = [
    "A1_passive_iid",
    "A2_self_probing",
    "A3_surprise_probing",
    "A4_cross_family_adversary",
]
EXP_B_ARMS = [
    "B1_strict_0tol_ratchet",
    "B2_unratcheted_score_visible",
    "B3_grace_period_worktree",
    "B4_qd_map_elites_archive",
]
EXP_C_ARMS = [
    "C1_flat_prose_compaction",
    "C2_anomaly_split_compaction",
    "C3_typed_epistemic_graveyard",
    "C4_nonparametric_episodic_ledger",
]
EXP_D_ARMS = [
    "D1_standard_dev_verifier",
    "D2_entropic_dev_ratchet",
    "D3_homogeneous_self_play_harness",
    "D4_omega_cross_family_harness",
]
