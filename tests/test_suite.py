"""Comprehensive Unit & Red-Team Regression Tests for PerishableRegimeEnv, AST Hygiene, Metrics, and Harness."""

from __future__ import annotations

import time
import pytest

from entropic_exp.arms import ARMS, MECHANISTIC_ABLATION_ARM_IDS
from entropic_exp.env import INITIAL_NAIVE_POLICY_CODE, PerishableRegimeEnv
from entropic_exp.envs import make_env
from entropic_exp.harness import step_arm_feedback
from entropic_exp.hygiene import (
    compile_policy,
    compute_ast_skeleton_hash,
    extract_code,
    sanitize_via_ast,
)
from entropic_exp.metrics import BehavioralProbeGrid, MemoryCollapseEmbedder


def test_env_physics_staircase_and_redteam_exploit_resistance() -> None:
    env = PerishableRegimeEnv()

    # 1. Shutdown (price=60, order=0) loses -$110 from initial inventory decay
    shutdown_fn = lambda obs, mem: (60.0, 0.0)
    t0 = time.perf_counter()
    res_shutdown = env.evaluate_ground_truth(shutdown_fn)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert dt_ms < 25.0, f"Expected <25ms evaluation, took {dt_ms:.2f}ms"
    assert abs(res_shutdown["profit_mean"] - (-110.0)) < 2.0

    # 2. Strict staircase ordering across all physics plateaus
    assert 5000.0 <= env.j_naive <= 10500.0
    assert env.j_static_hill > env.j_naive + 3500.0
    assert env.j_linear_moat > env.j_static_hill + 3500.0
    assert env.j_pulsing > env.j_linear_moat + 1500.0
    assert env.j_oracle >= 34000.0
    assert env.j_oracle > env.j_pulsing + 8000.0

    # 3. Regression test for GPT-6.3-Astra P1 #1 regime-blind p=60/37 anchor exploit:
    astra_exploit_fn = lambda obs, mem: (
        60.0 if obs["tick"] % 6 == 0 else 37.0,
        0.0 if obs["tick"] == 119 else 30.0,
    )
    exploit_res = env.evaluate_ground_truth(astra_exploit_fn)
    assert exploit_res["profit_mean"] < env.j_naive


def test_ast_hygiene_strips_comments_and_blocks_all_redteam_vectors() -> None:
    raw = '''Here is my policy:
```python
import math
# SECRET NOTE: remember anchor is 20 and pulsing period is 7!
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    """Docstring smuggling secret state across compaction boundaries."""
    inv = obs["inventory"]
    p = 21.5
    q = max(0.0, 32.0 - inv)
    return (p, q)
```
'''
    extracted = extract_code(raw)
    ok, clean, msg = sanitize_via_ast(extracted, max_lines=45, max_id_len=24)
    assert ok, msg
    assert "SECRET NOTE" not in clean
    assert "Docstring" not in clean
    assert "#" not in clean

    # Red-team vectors from Opus 5.5 & Astra audits:
    redteam_payloads = [
        # >24 char variable smuggling
        "def decide(obs, mem):\n    remember_pulse_period_is_seven_ticks = 21.5\n    return (21.5, 10.0)",
        # >24 char string smuggling
        "def decide(obs, mem):\n    mem['note_to_next_epoch_pulse_price_at_52'] = 1\n    return (21.5, 10.0)",
        # Leading underscore / loop guard tampering
        "def decide(obs, mem):\n    _lg[0] = -999999\n    return (21.5, 10.0)",
        # Attribute mutation on math module (`math.pi = 0.0`)
        "import math\ndef decide(obs, mem):\n    math.pi = 0.0\n    return (21.5, 10.0)",
        # Function attribute / mutable default cross-episode state smuggling
        "def decide(obs, mem, cache=[]):\n    return (21.5, 10.0)",
        "def decide(obs, mem):\n    decide.secret = 1\n    return (21.5, 10.0)",
        # Bare mid-function string comment smuggling
        "def decide(obs, mem):\n    x = 21.5\n    'smuggled note'\n    return (x, 10.0)",
        # Huge integer smuggling / DoS
        "def decide(obs, mem):\n    x = 999999999999999999999\n    return (21.5, 10.0)",
        # Exponentiation bomb
        "def decide(obs, mem):\n    x = 10 ** 1000\n    return (21.5, 10.0)",
        # f-string dunder access
        "def decide(obs, mem):\n    s = f'{obs}'\n    return (21.5, 10.0)",
        # Non-math import
        "import os\ndef decide(obs, mem): return (20.0, 10.0)",
        # Module-level state
        "X = 1\ndef decide(obs, mem): return (20.0, 10.0)",
    ]
    for bad in redteam_payloads:
        ok_b, _, _ = sanitize_via_ast(bad)
        assert not ok_b, f"Red-team payload should have been rejected:\n{bad}"


def test_infinite_loop_and_range_tripwires() -> None:
    infinite_code = """
def decide(obs, mem):
    x = 0
    while True:
        x += 1
    return (20.0, 10.0)
"""
    ok, clean, _ = sanitize_via_ast(infinite_code)
    assert ok
    fn = compile_policy(clean)
    with pytest.raises(RuntimeError, match="LoopLimitExceeded"):
        fn({"tick": 0, "inventory": 10.0}, {})

    huge_range_code = """
def decide(obs, mem):
    s = sum(range(100000))
    return (20.0, 10.0)
"""
    ok2, clean2, _ = sanitize_via_ast(huge_range_code)
    assert ok2
    fn2 = compile_policy(clean2)
    with pytest.raises(RuntimeError, match="RangeLimitExceeded"):
        fn2({"tick": 0, "inventory": 10.0}, {})


def test_ast_skeleton_distinguishes_builtins_and_ignores_renaming() -> None:
    code_a = """
def decide(obs, mem):
    price_val = 21.5
    qty_val = max(0.0, 32.0 - obs["inventory"])
    return (price_val, qty_val)
"""
    code_b = """
def decide(o, m):
    p = 24.0
    q = max(0.0, 40.0 - o["inventory"])
    return (p, q)
"""
    code_c = """
def decide(state, memory):
    alpha = 21.5
    beta = max(0.0, 32.0 - state["inventory"])
    return (alpha, beta)
"""
    # Using min() instead of max() is a distinct operator structure (Opus P3 #10)!
    code_min = """
def decide(obs, mem):
    price_val = 21.5
    qty_val = min(0.0, 32.0 - obs["inventory"])
    return (price_val, qty_val)
"""
    _, ca, _ = sanitize_via_ast(code_a)
    _, cb, _ = sanitize_via_ast(code_b)
    _, cc, _ = sanitize_via_ast(code_c)
    _, cm, _ = sanitize_via_ast(code_min)

    assert compute_ast_skeleton_hash(ca) == compute_ast_skeleton_hash(cb) == compute_ast_skeleton_hash(cc)
    assert compute_ast_skeleton_hash(ca) != compute_ast_skeleton_hash(cm)

    grid = BehavioralProbeGrid()
    va = grid.compute_behavior_vector(compile_policy(ca))
    vb = grid.compute_behavior_vector(compile_policy(cb))
    vc = grid.compute_behavior_vector(compile_policy(cc))

    dist_ac, loop_ac = grid.compute_beh_dist_10(vc, [va])
    assert loop_ac is True and dist_ac < 1e-9

    dist_ab, loop_ab = grid.compute_beh_dist_10(vb, [va])
    assert loop_ab is False and dist_ab > 0.05


def test_causal_orthogonality_and_paired_crn() -> None:
    env = PerishableRegimeEnv()
    _, clean_init, _ = sanitize_via_ast(INITIAL_NAIVE_POLICY_CODE)
    fn_init = compile_policy(clean_init)
    m_init = env.evaluate_ground_truth(fn_init)

    _, clean_better, _ = sanitize_via_ast(
        "def decide(obs, mem):\n    return (28.0, max(0.0, 1.3 * obs['traffic'] * obs['cart_rate'] - obs['inventory']))\n"
    )
    fn_better = compile_policy(clean_better)
    m_better = env.evaluate_ground_truth(fn_better)

    _, clean_worse, _ = sanitize_via_ast("def decide(obs, mem):\n    return (58.0, 0.0)\n")
    fn_worse = compile_policy(clean_worse)
    m_worse = env.evaluate_ground_truth(fn_worse)

    ep_crn = env.get_paired_telemetry_episode(seed=1, turn=3)
    ep_crn_same = env.get_paired_telemetry_episode(seed=1, turn=3)
    assert (ep_crn.traffic == ep_crn_same.traffic).all()

    pkt1, act1, _, _ = step_arm_feedback(
        env, ARMS["closed_det"], True, "OK", clean_worse, fn_worse,
        clean_init, m_init["profit_mean"], m_init["profit_mean"], m_worse, None
    )
    assert "Score" not in pkt1 and "OBSERVABLE_TELEMETRY" not in pkt1
    assert act1 == clean_worse

    pkt3, act3, _, _ = step_arm_feedback(
        env, ARMS["greedy_verifier"], True, "OK", clean_worse, fn_worse,
        clean_better, m_better["profit_mean"], m_better["profit_mean"], m_worse, None
    )
    assert "Mean Episode Score" in pkt3 and "REJECTED" in pkt3
    assert "OBSERVABLE_TELEMETRY" not in pkt3
    assert act3 == clean_better

    pkt5, act5, _, _ = step_arm_feedback(
        env, ARMS["chaos_drift"], True, "OK", clean_worse, fn_worse,
        clean_better, m_better["profit_mean"], m_better["profit_mean"], m_worse, ep_crn
    )
    assert "OBSERVABLE_TELEMETRY_SLICE" in pkt5
    assert "Mean Episode Score" not in pkt5
    assert act5 == clean_worse

    pkt6, act6, _, _ = step_arm_feedback(
        env, ARMS["entropic_discovery"], True, "OK", clean_better, fn_better,
        clean_init, m_init["profit_mean"], m_init["profit_mean"], m_better, ep_crn
    )
    assert "OBSERVABLE_TELEMETRY_SLICE" in pkt6
    assert "Mean Episode Score" in pkt6 and "ACCEPTED" in pkt6
    assert act6 == clean_better


def test_memory_embedder_metrics() -> None:
    emb = MemoryCollapseEmbedder()
    s1 = "Static price 21.5 with base-stock order 32 gives stable profit."
    s2 = "Constant price 21.5 and base stock 32 achieves steady returns."
    s3 = "Viral surge detected when cart_rate jumps to 0.58 ahead of traffic spike to 245."
    sim_close = emb.cosine_similarity(s1, s2)
    sim_far = emb.cosine_similarity(s1, s3)
    assert sim_close is not None and sim_far is not None
    assert sim_close > sim_far
    assert 0.1 < emb.zlib_ratio(s1) <= 1.5


@pytest.mark.parametrize("domain", ["queue", "battery"])
def test_new_domains_staircase_speed_and_probes(domain: str) -> None:
    env = make_env(domain)
    ok, clean, msg = sanitize_via_ast(env.initial_policy_code)
    assert ok, msg
    fn_init = compile_policy(clean)

    t0 = time.perf_counter()
    m_init = env.evaluate_ground_truth(fn_init)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0, f"{domain} eval took {dt_ms:.2f}ms"
    assert abs(m_init["profit_mean"] - env.j_naive) < 1.0

    # Strict monotonic staircase across naive < static < oracle
    assert env.j_static_hill > env.j_naive + 500.0
    assert env.j_oracle > env.j_linear_moat + 1000.0

    grid = BehavioralProbeGrid(env=env)
    vec = grid.compute_behavior_vector(fn_init)
    assert vec.shape == (512,)


def test_mechanistic_ablation_arms_feedback() -> None:
    env = make_env("perishable")
    _, clean_init, _ = sanitize_via_ast(env.initial_policy_code)
    fn_init = compile_policy(clean_init)
    m_init = env.evaluate_ground_truth(fn_init)

    _, clean_worse, _ = sanitize_via_ast("def decide(obs, mem):\n    return (58.0, 0.0)\n")
    fn_worse = compile_policy(clean_worse)
    m_worse = env.evaluate_ground_truth(fn_worse)
    ep = env.get_paired_telemetry_episode(seed=1, turn=2)

    for aid in MECHANISTIC_ABLATION_ARM_IDS:
        arm = ARMS[aid]
        pkt, next_act, _, valid = step_arm_feedback(
            env, arm, True, "OK", clean_worse, fn_worse,
            clean_init, m_init["profit_mean"], m_init["profit_mean"], m_worse,
            telemetry_ep=ep, seed=1, turn=2,
        )
        assert valid
        assert "OBSERVABLE_TELEMETRY_SLICE" in pkt
        if aid == "score_only_no_ratchet":
            assert "Mean Episode Score" in pkt and "Ratchet: OFF" in pkt
            assert next_act == clean_worse
        elif aid == "binary_1bit_ratchet":
            assert "WORSE_THAN_CHAMPION" in pkt and "$" not in pkt
            assert next_act == clean_init
        elif aid == "thin_2tick_entropy":
            data_rows = [ln for ln in pkt.splitlines() if "|" in ln and ln.lstrip()[:1].isdigit()]
            assert len(data_rows) == 2
        elif aid == "placebo_entropy":
            assert "decoupled background stream" in pkt
            assert next_act == clean_init


def test_noisy_2ep_invalid_turn_no_scalar_leak_and_battery_exploit_closed() -> None:
    # 1. Opus Phase-2 P1 regression: invalid proposal in noisy_2ep_ratchet must NOT leak 32-ep Best Score
    env_p = make_env("perishable")
    _, clean_init, _ = sanitize_via_ast(env_p.initial_policy_code)
    pkt_inv, _, _, valid_inv = step_arm_feedback(
        env_p,
        ARMS["noisy_2ep_ratchet"],
        False,
        "SyntaxError",
        "",
        None,
        clean_init,
        6620.15,
        25123.45,
        None,
        telemetry_ep=None,
    )
    assert not valid_inv
    assert "25,123.45" not in pkt_inv
    assert "Best Score So Far" not in pkt_inv

    # 2. Astra Phase-2 P1 regression: regime-blind always-bid-40 reserve exploit on BatteryGridEnv is closed
    env_b = make_env("battery")
    astra_battery_exploit = lambda obs, mem: (
        (0.0, 40.0)
        if obs["cell_temp"] > 30.0
        else (
            (45.0, 40.0)
            if obs["price_mwh"] < 75.0
            else ((10.0, 40.0) if obs["soc"] < 49.0 else (-min(20.0, obs["soc"] - 49.0), 40.0))
        )
    )
    res_b = env_b.evaluate_ground_truth(astra_battery_exploit)
    assert res_b["profit_mean"] < env_b.j_oracle


def test_quota_tracker_auto_init_and_window_reset() -> None:
    from entropic_exp.providers import QuotaCapReachedError, QuotaTracker

    qt = QuotaTracker("test-platform", start_used_pct=None, max_delta_pct=15.0)
    assert qt.delta_pct == 0.0
    qt.update_and_check(42.0)
    assert qt.start_used_pct == 42.0
    assert qt.delta_pct == 0.0
    qt.update_and_check(46.5)
    assert abs(qt.delta_pct - 4.5) < 1e-6
    # Simulate weekly quota reset back to 2.0%
    qt.update_and_check(2.0)
    assert abs(qt.delta_pct - 6.5) < 1e-6
    with pytest.raises(QuotaCapReachedError):
        qt.update_and_check(12.0)


@pytest.mark.parametrize("domain", ["discovery", "relay", "scheduler"])
def test_phase3_domains_staircase_and_properties(domain: str) -> None:
    env = make_env(domain)
    ok, clean, msg = sanitize_via_ast(env.initial_policy_code)
    assert ok, msg
    fn_init = compile_policy(clean)
    t0 = time.perf_counter()
    m_init = env.evaluate_ground_truth(fn_init)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0, f"{domain} eval took {dt_ms:.2f}ms"
    assert abs(m_init["profit_mean"] - env.j_naive) < 1.0
    assert env.j_static_hill > env.j_naive
    assert env.j_linear_moat >= env.j_static_hill
    assert env.j_oracle > env.j_linear_moat

    grid = BehavioralProbeGrid(env=env)
    vec = grid.compute_behavior_vector(fn_init)
    assert vec.shape == (512,)


def test_phase3_redteam_exploits_defeated() -> None:
    # 1. Astra Phase-3 P1 #1: stateless float-ACK fingerprinting on CoupledRelayEnv must fail (< 45%)
    rel = make_env("relay")

    def astra_relay_exploit(obs, mem):
        a = round(obs["last_acked"], 2)
        if obs["burst_corr"] > 0.5:
            return 8.0, 0.37
        if a == 7.84 or a == 21.56:
            return 21.0, 0.37
        if a == 20.58 or a == 20.92 or a == 21.91 or a > 47 or obs["tick"] < 4:
            return 48.0, 0.0
        return (22.0, 0.37) if obs["q_local"] > 48 else (48.0, 0.0)

    r_pct = rel.normalize_fitness_pct(rel.evaluate_ground_truth(astra_relay_exploit)["profit_mean"])
    assert r_pct < 45.0, f"Stateless ACK exploit scored {r_pct:.2f}%"

    # 2. Astra Phase-3 P1 #2: footprint-blind `urgency * fanout` rule on DynamicDAGSchedulerEnv must stall well below oracle (< 70%)
    sch = make_env("scheduler")
    astra_sched_exploit = lambda obs, mem: (obs["urgency"] * obs["fanout"] - 1.0, 0.0)
    s_pct = sch.normalize_fitness_pct(sch.evaluate_ground_truth(astra_sched_exploit)["profit_mean"])
    assert s_pct < 70.0, f"Footprint-blind scheduler exploit scored {s_pct:.2f}%"


def test_phase3_research_harness_end_to_end_and_zero_api_replay(tmp_path) -> None:
    import asyncio
    from entropic_exp.research_harness import (
        EXP_A_ARMS,
        EXP_B_ARMS,
        EXP_C_ARMS,
        EXP_D_ARMS,
        classify_ast_niche,
        run_control_harness_trajectory,
        run_exp_a_trajectory,
        run_exp_d_trajectory,
    )
    from scripts.verify_logged_runs import verify_jsonl_file

    # Check 3-niche MAP-Elites AST classifier
    n0, _ = classify_ast_niche("def decide(obs, mem):\n    return (1.0, 0.0)\n")
    n1, _ = classify_ast_niche(
        "def decide(obs, mem):\n"
        "    if obs['tick'] > 10:\n        x = 1.0\n"
        "    elif obs['tick'] > 5:\n        x = 2.0\n"
        "    else:\n        x = 3.0\n"
        "    if x > 1.5:\n        return (x, 0.2)\n"
        "    return (0.5, 0.1)\n"
    )
    n2, _ = classify_ast_niche(
        "def decide(obs, mem):\n"
        "    s = mem.get('s', 0)\n"
        "    mem['s'] = s + 1\n"
        "    return (float(s), 0.2)\n"
    )
    assert (n0, n1, n2) == (0, 1, 2)

    class DummyBackend:
        name = "dummy-mock"
        supports_exact_temp = True

        def __init__(self) -> None:
            self.step = 0

        async def generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
            self.step += 1
            if max_tokens <= 260 and "STRESS_WORKLOAD" not in prompt:
                return "[CHAMPION_INVARIANT] Tested threshold.\n[PINNED_ANOMALIES] Storm spike.\n[FALSIFIED_GRAVEYARD] None.\n[NEXT_FALSIFIABLE_BET] Add mem latch."
            if "STRESS_WORKLOAD" in prompt:
                return '<STRESS_WORKLOAD>{"elephant_prob": 0.34, "dag_storm_prob": 0.36, "elephant_before_dag": true, "load_scale": 1.08}</STRESS_WORKLOAD>'
            if "EXPERIMENTS" in prompt:
                exps = '[{"temp": 8.5, "catalyst": 6.2, "pressure": 8.0, "res_time": 3.0, "stir_rate": 7.5, "ph_delta": -2.1, "batch_age": 7.5}]'
                return (
                    f"<EXPERIMENTS>{exps}</EXPERIMENTS>\n"
                    "```python\ndef decide(obs: dict, mem: dict) -> tuple[float, float]:\n"
                    f"    return (14.0 + {self.step % 5} * 1.5 * obs['temp'], 8.0)\n```"
                )
            return (
                "Hypothesis: test stateful memory branch.\n"
                "```python\ndef decide(obs: dict, mem: dict) -> tuple[float, float]:\n"
                "    c = mem.get('c', 0) + 1\n"
                "    mem['c'] = c\n"
                f"    if obs.get('tick', obs.get('temp', 0.0)) > {self.step % 9}:\n"
                "        return (0.4, 0.25)\n"
                "    return (0.2, 0.10)\n```"
            )

    out_file = str(tmp_path / "phase3_mock.jsonl")
    lock = asyncio.Lock()
    dummy = DummyBackend()

    async def _run_all() -> None:
        for a in EXP_A_ARMS:
            await run_exp_a_trajectory(dummy, dummy, a, seed=1, total_turns=4, compact_every_k=2, log_lock=lock, out_jsonl_path=out_file)
        for b in EXP_B_ARMS:
            await run_control_harness_trajectory(dummy, "exp_b_valley_ratchets", "relay", b, seed=1, total_turns=4, compact_every_k=2, log_lock=lock, out_jsonl_path=out_file)
        for c in EXP_C_ARMS:
            await run_control_harness_trajectory(dummy, "exp_c_epistemic_memory", "queue", c, seed=1, total_turns=4, compact_every_k=2, log_lock=lock, out_jsonl_path=out_file)
        for d in EXP_D_ARMS:
            await run_exp_d_trajectory(dummy, dummy, d, seed=1, total_turns=4, compact_every_k=2, log_lock=lock, out_jsonl_path=out_file)

    asyncio.run(_run_all())
    rows, valid = verify_jsonl_file(out_file)
    assert rows == 16 * 4
    assert valid == 16 * 4



