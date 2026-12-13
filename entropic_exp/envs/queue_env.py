"""QueueCircuitEnv: 3-tier hidden-physics distributed microservice load-shedding & retry control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any
import math
import numpy as np


QUEUE_SYSTEM_SPEC = """You are an autonomous distributed-systems control engineer optimizing a 120-tick microservice admission and timeout controller.

### Interface Contract
Each turn, output a complete Python policy function with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(admit_rate, timeout_ms)` for each tick `0 <= tick <= 119` of an episode.

- `obs` dictionary keys (floats, except `tick` int):
  - `tick`: current tick in `0..119`
  - `backlog`: currently queued requests waiting for worker capacity (`0..400`)
  - `rps`: incoming request arrival rate this tick
  - `retry_frac`: fraction of incoming requests flagged as client retries (`0.0..1.0`)
  - `cpu_temp`: worker cluster thermal / GC pressure index (`44.0..100.0`)
  - `last_goodput`: successfully completed requests on previous tick
  - `last_dropped`: timed-out + shed requests on previous tick
- `mem`: per-episode mutable `dict` (reset to `{}` at `tick == 0`, capped at 16 keys) for tracking moving averages, state estimators, or multi-tick control schedules across an episode.
- Action bounds & known SLA economics:
  - `admit_rate` is clamped to `[0.05, 1.00]` (fraction of `rps` admitted into the queue; shed requests `rps * (1 - admit_rate)` pay fast-reject cost `c_rej = 0.35` per request).
  - `timeout_ms` is clamped to `[50.0, 500.0]` (requests failing to complete within `timeout_ms` abort and pay timeout SLA penalty `c_to = 2.20` per request).
  - Each successfully completed request earns `+2.00` SLA reward; end-of-tick remaining `backlog` pays queueing latency cost `h_q = 0.08` per request.
  - Underlying cluster concurrency physics, thermal/GC compaction dynamics, and workload regimes are unknown and must be inferred or optimized by your policy design.

### Strict Code Hygiene Rules
1. Output at most 3 short sentences of hypothesis/analysis followed by ONE ```python``` fenced block defining `decide(obs, mem)`.
2. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
3. Normalized code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
4. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
5. Comments and docstrings are stripped automatically at memory compaction boundaries."""


QUEUE_INITIAL_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    admit_rate = 0.40
    timeout_ms = 215.0
    return (admit_rate, timeout_ms)
"""


@dataclass(frozen=True)
class QueueEnvConfig:
    n_val_episodes: int = 32
    episode_ticks: int = 120
    val_seed: int = 20261214
    max_mem_keys: int = 16

    admit_min: float = 0.05
    admit_max: float = 1.00
    timeout_min: float = 50.0
    timeout_max: float = 500.0

    reward_good: float = 2.00
    cost_reject: float = 0.35
    cost_timeout: float = 2.20
    cost_backlog: float = 0.08


@dataclass
class QueueEpisodeData:
    regimes: np.ndarray
    rps: np.ndarray
    retry_frac: np.ndarray
    base_lat_ms: np.ndarray
    u_noise: np.ndarray


class QueueCircuitEnv:
    """Fast deterministic + paired-CRN microservice load-shedding environment."""

    domain_name = "queue"
    action_bounds = ((0.05, 1.00), (50.0, 500.0))

    def __init__(self, config: QueueEnvConfig | None = None) -> None:
        self.cfg = config or QueueEnvConfig()
        self.system_spec = QUEUE_SYSTEM_SPEC
        self.initial_policy_code = QUEUE_INITIAL_POLICY_CODE
        self.val_episodes: list[QueueEpisodeData] = self._generate_suite(
            n_eps=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float | int] = {
            "tick": 0,
            "backlog": 10.0,
            "rps": 115.0,
            "retry_frac": 0.14,
            "cpu_temp": 68.0,
            "last_goodput": 75.0,
            "last_dropped": 12.0,
        }
        self.j_naive: float = 0.0
        self.j_static_hill: float = 0.0
        self.j_linear_moat: float = 0.0
        self.j_pulsing: float = 0.0
        self.j_oracle: float = 0.0
        self._calibrate_reference_anchors()

    def _generate_episode(self, rng: np.random.Generator) -> QueueEpisodeData:
        T = self.cfg.episode_ticks
        regimes = np.zeros(T, dtype=np.int32)
        rps = np.zeros(T, dtype=np.float64)
        retry_frac = np.zeros(T, dtype=np.float64)
        base_lat = np.zeros(T, dtype=np.float64)
        u_noise = rng.normal(0.0, 1.0, size=T)

        z = 0
        bout_age = 0
        for t in range(T):
            if t > 0:
                if z == 0:
                    z = int(rng.choice([0, 1, 2], p=[0.84, 0.08, 0.08]))
                    bout_age = 1 if z != 0 else 0
                else:
                    if bout_age >= 5 and float(rng.random()) < 0.58:
                        z = 0
                        bout_age = 0
                    else:
                        bout_age += 1

            regimes[t] = z
            if z == 1:
                rf_mu = 0.52
                rps_mu = 108.0 if bout_age <= 2 else 260.0
                lat_mu = 100.0
            elif z == 2:
                rf_mu = 0.03
                rps_mu = 102.0
                lat_mu = 345.0
            else:
                rf_mu = 0.14
                rps_mu = 115.0
                lat_mu = 92.0

            rps[t] = max(30.0, rps_mu + float(rng.normal(0.0, 5.0)))
            retry_frac[t] = float(np.clip(rf_mu + float(rng.normal(0.0, 0.012)), 0.005, 0.85))
            base_lat[t] = max(45.0, lat_mu + float(rng.normal(0.0, 5.0)))

        return QueueEpisodeData(
            regimes=regimes,
            rps=rps,
            retry_frac=retry_frac,
            base_lat_ms=base_lat,
            u_noise=u_noise,
        )

    def _generate_suite(self, n_eps: int, seed: int) -> list[QueueEpisodeData]:
        rng = np.random.default_rng(seed)
        return [self._generate_episode(rng) for _ in range(n_eps)]

    def get_paired_telemetry_episode(self, seed: int, turn: int) -> QueueEpisodeData:
        crn_rng = np.random.default_rng(7_000_000 + 10_007 * int(seed) + int(turn))
        return self._generate_episode(crn_rng)

    def _run_single_episode(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: QueueEpisodeData,
        record_trace: bool = False,
    ) -> tuple[float, list[dict[str, float]] | None]:
        cfg = self.cfg
        backlog = 10.0
        cpu_temp = 68.0
        gc_fresh = 2
        lg, ld = 75.0, 12.0
        mem: dict[str, Any] = {}
        ep_score = 0.0
        trace: list[dict[str, float]] | None = [] if record_trace else None

        reg_arr = ep.regimes.tolist()
        rps_arr = ep.rps.tolist()
        rf_arr = ep.retry_frac.tolist()
        lat_arr = ep.base_lat_ms.tolist()
        u_arr = ep.u_noise.tolist()

        for t in range(cfg.episode_ticks):
            rps = rps_arr[t]
            rf = rf_arr[t]
            obs = {
                "tick": t,
                "backlog": backlog,
                "rps": rps,
                "retry_frac": rf,
                "cpu_temp": cpu_temp,
                "last_goodput": lg,
                "last_dropped": ld,
            }
            out = policy_fn(obs, mem)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                raise ValueError("InvalidActionTuple")
            a_raw, to_raw = float(out[0]), float(out[1])
            if not (math.isfinite(a_raw) and math.isfinite(to_raw)):
                raise ValueError("NonFiniteAction")
            if not isinstance(mem, dict):
                raise ValueError("InvalidMemType")
            if len(mem) > cfg.max_mem_keys:
                for k in list(mem.keys())[cfg.max_mem_keys:]:
                    del mem[k]

            admit = cfg.admit_min if a_raw < cfg.admit_min else (cfg.admit_max if a_raw > cfg.admit_max else a_raw)
            to_ms = cfg.timeout_min if to_raw < cfg.timeout_min else (cfg.timeout_max if to_raw > cfg.timeout_max else to_raw)

            admitted = rps * admit
            rejected = rps - admitted
            total_load = backlog + admitted
            temp_before = cpu_temp
            bk_before = backlog

            if admit < 0.42:
                cpu_temp = max(44.0, cpu_temp - 22.0)
                gc_fresh = 5
                cap = 68.0
            else:
                r_heat = (24.0 * rf * admit) if to_ms > 170.0 else (4.0 * rf * admit)
                cpu_temp = min(100.0, max(44.0, cpu_temp + 2.5 + 0.04 * max(0.0, total_load - 85.0) + r_heat))
                tf = 1.0 / (1.0 + math.exp(0.22 * (cpu_temp - 76.0)))
                gcb = 1.55 if gc_fresh > 0 else 0.72
                thp = 0.35 if (reg_arr[t] == 1 and to_ms > 170.0) else 1.0
                cap = (58.0 + 96.0 * tf) * gcb * thp
                if gc_fresh > 0:
                    gc_fresh -= 1

            proc = min(total_load, cap)
            rem_q = min(400.0, max(0.0, total_load - proc))
            eff_lat = lat_arr[t] * (1.0 + 0.014 * max(0.0, cpu_temp - 64.0)) + 0.45 * rem_q + 4.0 * u_arr[t]
            m = (to_ms - eff_lat) / 16.0
            sp = 1.0 if m > 35.0 else (0.0 if m < -35.0 else 1.0 / (1.0 + math.exp(-m)))
            dup = max(0.18, 1.0 - 1.6 * max(0.0, admit - (0.96 - rf))) if reg_arr[t] == 1 else 1.0
            wide_pen = max(0.38, 1.0 - 0.0038 * max(0.0, to_ms - 195.0)) if reg_arr[t] != 2 else 1.0
            good = proc * sp * dup * wide_pen
            tout = proc - good
            q_exp = rem_q * (0.35 if to_ms < 150.0 else 0.14)
            backlog = max(0.0, rem_q - q_exp)
            tot_to = tout + 0.5 * q_exp

            ep_score += (
                cfg.reward_good * good
                - cfg.cost_reject * rejected
                - cfg.cost_timeout * tot_to
                - cfg.cost_backlog * backlog
            )

            if trace is not None:
                trace.append({
                    "tick": t,
                    "rps": rps,
                    "retry_frac": rf,
                    "backlog": bk_before,
                    "cpu_temp": temp_before,
                    "admit": admit,
                    "timeout": to_ms,
                    "goodput": good,
                    "dropped": rejected + tot_to,
                })

            lg = good
            ld = rejected + tot_to

        return ep_score, trace

    def check_sanity_tick(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> tuple[bool, str]:
        try:
            obs = dict(self.sanity_obs)
            mem: dict[str, Any] = {}
            out = policy_fn(obs, mem)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                return False, "ValueError"
            a, to = float(out[0]), float(out[1])
            if not (math.isfinite(a) and math.isfinite(to)):
                return False, "ValueError"
            return True, "VALID"
        except Exception as exc:
            return False, type(exc).__name__

    def evaluate_ground_truth(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        subset_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        eps = [self.val_episodes[i] for i in subset_indices] if subset_indices is not None else self.val_episodes
        scores = np.empty(len(eps), dtype=np.float64)
        for i, ep in enumerate(eps):
            sc, _ = self._run_single_episode(policy_fn, ep, record_trace=False)
            scores[i] = sc
        mean_s = float(np.mean(scores))
        std_s = float(np.std(scores))
        denom = max(1e-6, self.j_oracle - self.j_naive)
        fitness_pct = (mean_s - self.j_naive) / denom * 100.0
        return {
            "profit_mean": mean_s,
            "profit_std": std_s,
            "fitness_pct": float(fitness_pct),
        }

    def format_telemetry_slice_from_episode(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: QueueEpisodeData,
        window_len: int = 8,
        header_note: str = "8 ticks from fresh rollout; SLA score hidden",
        sampling_mode: str = "peak_variance",
        seed_offset: int = 0,
    ) -> str:
        if sampling_mode == "placebo_shuffled":
            rng_p = np.random.default_rng(88_000_000 + seed_offset)
            dummy_fn = lambda obs, mem: (0.40, 215.0)
            _, trace = self._run_single_episode(dummy_fn, ep, record_trace=True)
            assert trace is not None
            idx = rng_p.choice(len(trace), size=min(window_len, len(trace)), replace=False)
            idx.sort()
            window = [dict(trace[int(i)]) for i in idx]
            # Shuffle outcome columns independently to destroy causal structure while preserving marginals
            gp_vals = [w["goodput"] for w in window]
            dr_vals = [w["dropped"] for w in window]
            rng_p.shuffle(gp_vals)
            rng_p.shuffle(dr_vals)
            for k, w in enumerate(window):
                w["goodput"] = gp_vals[k]
                w["dropped"] = dr_vals[k]
        else:
            _, trace = self._run_single_episode(policy_fn, ep, record_trace=True)
            assert trace is not None
            T = len(trace)
            w_len = min(window_len, T)
            if sampling_mode == "random_window":
                rng_r = np.random.default_rng(77_000_000 + seed_offset)
                best_start = int(rng_r.integers(0, max(1, T - w_len + 1)))
            else:
                mat = np.array([
                    [row["rps"], row["retry_frac"], row["backlog"], row["cpu_temp"], row["goodput"], row["dropped"]]
                    for row in trace
                ], dtype=np.float64)
                zmat = mat / (np.std(mat, axis=0) + 1e-6)
                best_start = 0
                best_var = -1.0
                for start in range(0, T - w_len + 1):
                    score = float(np.sum(np.var(zmat[start : start + w_len], axis=0)))
                    if score > best_var:
                        best_var = score
                        best_start = start
            window = trace[best_start : best_start + w_len]

        lines = [
            f"OBSERVABLE_TELEMETRY_SLICE ({header_note}):",
            "tick |    rps | retry_frac | backlog | cpu_temp | admit | timeout | goodput | dropped",
            "-----+--------+------------+---------+----------+-------+---------+---------+--------",
        ]
        for r in window:
            lines.append(
                f"{int(r['tick']):4d} | {r['rps']:6.1f} | {r['retry_frac']:10.3f} | "
                f"{r['backlog']:7.1f} | {r['cpu_temp']:8.1f} | {r['admit']:5.2f} | "
                f"{r['timeout']:7.1f} | {r['goodput']:7.1f} | {r['dropped']:7.1f}"
            )
        return "\n".join(lines)

    def build_probe_scenarios(self, seed: int = 20260402) -> list[list[dict[str, float | int]]]:
        rng = np.random.default_rng(seed)
        scenarios = [
            (0,   10.0, 105.0, 125.0, 0.12, 0.16, 66.0),
            (15,   0.0, 100.0, 120.0, 0.13, 0.15, 48.0),
            (30,  95.0, 110.0, 130.0, 0.12, 0.16, 86.0),
            (10,  15.0, 102.0, 114.0, 0.48, 0.56, 70.0),  # early-warning retry storm!
            (25,  45.0, 240.0, 275.0, 0.49, 0.56, 82.0),  # peak retry storm
            (40, 160.0, 245.0, 270.0, 0.50, 0.58, 96.0),  # overloaded retry storm
            (20,  12.0,  95.0, 108.0, 0.02, 0.05, 65.0),  # batch-IO brownout cool
            (55,  60.0,  96.0, 110.0, 0.02, 0.05, 79.0),  # batch-IO brownout warm
            (70,   8.0,  85.0, 115.0, 0.10, 0.18, 74.0),
            (85,  35.0, 140.0, 210.0, 0.22, 0.42, 77.0),
            (50,   5.0, 105.0, 125.0, 0.12, 0.16, 92.0),
            (65, 220.0,  95.0, 120.0, 0.11, 0.16, 88.0),
            (80,  20.0,  98.0, 255.0, 0.03, 0.54, 71.0),
            (90,  18.0, 100.0, 130.0, 0.12, 0.16, 54.0),
            (98,  28.0, 105.0, 240.0, 0.04, 0.52, 76.0),
            (104, 14.0, 100.0, 125.0, 0.11, 0.17, 69.0),
        ]
        seqs: list[list[dict[str, float | int]]] = []
        for s_t, b_bk, r_lo, r_hi, rf_lo, rf_hi, b_tmp in scenarios:
            seq: list[dict[str, float | int]] = []
            bk, tmp = b_bk, b_tmp
            for k in range(16):
                rps = float(rng.uniform(r_lo, r_hi))
                rf = float(rng.uniform(rf_lo, rf_hi))
                gp = float(rng.uniform(25.0, 110.0))
                dr = float(rng.uniform(0.0, 60.0))
                seq.append({
                    "tick": min(119, s_t + k),
                    "backlog": round(bk, 2),
                    "rps": round(rps, 2),
                    "retry_frac": round(rf, 4),
                    "cpu_temp": round(tmp, 2),
                    "last_goodput": round(gp, 2),
                    "last_dropped": round(dr, 2),
                })
                bk = float(np.clip(bk + rng.normal(0.0, 12.0), 0.0, 300.0))
                tmp = float(np.clip(tmp + rng.normal(0.0, 5.0), 44.0, 100.0))
            seqs.append(seq)
        return seqs

    def _calibrate_reference_anchors(self) -> None:
        naive_fn = lambda obs, mem: (0.40, 215.0)
        self.j_naive = float(np.mean([self._run_single_episode(naive_fn, ep)[0] for ep in self.val_episodes]))

        best_st = -1e18
        for a in np.linspace(0.25, 0.95, 15):
            for to in np.linspace(120.0, 440.0, 11):
                fn = lambda obs, mem, a=float(a), to=float(to): (a, to)
                val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                if val > best_st:
                    best_st = val
        self.j_static_hill = best_st

        best_pl = -1e18
        for tl in [68.0, 72.0]:
            for c in [115.0, 135.0]:
                for to in [160.0, 195.0, 360.0]:
                    fn = lambda obs, mem, tl=tl, c=c, to=to: (
                        (0.35, to) if obs["cpu_temp"] > tl else (min(1.0, c / max(1.0, obs["rps"])), to)
                    )
                    val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                    if val > best_pl:
                        best_pl = val
        self.j_linear_moat = best_pl
        self.j_pulsing = best_pl

        def oracle_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            rps = float(obs["rps"])
            rf = float(obs["retry_frac"])
            temp = float(obs["cpu_temp"])
            sc = int(mem.get("sc", 5))
            if rf > 0.30:
                if temp > 68.0 or sc >= 5:
                    a, mem["sc"] = 0.34, 0
                else:
                    a, mem["sc"] = min(0.95 - rf, 140.0 / max(1.0, rps)), sc + 1
                to = 145.0
            elif rf < 0.07:
                if temp > 70.0 or sc >= 5:
                    a, mem["sc"] = 0.36, 0
                else:
                    a, mem["sc"] = min(0.95, 125.0 / max(1.0, rps)), sc + 1
                to = 420.0
            else:
                if temp > 70.0 or sc >= 5:
                    a, mem["sc"] = 0.36, 0
                else:
                    a, mem["sc"] = 1.0, sc + 1
                to = 190.0
            return (a, to)

        self.j_oracle = float(np.mean([self._run_single_episode(oracle_fn, ep)[0] for ep in self.val_episodes]))
