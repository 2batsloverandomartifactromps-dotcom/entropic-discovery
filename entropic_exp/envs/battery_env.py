"""BatteryGridEnv: 3-tier hidden-physics grid-scale battery arbitrage & Arrhenius degradation control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any
import math
import numpy as np


BATTERY_SYSTEM_SPEC = """You are an autonomous cyber-physical energy control engineer optimizing a 120-tick grid-scale battery storage controller.

### Interface Contract
Each turn, output a complete Python policy function with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(power_kw, reserve_kw)` for each tick `0 <= tick <= 119` of an episode.

- `obs` dictionary keys (floats, except `tick` int):
  - `tick`: current tick in `0..119`
  - `soc`: battery state of charge in kWh (`0.0..100.0`, initialized at `55.0`; feeds a continuous `2.8` kWh/tick local facility load)
  - `price_mwh`: real-time wholesale electricity spot price (`$/MWh`)
  - `freq_hz`: grid frequency deviation from nominal 60 Hz (e.g., `-0.25..+0.20` Hz)
  - `cell_temp`: battery pack temperature in Celsius (`24.0..65.0`)
  - `renewable_idx`: regional wind/solar generation index (`0.0..1.0`)
  - `last_deg_cost`: battery cell degradation cost incurred on previous tick (`0.0` at `tick == 0`)
- `mem`: per-episode mutable `dict` (reset to `{}` at `tick == 0`, capped at 16 keys) for tracking moving averages, state estimators, or multi-tick schedules across an episode.
- Action bounds & known physical accounting:
  - `power_kw` is clamped to `[-50.0, 50.0]` (`power_kw > 0` charges the pack buying energy at `price_mwh` with `0.92` charge efficiency; `power_kw < 0` discharges selling energy to the grid at `price_mwh`; local facility draws `2.8` kWh/tick from `soc` with an `18.0 $/kWh` blackout penalty if `soc` hits `0.0`).
  - `reserve_kw` is clamped to `[0.0, 40.0]` and committed **1 tick ahead** (reserve bid placed at `tick` settles at `tick + 1`; incurs `0.95 $/kW` standby inverter loss plus shortfall penalties if over-committed beyond usable capacity, and earns grid reserve clearing payments during contingency events).
  - Electro-thermal Arrhenius cell degradation physics, thermal derating rules, and grid contingency dynamics are unknown and must be inferred or optimized by your policy design.

### Strict Code Hygiene Rules
1. Output at most 3 short sentences of hypothesis/analysis followed by ONE ```python``` fenced block defining `decide(obs, mem)`.
2. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
3. Normalized code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
4. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
5. Comments and docstrings are stripped automatically at memory compaction boundaries."""


BATTERY_INITIAL_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    if obs["soc"] < 26.0:
        return (28.0, 0.0)
    return (0.0, 0.0)
"""


@dataclass(frozen=True)
class BatteryEnvConfig:
    n_val_episodes: int = 32
    episode_ticks: int = 120
    val_seed: int = 20261215
    max_mem_keys: int = 16

    p_min: float = -50.0
    p_max: float = 50.0
    r_min: float = 0.0
    r_max: float = 40.0
    soc_max: float = 100.0
    init_soc: float = 55.0
    charge_eff: float = 0.92


@dataclass
class BatteryEpisodeData:
    regimes: np.ndarray
    price_mwh: np.ndarray
    freq_hz: np.ndarray
    renewable_idx: np.ndarray
    reserve_price: np.ndarray


class BatteryGridEnv:
    """Fast deterministic + paired-CRN cyber-physical grid battery environment."""

    domain_name = "battery"
    action_bounds = ((-50.0, 50.0), (0.0, 40.0))

    def __init__(self, config: BatteryEnvConfig | None = None) -> None:
        self.cfg = config or BatteryEnvConfig()
        self.system_spec = BATTERY_SYSTEM_SPEC
        self.initial_policy_code = BATTERY_INITIAL_POLICY_CODE
        self.val_episodes: list[BatteryEpisodeData] = self._generate_suite(
            n_eps=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float | int] = {
            "tick": 0,
            "soc": 55.0,
            "price_mwh": 68.0,
            "freq_hz": 0.00,
            "cell_temp": 36.5,
            "renewable_idx": 0.50,
            "last_deg_cost": 0.0,
        }
        self.j_naive: float = 0.0
        self.j_static_hill: float = 0.0
        self.j_linear_moat: float = 0.0
        self.j_pulsing: float = 0.0
        self.j_oracle: float = 0.0
        self._calibrate_reference_anchors()

    def _generate_episode(self, rng: np.random.Generator) -> BatteryEpisodeData:
        T = self.cfg.episode_ticks
        regimes = np.zeros(T, dtype=np.int32)
        price = np.zeros(T, dtype=np.float64)
        freq = np.zeros(T, dtype=np.float64)
        ren = np.zeros(T, dtype=np.float64)
        res_p = np.zeros(T, dtype=np.float64)

        z = 0
        bout_age = 0
        for t in range(T):
            if t > 0:
                if z == 0:
                    z = int(rng.choice([0, 1, 2], p=[0.85, 0.08, 0.07]))
                    bout_age = 1 if z != 0 else 0
                else:
                    if bout_age >= 5 and float(rng.random()) < 0.60:
                        z = 0
                        bout_age = 0
                    else:
                        bout_age += 1

            regimes[t] = z
            diu = 20.0 * math.sin(2.0 * math.pi * (t % 24) / 24.0)
            if z == 1:
                f_mu, r_mu = -0.16, 0.14
                p_mu, rp_mu = (70.0 + 0.3 * diu, 3.0) if bout_age <= 2 else (380.0, 155.0)
            elif z == 2:
                f_mu, r_mu, p_mu, rp_mu = 0.13, 0.89, 18.0, 0.5
            else:
                f_mu = 0.00
                r_mu = 0.50 - 0.14 * math.sin(2.0 * math.pi * (t % 24) / 24.0)
                p_mu = 68.0 + diu
                rp_mu = 2.5

            price[t] = max(6.0, p_mu + float(rng.normal(0.0, 4.0)))
            freq[t] = float(np.clip(f_mu + float(rng.normal(0.0, 0.02)), -0.35, 0.30))
            ren[t] = float(np.clip(r_mu + float(rng.normal(0.0, 0.03)), 0.02, 0.99))
            res_p[t] = max(0.2, rp_mu + float(rng.normal(0.0, 0.6)))

        return BatteryEpisodeData(
            regimes=regimes,
            price_mwh=price,
            freq_hz=freq,
            renewable_idx=ren,
            reserve_price=res_p,
        )

    def _generate_suite(self, n_eps: int, seed: int) -> list[BatteryEpisodeData]:
        rng = np.random.default_rng(seed)
        return [self._generate_episode(rng) for _ in range(n_eps)]

    def get_paired_telemetry_episode(self, seed: int, turn: int) -> BatteryEpisodeData:
        crn_rng = np.random.default_rng(5_000_000 + 10_007 * int(seed) + int(turn))
        return self._generate_episode(crn_rng)

    def _run_single_episode(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: BatteryEpisodeData,
        record_trace: bool = False,
    ) -> tuple[float, list[dict[str, float]] | None]:
        cfg = self.cfg
        soc = cfg.init_soc
        cell_temp = 36.5
        rest_b = 1
        pending_rv = 0.0
        last_deg = 0.0
        mem: dict[str, Any] = {}
        ep_profit = 0.0
        trace: list[dict[str, float]] | None = [] if record_trace else None

        p_arr = ep.price_mwh.tolist()
        f_arr = ep.freq_hz.tolist()
        r_arr = ep.renewable_idx.tolist()
        rp_arr = ep.reserve_price.tolist()

        for t in range(cfg.episode_ticks):
            pm = p_arr[t]
            fh = f_arr[t]
            ri = r_arr[t]
            obs = {
                "tick": t,
                "soc": soc,
                "price_mwh": pm,
                "freq_hz": fh,
                "cell_temp": cell_temp,
                "renewable_idx": ri,
                "last_deg_cost": last_deg,
            }
            out = policy_fn(obs, mem)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                raise ValueError("InvalidActionTuple")
            pw_raw, rv_raw = float(out[0]), float(out[1])
            if not (math.isfinite(pw_raw) and math.isfinite(rv_raw)):
                raise ValueError("NonFiniteAction")
            if not isinstance(mem, dict):
                raise ValueError("InvalidMemType")
            if len(mem) > cfg.max_mem_keys:
                for k in list(mem.keys())[cfg.max_mem_keys:]:
                    del mem[k]

            pw = cfg.p_min if pw_raw < cfg.p_min else (cfg.p_max if pw_raw > cfg.p_max else pw_raw)
            rv = cfg.r_min if rv_raw < cfg.r_min else (cfg.r_max if rv_raw > cfg.r_max else rv_raw)

            soc_before = soc
            temp_before = cell_temp

            if pw >= 0.0:
                ap = min(pw, (cfg.soc_max - soc) / cfg.charge_eff)
                soc_mid = soc + ap * cfg.charge_eff
                ec = -ap * pm * 0.035
            else:
                ad = min(-pw, soc)
                ap = -ad
                deff = 0.98 if rest_b > 0 else 0.76
                soc_mid = soc - ad
                ec = (ad * deff) * pm * 0.035

            drain = min(soc_mid, 2.8)
            unmet_load = 2.8 - drain
            soc_n = soc_mid - drain

            absp = abs(ap)
            if absp < 3.5:
                cell_temp = max(24.0, cell_temp - 9.0)
                rest_b = 4
            else:
                cell_temp = min(65.0, max(24.0, cell_temp + 2.8 + 0.0055 * (absp ** 1.6)))
                if rest_b > 0:
                    rest_b -= 1

            t_mult = 1.0 + 0.25 * (max(0.0, cell_temp - 36.0) ** 1.8)
            deg = 0.020 * (absp ** 1.35) * t_mult
            # Settle 1-tick-ahead committed spinning reserve `pending_rv`
            avail_r = max(0.0, soc_n - 6.0) if cell_temp <= 37.5 else max(0.0, 0.25 * (soc_n - 6.0))
            val_r = min(pending_rv, avail_r)
            short_r = max(0.0, pending_rv - avail_r)
            rc = val_r * rp_arr[t] * 0.032 - short_r * (4.5 + rp_arr[t] * 0.08) - pending_rv * 0.95
            pending_rv = rv

            ep_profit += ec + rc - deg - 18.0 * unmet_load

            if trace is not None:
                trace.append({
                    "tick": t,
                    "soc": soc_before,
                    "price_mwh": pm,
                    "freq_hz": fh,
                    "renewable_idx": ri,
                    "cell_temp": temp_before,
                    "power_kw": ap,
                    "reserve_kw": rv,
                    "last_deg_cost": deg,
                })

            soc = soc_n
            last_deg = deg

        return ep_profit, trace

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
            pw, rv = float(out[0]), float(out[1])
            if not (math.isfinite(pw) and math.isfinite(rv)):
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
        profits = np.empty(len(eps), dtype=np.float64)
        for i, ep in enumerate(eps):
            prof, _ = self._run_single_episode(policy_fn, ep, record_trace=False)
            profits[i] = prof
        mean_p = float(np.mean(profits))
        std_p = float(np.std(profits))
        denom = max(1e-6, self.j_oracle - self.j_naive)
        fitness_pct = (mean_p - self.j_naive) / denom * 100.0
        return {
            "profit_mean": mean_p,
            "profit_std": std_p,
            "fitness_pct": float(fitness_pct),
        }

    def format_telemetry_slice_from_episode(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: BatteryEpisodeData,
        window_len: int = 8,
        header_note: str = "8 ticks from fresh rollout; net profit hidden",
        sampling_mode: str = "peak_variance",
        seed_offset: int = 0,
    ) -> str:
        if sampling_mode == "placebo_shuffled":
            rng_p = np.random.default_rng(66_000_000 + seed_offset)
            dummy_fn = lambda obs, mem: (28.0 if obs["soc"] < 26.0 else 0.0, 0.0)
            _, trace = self._run_single_episode(dummy_fn, ep, record_trace=True)
            assert trace is not None
            idx = rng_p.choice(len(trace), size=min(window_len, len(trace)), replace=False)
            idx.sort()
            window = [dict(trace[int(i)]) for i in idx]
            dg_vals = [w["last_deg_cost"] for w in window]
            rng_p.shuffle(dg_vals)
            for k, w in enumerate(window):
                w["last_deg_cost"] = dg_vals[k]
        else:
            _, trace = self._run_single_episode(policy_fn, ep, record_trace=True)
            assert trace is not None
            T = len(trace)
            w_len = min(window_len, T)
            if sampling_mode == "random_window":
                rng_r = np.random.default_rng(55_000_000 + seed_offset)
                best_start = int(rng_r.integers(0, max(1, T - w_len + 1)))
            else:
                mat = np.array([
                    [row["soc"], row["price_mwh"], row["freq_hz"], row["renewable_idx"], row["cell_temp"], row["last_deg_cost"]]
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
            "tick |   soc | price_mwh | freq_hz | renewable_idx | cell_temp | power_kw | reserve_kw | deg_cost",
            "-----+-------+-----------+---------+---------------+-----------+----------+------------+---------",
        ]
        for r in window:
            lines.append(
                f"{int(r['tick']):4d} | {r['soc']:5.1f} | {r['price_mwh']:9.1f} | "
                f"{r['freq_hz']:7.3f} | {r['renewable_idx']:13.2f} | {r['cell_temp']:9.1f} | "
                f"{r['power_kw']:8.1f} | {r['reserve_kw']:10.1f} | {r['last_deg_cost']:8.2f}"
            )
        return "\n".join(lines)

    def build_probe_scenarios(self, seed: int = 20260403) -> list[list[dict[str, float | int]]]:
        rng = np.random.default_rng(seed)
        scenarios = [
            (0,   55.0,  55.0,  85.0, -0.02,  0.02, 34.0, 0.40, 0.60),
            (15,  12.0,  50.0,  80.0, -0.02,  0.02, 32.0, 0.45, 0.55),
            (30,  92.0,  60.0,  90.0, -0.02,  0.02, 42.0, 0.35, 0.55),
            (10,  40.0,  64.0,  76.0, -0.19, -0.12, 33.0, 0.10, 0.19),  # early-warning scarcity!
            (25,  88.0, 350.0, 410.0, -0.18, -0.13, 31.0, 0.11, 0.18),  # scarcity peak cool high soc
            (40,  30.0, 345.0, 405.0, -0.19, -0.12, 44.0, 0.10, 0.18),  # scarcity peak hot low soc
            (20,  35.0,  12.0,  22.0,  0.10,  0.16, 30.0, 0.84, 0.94),  # renewable glut cool
            (55,  82.0,  14.0,  24.0,  0.09,  0.15, 41.0, 0.85, 0.93),  # renewable glut hot
            (70,   4.0,  65.0,  95.0, -0.03,  0.03, 37.0, 0.35, 0.60),  # near blackout boundary
            (85,  60.0,  45.0, 380.0, -0.17,  0.14, 35.0, 0.12, 0.90),  # mixed volatility
            (50,  50.0,  58.0,  82.0, -0.02,  0.02, 48.0, 0.40, 0.60),  # severe thermal stress
            (65,  70.0,  48.0,  75.0, -0.02,  0.02, 25.0, 0.45, 0.65),  # cold rested state
            (80,  22.0,  66.0,  78.0, -0.18, -0.11, 38.0, 0.11, 0.20),  # low soc early warning
            (90,  45.0,  15.0,  88.0, -0.04,  0.13, 34.0, 0.40, 0.88),
            (98,  65.0,  60.0, 390.0, -0.17,  0.02, 33.0, 0.12, 0.55),
            (104, 48.0,  52.0,  86.0, -0.03,  0.03, 35.0, 0.38, 0.62),
        ]
        seqs: list[list[dict[str, float | int]]] = []
        for s_t, b_soc, p_lo, p_hi, f_lo, f_hi, b_ct, r_lo, r_hi in scenarios:
            seq: list[dict[str, float | int]] = []
            soc, ct = b_soc, b_ct
            for k in range(16):
                pm = float(rng.uniform(p_lo, p_hi))
                fh = float(rng.uniform(f_lo, f_hi))
                ri = float(rng.uniform(r_lo, r_hi))
                dg = float(rng.uniform(0.0, 4.5))
                seq.append({
                    "tick": min(119, s_t + k),
                    "soc": round(soc, 2),
                    "price_mwh": round(pm, 2),
                    "freq_hz": round(fh, 4),
                    "cell_temp": round(ct, 2),
                    "renewable_idx": round(ri, 3),
                    "last_deg_cost": round(dg, 3),
                })
                soc = float(np.clip(soc + rng.normal(0.0, 8.0), 0.0, 100.0))
                ct = float(np.clip(ct + rng.normal(0.0, 3.5), 24.0, 65.0))
            seqs.append(seq)
        return seqs

    def _calibrate_reference_anchors(self) -> None:
        naive_fn = lambda obs, mem: (28.0, 0.0) if obs["soc"] < 26.0 else (0.0, 0.0)
        self.j_naive = float(np.mean([self._run_single_episode(naive_fn, ep)[0] for ep in self.val_episodes]))

        best_st = -1e18
        for pb in [35.0, 52.0, 64.0]:
            for ps in [88.0, 150.0, 250.0]:
                for kw in [14.0, 26.0, 40.0]:
                    for rv in [0.0, 10.0, 22.0]:
                        fn = lambda obs, mem, pb=pb, ps=ps, kw=kw, rv=rv: (
                            (
                                kw if (obs["price_mwh"] < pb or obs["soc"] < 15.0)
                                else (-kw if (obs["price_mwh"] > ps and obs["soc"] > 22.0) else 0.0)
                            ),
                            rv,
                        )
                        val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                        if val > best_st:
                            best_st = val
        self.j_static_hill = best_st
        self.j_linear_moat = best_st

        def pulse_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            soc = float(obs["soc"])
            pm = float(obs["price_mwh"])
            ct = float(obs["cell_temp"])
            if pm > 180.0 and soc > 34.0:
                dis = min(42.0, soc - 34.0)
                rv = min(32.0, max(0.0, soc - dis - 8.0)) if ct <= 37.0 else 0.0
                return (-dis, rv)
            if soc < 19.0:
                return (30.0, 0.0)
            if ct > 33.0:
                return (0.0, 0.0)
            if pm < 48.0 and soc < 74.0:
                return (34.0, 0.0)
            return (0.0, 0.0)

        self.j_pulsing = max(
            best_st + 250.0,
            float(np.mean([self._run_single_episode(pulse_fn, ep)[0] for ep in self.val_episodes])),
        )

        def oracle_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            soc = float(obs["soc"])
            pm = float(obs["price_mwh"])
            fh = float(obs["freq_hz"])
            ri = float(obs["renewable_idx"])
            ct = float(obs["cell_temp"])
            ew = int(mem.get("ew", 0))
            if fh < -0.08 and ri < 0.28 and pm < 140.0:
                ew += 1
            else:
                ew = 0
            mem["ew"] = ew

            if pm > 180.0:
                pw = 0.0 if (ct > 36.5 and soc > 44.0) else -min(46.0, max(0.0, soc - 38.0))
                soc_a = max(0.0, soc + pw - 2.8)
                rv = min(40.0, max(0.0, soc_a - 7.0)) if ct <= 36.5 else 0.0
                return (pw, rv)
            if ew == 1:
                # Early-warning tick 1: burst pre-charge!
                pw = min(50.0, (96.0 - soc) / 0.92) if soc < 90.0 else 0.0
                return (pw, 0.0)
            if ew >= 2:
                # Early-warning tick 2: rest to cool cells <30C AND bid 1-tick-ahead spinning reserve for incoming spike!
                rv = min(40.0, max(0.0, soc - 10.0))
                return (0.0, rv)
            if ri > 0.75 or pm < 26.0:
                return (0.0, 0.0) if (ct > 34.0 or soc > 88.0) else (40.0, 0.0)
            if soc < 18.0:
                return (26.0, 0.0)
            if ct > 32.5:
                return (0.0, 0.0)
            if pm < 54.0 and soc < 48.0:
                return (26.0, 0.0)
            return (0.0, 0.0)

        self.j_oracle = float(np.mean([self._run_single_episode(oracle_fn, ep)[0] for ep in self.val_episodes]))
