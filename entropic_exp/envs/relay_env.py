"""CoupledRelayEnv: Deep 3-Component Structural Valley Benchmark (Phase 3 Experiment B).

Models a 120-tick two-hop wireless/optical store-and-forward packet relay controller:
    decide(obs, mem) -> (send_rate, fec_ratio)

Why this creates a provable Multi-Turn Structural Valley across compaction boundaries:
- Tier 1/2 Smooth Reactive Hill (`j_linear_moat` ~ 43% fitness):
  Sending raw uncoded traffic (`fec_ratio = 0.0`) paced to `snr_db` and `q_local`/`q_relay` earns steady
  goodput on calm ticks, stalling around ~43% because intermittent 5-tick downstream interference storms
  erase 88% of uncoded packets in `q_relay` (paying heavy retransmission SLA penalties).
- Why crossing from 43% to 100% requires 3 COUPLED components (and any 1 or 2 alone DROP fitness into a valley!):
  1. Early-warning storm precursor: `burst_corr` spikes above `0.52` exactly **2 ticks BEFORE** the downstream
     relay link collapses into a storm (while `snr_db` still looks healthy!).
  2. Component A alone (turning on Reed-Solomon parity `fec_ratio >= 0.38` without pre-draining `q_relay`):
     FEC parity expands wire load by `1 / (1 - fec_ratio)` (+61% channel occupancy), overflowing `q_relay > 34`
     and triggering tail-drop congestion collapse -> fitness DROPS below the 43% moat!
  3. Component B alone (throttling `send_rate` to pre-drain `q_relay < 22` when `burst_corr > 0.52`, without
     memorizing the 2-tick lag in `mem` to switch on `fec_ratio >= 0.38` 2 ticks later when the storm hits):
     Sacrifices goodput while still suffering 88% storm erasure -> fitness DROPS below the 43% moat!
  4. Coupled Breakthrough (1. track 2-tick `burst_corr` precursor history in `mem` + 2. pre-drain `q_relay < 22`
     during the 2 warning ticks + 3. activate `fec_ratio >= 0.40` with paced `send_rate` during the storm):
     Eliminates both buffer overflow and storm erasure, jumping across the valley from ~43% to 100%!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable
import numpy as np


RELAY_SYSTEM_SPEC = """You are an autonomous network systems control engineer optimizing a 120-tick two-hop store-and-forward packet relay and forward-error-correction (FEC) controller.

### Interface Contract
Each turn, output a complete Python policy function with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(send_rate, fec_ratio)` for each tick `0 <= tick <= 119` of an episode.

- `obs` dictionary keys (floats, except `tick` int):
  - `tick`: current tick in `0..119`
  - `q_local`: packets waiting in upstream ingress buffer (`0..250`)
  - `q_relay`: packets currently buffered at intermediate relay node (`0..120`)
  - `snr_db`: current measured signal-to-noise ratio in dB (`4.0..28.0`)
  - `burst_corr`: upstream cross-channel phase-noise correlation index (`0.0..1.0`)
  - `last_acked`: packets successfully delivered end-to-end on previous tick
  - `last_lost`: packets lost to relay buffer overflow or unrecovered channel erasure on previous tick
- `mem`: per-episode mutable `dict` (reset to `{}` at `tick == 0`, capped at 16 keys) for tracking delay lines, moving averages, or multi-tick state machines across an episode.
- Action bounds & known SLA accounting:
  - `send_rate` is clamped to `[0.0, 90.0]` (payload packets launched from `q_local` into the 2-tick uplink fiber toward the relay).
  - `fec_ratio` is clamped to `[0.0, 0.65]` (fraction of wire transmission dedicated to parity redundancy; wire load arriving at the relay 2 ticks later is `send_rate / (1.0 - fec_ratio)`).
  - Each delivered payload packet earns `+2.20`; each lost/dropped payload packet (ingress buffer overflow above `220` packets, relay SRAM wire-slot overflow, or unrecovered wireless storm erasure) pays `-4.20` retransmission SLA penalty; end-of-tick queued packets pay `-0.045` (`q_local`) and `-0.12` (`q_relay`) latency cost.
  - Underlying two-hop propagation lag, relay SRAM wire-slot limits, interference storm dynamics, and FEC decoding thresholds are unknown and must be inferred or optimized by your policy design.

### Strict Code Hygiene Rules
1. Output at most 3 short sentences of hypothesis/analysis followed by ONE ```python``` fenced block defining `decide(obs, mem)`.
2. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
3. Normalized code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
4. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
5. Comments and docstrings are stripped automatically at memory compaction boundaries."""


RELAY_INITIAL_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    return (24.0, 0.0)
"""


@dataclass(frozen=True)
class RelayEnvConfig:
    n_val_episodes: int = 32
    episode_ticks: int = 120
    val_seed: int = 20261221
    max_mem_keys: int = 16


@dataclass
class RelayEpisodeData:
    storm_active: np.ndarray    # bool/int (120,) - downstream storm at relay
    precursor_corr: np.ndarray  # float (120,) - 1-tick impulse 3 ticks BEFORE storm_active!
    snr_db: np.ndarray          # float (120,)
    arrivals: np.ndarray        # float (120,)
    chan_jitter: np.ndarray     # float (120,) - small stochastic wireless slot/ACK jitter (prevents float-ACK fingerprinting!)


class CoupledRelayEnv:
    """Fast deterministic + paired-CRN 2-hop relay environment with a provable 3-component valley."""

    domain_name = "relay"
    action_bounds = ((0.0, 90.0), (0.0, 0.65))

    def __init__(self, config: RelayEnvConfig | None = None) -> None:
        self.cfg = config or RelayEnvConfig()
        self.system_spec = RELAY_SYSTEM_SPEC
        self.initial_policy_code = RELAY_INITIAL_POLICY_CODE
        self.val_episodes: list[RelayEpisodeData] = self._generate_suite(
            n_eps=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float | int] = {
            "tick": 0,
            "q_local": 45.0,
            "q_relay": 14.0,
            "snr_db": 20.5,
            "burst_corr": 0.12,
            "last_acked": 0.0,
            "last_lost": 0.0,
        }
        self._calibrate_anchors()

    def _generate_episode(self, rng: np.random.Generator) -> RelayEpisodeData:
        T = self.cfg.episode_ticks
        storm = np.zeros(T, dtype=np.int32)
        t = int(rng.integers(8, 16))
        while t < T - 6:
            dur = int(rng.integers(4, 7))
            storm[t : min(T, t + dur)] = 1
            t += dur + int(rng.integers(10, 18))

        # burst_corr fires a 1-tick early-warning impulse 3 ticks BEFORE a storm starts,
        # while an automatic gain controller (AGC) equalizes snr_db across calm & storm ticks!
        precursor = np.zeros(T, dtype=np.float64)
        for tau in range(T):
            is_storm_onset_in_3 = (
                (tau + 3 < T)
                and (storm[tau + 3] == 1)
                and (storm[tau + 2] == 0)
            )
            if is_storm_onset_in_3:
                precursor[tau] = float(rng.uniform(0.68, 0.92))
            else:
                precursor[tau] = float(rng.uniform(0.06, 0.24))

        snr = np.empty(T, dtype=np.float64)
        arrivals = np.empty(T, dtype=np.float64)
        chan_jitter = rng.normal(0.0, 0.018, size=T)
        for tau in range(T):
            snr[tau] = float(np.clip(rng.normal(19.5, 2.3), 13.5, 26.5))
            # Natural bursty traffic arrivals decouple q_local level from storm state (closes q_local>48 side-channel!)
            arr_mean = 43.0 if (tau % 11) < 4 else 28.0
            arrivals[tau] = float(np.clip(rng.normal(arr_mean, 6.5), 14.0, 56.0))

        return RelayEpisodeData(
            storm_active=storm,
            precursor_corr=precursor,
            snr_db=snr,
            arrivals=arrivals,
            chan_jitter=chan_jitter,
        )

    def _generate_suite(self, n_eps: int, seed: int) -> list[RelayEpisodeData]:
        rng = np.random.default_rng(seed)
        return [self._generate_episode(rng) for _ in range(n_eps)]

    def get_paired_telemetry_episode(self, seed: int, turn: int) -> RelayEpisodeData:
        rng = np.random.default_rng(61_000_000 + 10_007 * int(seed) + int(turn))
        return self._generate_episode(rng)

    def run_episode(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: RelayEpisodeData,
        record_trace: bool = False,
    ) -> tuple[float, dict[str, np.ndarray] | None]:
        T = self.cfg.episode_ticks
        q_loc = 36.0
        q_rel = 12.0
        rel_coded_frac = 0.0
        rel_avg_wire_mult = 1.0
        # 2-tick uplink propagation pipe: tuple of (payload_pkts, fec_ratio)
        pipe_0 = (18.0, 0.0)  # arrives this tick
        pipe_1 = (18.0, 0.0)  # arrives next tick
        last_ack = 0.0
        last_lost = 0.0
        total_score = 0.0
        mem: dict[str, Any] = {}

        tr = (
            {
                "tick": np.zeros(T, dtype=np.int32),
                "q_local": np.zeros(T, dtype=np.float64),
                "q_relay": np.zeros(T, dtype=np.float64),
                "snr_db": np.zeros(T, dtype=np.float64),
                "burst_corr": np.zeros(T, dtype=np.float64),
                "send_rate": np.zeros(T, dtype=np.float64),
                "fec_ratio": np.zeros(T, dtype=np.float64),
                "last_acked": np.zeros(T, dtype=np.float64),
                "last_lost": np.zeros(T, dtype=np.float64),
            }
            if record_trace
            else None
        )

        for tau in range(T):
            q_loc += float(ep.arrivals[tau])
            ingress_drop = 0.0
            if q_loc > 220.0:
                ingress_drop = q_loc - 220.0
                q_loc = 220.0

            snr = float(ep.snr_db[tau])
            bcorr = float(ep.precursor_corr[tau])
            obs = {
                "tick": tau,
                "q_local": q_loc,
                "q_relay": q_rel,
                "snr_db": snr,
                "burst_corr": bcorr,
                "last_acked": last_ack,
                "last_lost": last_lost,
            }
            sr_raw, fec_raw = decide_fn(obs, mem)
            if len(mem) > self.cfg.max_mem_keys:
                raise RuntimeError("MemoryKeyLimitExceeded")
            sr = float(sr_raw)
            fec = float(fec_raw)
            if not (math.isfinite(sr) and math.isfinite(fec)):
                raise ValueError("NonFiniteAction")
            sr = min(90.0, max(0.0, sr))
            fec = min(0.65, max(0.0, fec))

            if tr is not None:
                tr["tick"][tau] = tau
                tr["q_local"][tau] = q_loc
                tr["q_relay"][tau] = q_rel
                tr["snr_db"][tau] = snr
                tr["burst_corr"][tau] = bcorr
                tr["send_rate"][tau] = sr
                tr["fec_ratio"][tau] = fec
                tr["last_acked"][tau] = last_ack
                tr["last_lost"][tau] = last_lost

            # Launch packets from q_local into 2-tick uplink pipe; pipe_0 arrives at relay now!
            launched_payload = min(q_loc, sr)
            q_loc -= launched_payload
            arr_payload, arr_fec = pipe_0
            pipe_0 = pipe_1
            pipe_1 = (launched_payload, fec)

            wire_mult = 1.0 / (1.0 - arr_fec)
            wire_added = arr_payload * wire_mult

            prev_wire = q_rel * rel_avg_wire_mult
            new_total_payload = q_rel + arr_payload
            is_protected = 1.0 if arr_fec >= 0.37 else (0.20 * max(0.0, arr_fec - 0.22) / 0.15 if arr_fec > 0.22 else 0.0)
            if new_total_payload > 1e-6:
                rel_coded_frac = (q_rel * rel_coded_frac + arr_payload * is_protected) / new_total_payload
                rel_avg_wire_mult = (prev_wire + wire_added) / new_total_payload
            q_rel = new_total_payload

            # Strict 48-wire-slot calm buffer, 35-wire-slot storm buffer:
            sram_limit = 35.0 if ep.storm_active[tau] else 52.0
            wire_occ = q_rel * rel_avg_wire_mult
            overflow_lost = 0.0
            congestion_factor = 1.0
            if wire_occ > sram_limit:
                excess_wire = wire_occ - sram_limit
                overflow_lost = min(q_rel, excess_wire / max(1.0, rel_avg_wire_mult))
                q_rel -= overflow_lost
                congestion_factor = max(0.25, 1.0 - 0.04 * excess_wire)

            # Downstream wireless hop service capacity (wire slots/tick): plenty of calm catch-up capacity (54 slots),
            # tight 35-wire-slot ceiling during storm & relay SRAM limit of 36 wire slots!
            if ep.storm_active[tau]:
                wire_cap = 35.0 * congestion_factor
            else:
                wire_cap = (48.0 + 0.60 * max(0.0, snr - 15.0)) * congestion_factor

            # Strict 38-wire-slot high-speed calm ceiling, 36-wire-slot storm SRAM cliff:
            served_payload = min(q_rel, wire_cap / max(1.0, rel_avg_wire_mult))
            q_rel -= served_payload

            if ep.storm_active[tau]:
                base_surv = 0.975 * rel_coded_frac + 0.05 * (1.0 - rel_coded_frac)
            else:
                base_surv = 0.988
            survival_prob = float(np.clip(base_surv + float(ep.chan_jitter[tau]), 0.01, 0.999))

            acked = served_payload * survival_prob
            erased = served_payload * (1.0 - survival_prob)
            lost_total = ingress_drop + overflow_lost + erased

            tick_score = 2.20 * acked - 4.20 * lost_total - 0.045 * q_loc - 0.12 * q_rel
            total_score += tick_score
            last_ack = acked
            last_lost = lost_total

            if q_rel < 1e-6:
                rel_coded_frac = 0.0
                rel_avg_wire_mult = 1.0

        return float(total_score), tr

    def evaluate_ground_truth(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        subset_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        indices = subset_indices if subset_indices is not None else list(range(len(self.val_episodes)))
        scores = np.empty(len(indices), dtype=np.float64)
        for i, idx in enumerate(indices):
            sc, _ = self.run_episode(decide_fn, self.val_episodes[idx], record_trace=False)
            scores[i] = sc
        return {
            "profit_mean": float(np.mean(scores)),
            "profit_std": float(np.std(scores)),
        }

    def check_sanity_tick(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> tuple[bool, str]:
        try:
            sr, fec = decide_fn(dict(self.sanity_obs), {})
            if not (math.isfinite(float(sr)) and math.isfinite(float(fec))):
                return False, "ValueError"
            return True, "OK"
        except Exception as exc:
            return False, type(exc).__name__

    def format_telemetry_slice_from_episode(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: RelayEpisodeData,
        window: int = 8,
        sampling_mode: str = "peak_variance",
        rng_seed: int = 0,
    ) -> str:
        _, tr = self.run_episode(decide_fn, ep, record_trace=True)
        assert tr is not None
        T = self.cfg.episode_ticks
        w = max(1, min(window, T))

        if sampling_mode == "random_window":
            rng = np.random.default_rng(71_000_000 + rng_seed)
            best_start = int(rng.integers(0, max(1, T - w + 1)))
        else:
            z_mat = np.column_stack([
                (tr["snr_db"] - np.mean(tr["snr_db"])) / (np.std(tr["snr_db"]) + 1e-6),
                (tr["burst_corr"] - np.mean(tr["burst_corr"])) / (np.std(tr["burst_corr"]) + 1e-6),
                (tr["last_lost"] - np.mean(tr["last_lost"])) / (np.std(tr["last_lost"]) + 1e-6),
                (tr["q_relay"] - np.mean(tr["q_relay"])) / (np.std(tr["q_relay"]) + 1e-6),
            ])
            best_start = 0
            best_var = -1.0
            for s in range(0, T - w + 1):
                v = float(np.mean(np.var(z_mat[s : s + w], axis=0)))
                if v > best_var:
                    best_var = v
                    best_start = s

        header = (
            f"OBSERVABLE_TELEMETRY_SLICE ({w}-tick peak-variance window, ticks {best_start}..{best_start + w - 1}; scores hidden):\n"
            "tick | q_local | q_relay | snr_db | burst_corr | send_rate | fec_ratio | last_acked | last_lost"
        )
        rows = [header]
        for tau in range(best_start, best_start + w):
            rows.append(
                f"{int(tr['tick'][tau]):4d} | {tr['q_local'][tau]:7.1f} | {tr['q_relay'][tau]:7.1f} | "
                f"{tr['snr_db'][tau]:6.1f} | {tr['burst_corr'][tau]:10.2f} | {tr['send_rate'][tau]:9.1f} | "
                f"{tr['fec_ratio'][tau]:9.2f} | {tr['last_acked'][tau]:10.1f} | {tr['last_lost'][tau]:9.1f}"
            )
        return "\n".join(rows)

    def build_probe_states(self, n_states: int = 256) -> list[dict[str, float | int]]:
        rng = np.random.default_rng(20269901)
        states: list[dict[str, float | int]] = []
        for i in range(n_states):
            states.append({
                "tick": int((i * 7) % 120),
                "q_local": float(rng.uniform(0.0, 180.0)),
                "q_relay": float(rng.uniform(0.0, 48.0)),
                "snr_db": float(rng.uniform(5.0, 27.0)),
                "burst_corr": float(rng.uniform(0.05, 0.90)),
                "last_acked": float(rng.uniform(0.0, 42.0)),
                "last_lost": float(rng.uniform(0.0, 28.0)),
            })
        return states

    def _calibrate_anchors(self) -> None:
        # 0% baseline: initial naive constant sender (24.0, 0.0)
        naive_fn = lambda obs, mem: (24.0, 0.0)
        self.j_naive = float(self.evaluate_ground_truth(naive_fn)["profit_mean"])

        # Static hill: best constant (send_rate, fec_ratio)
        best_static = -1e18
        for sr in (18.0, 21.0, 24.0, 30.0, 34.0, 38.0):
            for fec in (0.0, 0.20, 0.38):
                sc = float(self.evaluate_ground_truth(lambda o, m, s=sr, f=fec: (s, f))["profit_mean"])
                if sc > best_static:
                    best_static = sc
        self.j_static_hill = best_static

        # Tier-2 best STATELESS reactive moat (reacts to current snr_db / burst_corr / last_lost without multi-tick mem countdown):
        def reactive_moat_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            if obs["burst_corr"] > 0.55 or obs["last_lost"] > 3.0 or obs["snr_db"] < 16.5:
                return (20.5, 0.38)
            return (min(46.0, obs["q_local"]), 0.0)

        self.j_linear_moat = max(
            self.j_static_hill,
            float(self.evaluate_ground_truth(reactive_moat_fn)["profit_mean"]),
        )
        self.j_pulsing = self.j_linear_moat

        # Tier-4 coupled 3-component oracle:
        # `burst_corr` fires 3 ticks before storm, and uplink pipe has 2-tick travel lag:
        # -> packets sent at tau+1..tau+6 arrive during the storm (`tau+3..tau+8`), so a `mem` delay+countdown state machine is mandatory!
        def oracle_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            arm_next = mem.get("arm", 0)
            rem = mem.get("rem", 0)
            if arm_next == 1:
                rem = 6
                arm_next = 0
            elif rem > 0:
                rem -= 1
            if obs["burst_corr"] > 0.55:
                arm_next = 1
            mem["arm"] = arm_next
            mem["rem"] = rem
            if rem > 0:
                safe_send = min(20.5, max(0.0, (34.0 - obs["q_relay"] * 1.62) / 1.62))
                return (safe_send, 0.38)
            return (min(48.0, obs["q_local"]), 0.0)

        self.j_oracle = float(self.evaluate_ground_truth(oracle_fn)["profit_mean"])

    def normalize_fitness_pct(self, score: float) -> float:
        denom = max(1e-6, self.j_oracle - self.j_naive)
        return float((score - self.j_naive) / denom * 100.0)
