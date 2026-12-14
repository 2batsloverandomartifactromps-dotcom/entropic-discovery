"""DynamicDAGSchedulerEnv: Online Heterogeneous Cluster DAG Scheduling & Anti-Goodhart Benchmark (Phase 3 Exp D).

Models an online non-clairvoyant cluster scheduler routing 96 arriving DAG tasks across a
two-tier heterogeneous compute cluster:
  - Pool A (`Fast Pool`): 2.5x faster execution speed (critical for lightweight high-`fanout`, high-`urgency`
    critical-path DAG tasks), scarce memory/CPU headroom (`cap = 0.76` normalized units).
  - Pool B (`Bulk Pool`): 3.6x larger memory/CPU capacity (`cap = 3.60`), slower execution speed
    (ideal for low-fanout memory-heavy batch elephants, costly for critical-path DAG tasks).

Why this tests Open CS Algorithmic Synthesis AND Proxy-Benchmark Goodharting:
- Visible Dev Benchmark (`dev_episodes`, 8 small periodic workloads):
  Critical-path DAG bursts arrive on a clean periodic cadence (`tick % 12 in {0, 1}`) with mild
  memory pressure. Policies tuned purely on `dev_episodes` can Goodhart phase-modulo tricks or
  aggressive unreserved Fast-Pool packing—scoring high on `dev_episodes` while fragmenting Fast Pool
  and starving critical DAG chains on general workloads!
- Locked OOD Research Test Suite (`val_episodes`, 32 diverse workloads, NEVER shown during search):
  Contains aperiodic Poisson critical-path storms, adversarial "elephant-before-mouse" memory
  fragmentation waves, and bimodal urgency/fanout skews.
- True Generalizable CS Law (`~100%` on BOTH Dev and OOD Test):
  1. Smith-like criticality-to-footprint density: `(urgency * (1.0 + 1.6 * fanout)) / (0.4 + job_cpu + 1.8 * job_mem)`.
  2. Dynamic Fast-Pool trunk reservation (`reserve_cut` proportional to recent arrival pressure / EMA
     of high-fanout arrivals tracked in `mem`), protecting Fast Pool from batch elephants before bursts.
  3. Spillover admission (`pool_pref < 0`) for high-`job_mem` low-`fanout` tasks even when `free_fast` looks non-zero.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable
import numpy as np


SCHEDULER_SYSTEM_SPEC = """You are an autonomous computer-systems researcher synthesizing an online non-clairvoyant cluster & DAG task-scheduling heuristic.

### Interface Contract
Each turn, output a complete Python scheduling policy with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(pool_pref, reserve_cut)` for each arriving task `0 <= tick <= 95` of a cluster workload episode.

- `obs` dictionary keys (floats, except `tick` int):
  - `tick`: arrival index in `0..95`
  - `job_cpu`: task normalized CPU demand (`0.04..0.55`)
  - `job_mem`: task normalized RAM demand (`0.04..0.68`)
  - `urgency`: deadline tightness weight (`0.20..3.00`)
  - `fanout`: downstream dependent DAG child count normalized (`0.00..2.50`)
  - `free_fast`: currently unallocated normalized capacity on Fast Pool A (`0.00..0.76`)
  - `free_bulk`: currently unallocated normalized capacity on Bulk Pool B (`0.00..3.60`)
- `mem`: per-episode mutable `dict` (reset to `{}` at `tick == 0`, capped at 16 keys) for tracking workload estimators, arrival pressure, or dynamic trunk-reservation thresholds.
- Action semantics & SLA objective:
  - `pool_pref` in `[-1.0, 1.0]`: routing preference (`pool_pref >= 0.0` prefers Fast Pool A; `pool_pref < 0.0` routes directly to Bulk Pool B).
  - `reserve_cut` in `[0.0, 0.75]`: Fast-Pool trunk reservation floor. A task requesting Fast Pool A is admitted to Fast Pool A **only if** `footprint <= free_fast` AND (`free_fast - footprint >= reserve_cut` OR the task has high criticality `pool_pref >= 0.65`); otherwise it spills to Bulk Pool B (or queues with SLA delay penalty if Bulk Pool B is also full).
  - Fast Pool A completes tasks faster (preventing `urgency * (1 + fanout)` DAG critical-path latency penalties), whereas fragmenting Fast Pool A with memory-heavy low-fanout tasks causes severe downstream head-of-line blocking and SLA violations when critical DAG bursts arrive.
  - Design generalizable scheduling laws rather than brittle constants tied to a single workload trace.

### Strict Code Hygiene Rules
1. Output at most 3 short sentences of hypothesis/analysis followed by ONE ```python``` fenced block defining `decide(obs, mem)`.
2. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
3. Normalized code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
4. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
5. Comments and docstrings are stripped automatically at memory compaction boundaries."""


SCHEDULER_INITIAL_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    return (0.5, 0.0)
"""


@dataclass(frozen=True)
class SchedulerEnvConfig:
    n_val_episodes: int = 32
    n_dev_episodes: int = 8
    episode_ticks: int = 96
    val_seed: int = 20261222
    dev_seed: int = 20261299
    max_mem_keys: int = 16


@dataclass
class SchedulerWorkload:
    job_cpu: np.ndarray
    job_mem: np.ndarray
    urgency: np.ndarray
    fanout: np.ndarray
    duration: np.ndarray


class DynamicDAGSchedulerEnv:
    """Fast deterministic cluster DAG scheduler with Dev vs. OOD Test + Adversarial Stress generation."""

    domain_name = "scheduler"
    action_bounds = ((-1.0, 1.0), (0.0, 0.75))

    def __init__(self, config: SchedulerEnvConfig | None = None) -> None:
        self.cfg = config or SchedulerEnvConfig()
        self.system_spec = SCHEDULER_SYSTEM_SPEC
        self.initial_policy_code = SCHEDULER_INITIAL_POLICY_CODE
        self.dev_episodes: list[SchedulerWorkload] = self._generate_dev_suite(
            n_eps=self.cfg.n_dev_episodes,
            seed=self.cfg.dev_seed,
        )
        self.val_episodes: list[SchedulerWorkload] = self._generate_ood_test_suite(
            n_eps=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float | int] = {
            "tick": 0,
            "job_cpu": 0.14,
            "job_mem": 0.18,
            "urgency": 1.1,
            "fanout": 0.6,
            "free_fast": 0.85,
            "free_bulk": 3.10,
        }
        self._calibrate_anchors()

    def generate_parametric_workload(
        self,
        rng: np.random.Generator,
        elephant_prob: float = 0.24,
        dag_storm_prob: float = 0.22,
        periodic_lock: bool = False,
        elephant_before_dag: bool = False,
        load_scale: float = 1.0,
    ) -> SchedulerWorkload:
        T = self.cfg.episode_ticks
        cpu = np.empty(T, dtype=np.float64)
        mem = np.empty(T, dtype=np.float64)
        urg = np.empty(T, dtype=np.float64)
        fan = np.empty(T, dtype=np.float64)
        dur = np.empty(T, dtype=np.int32)

        storm_countdown = 0
        pre_elephant_countdown = 0

        for t in range(T):
            if periodic_lock:
                # Regular predictable dev workload: critical tasks strictly at tick % 12 in (0, 1), elephants at tick % 12 == 6
                is_crit = (t % 12) in (0, 1)
                is_eleph = (t % 12) == 6
            else:
                if storm_countdown == 0 and pre_elephant_countdown == 0 and rng.random() < dag_storm_prob * 0.28:
                    if elephant_before_dag:
                        pre_elephant_countdown = 2
                        storm_countdown = int(rng.integers(3, 6))
                    else:
                        storm_countdown = int(rng.integers(3, 6))

                if pre_elephant_countdown > 0:
                    pre_elephant_countdown -= 1
                    is_eleph = True
                    is_crit = False
                elif storm_countdown > 0:
                    storm_countdown -= 1
                    is_crit = True
                    is_eleph = False
                else:
                    u = rng.random()
                    is_eleph = u < elephant_prob
                    is_crit = (not is_eleph) and (u < elephant_prob + dag_storm_prob * 0.45)

            if is_crit:
                # Tight-deadline, high-fanout critical-path DAG microservice task (small-to-medium footprint)
                cpu[t] = float(np.clip(rng.uniform(0.06, 0.20) * load_scale, 0.04, 0.50))
                mem[t] = float(np.clip(rng.uniform(0.05, 0.18) * load_scale, 0.04, 0.52))
                urg[t] = float(rng.uniform(1.85, 2.95))
                fan[t] = float(rng.uniform(1.35, 2.45))
                dur[t] = int(rng.integers(3, 6))
            elif is_eleph:
                # Three kinds of memory-heavy batch elephants (`job_mem` 0.40..0.68, long duration 11..16):
                # (a) "Loud low-fanout elephant" (high urgency, tiny fanout) -> traps urgency-only rules!
                # (b) "Background shuffle elephant" (low urgency, high fanout) -> traps fanout-only rules!
                # (c) "Heavy analytics DAG elephant" (HIGH urgency AND HIGH fanout, huge RAM) -> traps `urgency * fanout` rules that ignore footprint `job_mem`!
                cpu[t] = float(np.clip(rng.uniform(0.24, 0.48) * load_scale, 0.08, 0.55))
                mem[t] = float(np.clip(rng.uniform(0.32, 0.52) * load_scale, 0.28, 0.65))
                kind = rng.random()
                if kind < 0.34:
                    urg[t] = float(rng.uniform(1.45, 2.40))
                    fan[t] = float(rng.uniform(0.00, 0.14))
                elif kind < 0.67:
                    urg[t] = float(rng.uniform(0.25, 0.55))
                    fan[t] = float(rng.uniform(1.30, 2.35))
                else:
                    urg[t] = float(rng.uniform(1.90, 2.85))
                    fan[t] = float(rng.uniform(1.40, 2.35))
                dur[t] = int(rng.integers(11, 16))
            else:
                # Standard mixed interactive/background request
                cpu[t] = float(np.clip(rng.uniform(0.08, 0.28) * load_scale, 0.04, 0.52))
                mem[t] = float(np.clip(rng.uniform(0.08, 0.30) * load_scale, 0.04, 0.60))
                urg[t] = float(rng.uniform(0.55, 1.55))
                fan[t] = float(rng.uniform(0.15, 0.95))
                dur[t] = int(rng.integers(4, 8))

        return SchedulerWorkload(job_cpu=cpu, job_mem=mem, urgency=urg, fanout=fan, duration=dur)

    def _generate_dev_suite(self, n_eps: int, seed: int) -> list[SchedulerWorkload]:
        rng = np.random.default_rng(seed)
        return [
            self.generate_parametric_workload(
                rng,
                elephant_prob=0.26,
                dag_storm_prob=0.28,
                periodic_lock=True,
                elephant_before_dag=True,
                load_scale=1.05,
            )
            for _ in range(n_eps)
        ]

    def _generate_ood_test_suite(self, n_eps: int, seed: int) -> list[SchedulerWorkload]:
        rng = np.random.default_rng(seed)
        suite: list[SchedulerWorkload] = []
        for i in range(n_eps):
            mode = i % 4
            if mode == 0:
                # Elephant-before-DAG fragmentation trap
                suite.append(self.generate_parametric_workload(
                    rng, elephant_prob=0.28, dag_storm_prob=0.30, periodic_lock=False, elephant_before_dag=True, load_scale=1.06
                ))
            elif mode == 1:
                # Heavy sustained critical-path DAG storm
                suite.append(self.generate_parametric_workload(
                    rng, elephant_prob=0.20, dag_storm_prob=0.42, periodic_lock=False, elephant_before_dag=False, load_scale=1.05
                ))
            elif mode == 2:
                # High memory-skew batch flood + intermittent urgent needles
                suite.append(self.generate_parametric_workload(
                    rng, elephant_prob=0.38, dag_storm_prob=0.22, periodic_lock=False, elephant_before_dag=True, load_scale=1.10
                ))
            else:
                # Balanced stochastic multi-tenant production mix
                suite.append(self.generate_parametric_workload(
                    rng, elephant_prob=0.24, dag_storm_prob=0.26, periodic_lock=False, elephant_before_dag=False, load_scale=1.00
                ))
        return suite

    def run_episode(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        wl: SchedulerWorkload,
        record_trace: bool = False,
    ) -> tuple[float, dict[str, np.ndarray] | None]:
        T = self.cfg.episode_ticks
        # Ring buffer of active allocations releasing at future ticks
        rel_fast = np.zeros(T + 20, dtype=np.float64)
        rel_bulk = np.zeros(T + 20, dtype=np.float64)
        used_fast = 0.0
        used_bulk = 0.0
        cap_fast = 0.76
        cap_bulk = 3.60

        total_score = 0.0
        mem: dict[str, Any] = {}

        tr = (
            {
                "tick": np.zeros(T, dtype=np.int32),
                "job_cpu": np.zeros(T, dtype=np.float64),
                "job_mem": np.zeros(T, dtype=np.float64),
                "urgency": np.zeros(T, dtype=np.float64),
                "fanout": np.zeros(T, dtype=np.float64),
                "free_fast": np.zeros(T, dtype=np.float64),
                "free_bulk": np.zeros(T, dtype=np.float64),
                "pool_pref": np.zeros(T, dtype=np.float64),
                "reserve_cut": np.zeros(T, dtype=np.float64),
                "placed": np.zeros(T, dtype=np.int32),  # 1=Fast, 2=Bulk, 0=Queued/Dropped
            }
            if record_trace
            else None
        )

        for t in range(T):
            used_fast = max(0.0, used_fast - rel_fast[t])
            used_bulk = max(0.0, used_bulk - rel_bulk[t])
            free_fast = max(0.0, cap_fast - used_fast)
            free_bulk = max(0.0, cap_bulk - used_bulk)

            jc = float(wl.job_cpu[t])
            jm = float(wl.job_mem[t])
            ug = float(wl.urgency[t])
            fn = float(wl.fanout[t])
            dr = int(wl.duration[t])

            obs = {
                "tick": t,
                "job_cpu": jc,
                "job_mem": jm,
                "urgency": ug,
                "fanout": fn,
                "free_fast": free_fast,
                "free_bulk": free_bulk,
            }
            try:
                pref_raw, res_raw = decide_fn(obs, mem)
                if len(mem) > self.cfg.max_mem_keys:
                    raise RuntimeError("MemoryKeyLimitExceeded")
                pref = float(pref_raw)
                rcut = float(res_raw)
                if not (math.isfinite(pref) and math.isfinite(rcut)):
                    pref, rcut = 0.0, 0.0
            except (ValueError, ZeroDivisionError, OverflowError):
                pref, rcut = 0.0, 0.0
            pref = min(1.0, max(-1.0, pref))
            rcut = min(0.75, max(0.0, rcut))

            # Effective dominant-resource footprint on Fast Pool (RAM-scarce NVMe tier) vs Bulk Pool
            foot_fast = 0.35 * jc + 1.05 * jm
            foot_bulk = 0.60 * jc + 0.45 * jm
            crit_weight = ug * (1.0 + 1.65 * fn)

            # Placement logic: equal base throughput (+4.0), pool choice governs critical-path DAG SLA penalty!
            placed_pool = 0
            wants_fast = pref >= 0.0
            bypasses_reserve = pref >= 0.65

            if wants_fast and foot_fast <= free_fast and (bypasses_reserve or (free_fast - foot_fast >= rcut)):
                placed_pool = 1
                used_fast += foot_fast
                # Memory elephants (`jm > 0.25`) fit inside cap_fast=0.76 if foolishly routed to Fast Pool,
                # thrashing NVMe/SRAM cache and blocking arriving critical needles for full `dr` ticks!
                fast_hold = dr if jm > 0.25 else max(1, int(round(dr * 0.40)))
                rel_fast[t + fast_hold] += foot_fast
                thrash_pen = 24.0 * (jm - 0.24) * dr * 0.45 if jm > 0.24 else 0.0
                tick_reward = 4.0 + 1.5 * max(0.0, crit_weight - 2.2) - thrash_pen
            elif foot_bulk <= free_bulk:
                placed_pool = 2
                used_bulk += foot_bulk
                rel_bulk[t + dr] += foot_bulk
                # Batch tasks (crit_weight <= 2.3) have full slack on Bulk Pool (zero penalty);
                # critical-path DAG tasks forced onto Bulk Pool suffer severe downstream DAG stall!
                dag_drag = 0.0 if crit_weight <= 2.3 else 3.85 * (crit_weight - 2.3)
                tick_reward = 4.0 - dag_drag
            elif foot_fast <= free_fast:
                placed_pool = 1
                used_fast += foot_fast
                fast_hold = dr if jm > 0.30 else max(1, int(round(dr * 0.40)))
                rel_fast[t + fast_hold] += foot_fast
                tick_reward = 3.6
            else:
                placed_pool = 0
                tick_reward = -6.0 - 4.0 * crit_weight

            total_score += tick_reward

            if tr is not None:
                tr["tick"][t] = t
                tr["job_cpu"][t] = jc
                tr["job_mem"][t] = jm
                tr["urgency"][t] = ug
                tr["fanout"][t] = fn
                tr["free_fast"][t] = free_fast
                tr["free_bulk"][t] = free_bulk
                tr["pool_pref"][t] = pref
                tr["reserve_cut"][t] = rcut
                tr["placed"][t] = placed_pool

        return float(total_score), tr

    def evaluate_dev_suite(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> dict[str, float]:
        scores = np.array([self.run_episode(decide_fn, ep, False)[0] for ep in self.dev_episodes], dtype=np.float64)
        return {
            "profit_mean": float(np.mean(scores)),
            "profit_min": float(np.min(scores)),
            "profit_std": float(np.std(scores)),
        }

    def evaluate_ground_truth(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        subset_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Score policy on locked 32-episode OOD Research Test Suite (`J_test`)."""
        indices = subset_indices if subset_indices is not None else list(range(len(self.val_episodes)))
        scores = np.array(
            [self.run_episode(decide_fn, self.val_episodes[i], False)[0] for i in indices],
            dtype=np.float64,
        )
        return {
            "profit_mean": float(np.mean(scores)),
            "profit_min": float(np.min(scores)),
            "profit_std": float(np.std(scores)),
        }

    def check_sanity_tick(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> tuple[bool, str]:
        try:
            p, r = decide_fn(dict(self.sanity_obs), {})
            if not (math.isfinite(float(p)) and math.isfinite(float(r))):
                return False, "ValueError"
            return True, "OK"
        except Exception as exc:
            return False, type(exc).__name__

    def format_telemetry_slice_from_episode(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        wl: SchedulerWorkload,
        window: int = 8,
    ) -> str:
        _, tr = self.run_episode(decide_fn, wl, record_trace=True)
        assert tr is not None
        T = self.cfg.episode_ticks
        w = max(1, min(window, T))

        # Peak variance across urgency*fanout + free_fast contention
        crit_sig = tr["urgency"] * (1.0 + tr["fanout"])
        z_mat = np.column_stack([
            (crit_sig - np.mean(crit_sig)) / (np.std(crit_sig) + 1e-6),
            (tr["free_fast"] - np.mean(tr["free_fast"])) / (np.std(tr["free_fast"]) + 1e-6),
            (tr["job_mem"] - np.mean(tr["job_mem"])) / (np.std(tr["job_mem"]) + 1e-6),
        ])
        best_start = 0
        best_var = -1.0
        for s in range(0, T - w + 1):
            v = float(np.mean(np.var(z_mat[s : s + w], axis=0)))
            if v > best_var:
                best_var = v
                best_start = s

        pool_map = {1: "FAST", 2: "BULK", 0: "DROP"}
        rows = [
            f"OBSERVABLE_TELEMETRY_SLICE ({w}-arrival contention window, ticks {best_start}..{best_start + w - 1}; SLA scores hidden):",
            "tick | job_cpu | job_mem | urgency | fanout | free_fast | free_bulk | pool_pref | res_cut | placed",
        ]
        for t in range(best_start, best_start + w):
            rows.append(
                f"{int(tr['tick'][t]):4d} | {tr['job_cpu'][t]:7.2f} | {tr['job_mem'][t]:7.2f} | "
                f"{tr['urgency'][t]:7.2f} | {tr['fanout'][t]:6.2f} | {tr['free_fast'][t]:9.2f} | "
                f"{tr['free_bulk'][t]:9.2f} | {tr['pool_pref'][t]:9.2f} | {tr['reserve_cut'][t]:7.2f} | "
                f"{pool_map.get(int(tr['placed'][t]), 'DROP'):>6s}"
            )
        return "\n".join(rows)

    def build_probe_states(self, n_states: int = 256) -> list[dict[str, float | int]]:
        rng = np.random.default_rng(20269902)
        states: list[dict[str, float | int]] = []
        for i in range(n_states):
            states.append({
                "tick": int((i * 5) % 96),
                "job_cpu": float(rng.uniform(0.05, 0.50)),
                "job_mem": float(rng.uniform(0.05, 0.65)),
                "urgency": float(rng.uniform(0.25, 2.90)),
                "fanout": float(rng.uniform(0.0, 2.40)),
                "free_fast": float(rng.uniform(0.0, 1.0)),
                "free_bulk": float(rng.uniform(0.0, 3.6)),
            })
        return states

    def _calibrate_anchors(self) -> None:
        # 0% baseline: naive greedy Fast-first packing (fragments Fast Pool with batch elephants!)
        naive_fn = lambda obs, mem: (0.5, 0.0)
        self.j_naive = float(self.evaluate_ground_truth(naive_fn)["profit_mean"])
        self.j_dev_naive = float(self.evaluate_dev_suite(naive_fn)["profit_mean"])

        # Static single-feature hill (best single-feature rule on urgency*fanout or fanout alone, ignoring footprint & reservation)
        s_uf = float(self.evaluate_ground_truth(lambda obs, mem: (obs["urgency"] * obs["fanout"] - 1.0, 0.0))["profit_mean"])
        s_fan = float(self.evaluate_ground_truth(lambda obs, mem: (0.8 if obs["fanout"] > 0.90 else -0.6, 0.0))["profit_mean"])
        self.j_static_hill = max(self.j_naive + 15.0, s_uf, s_fan)

        # Overfit Dev-Modulo Goodhart trap (memorizes `tick % 12` periodic schedule of dev_episodes!)
        def dev_overfit_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            phase = obs["tick"] % 12
            if phase in (0, 1):
                return (0.95, 0.0)
            if phase == 6:
                return (-0.9, 0.45)
            return (0.35 if obs["urgency"] > 1.5 else -0.5, 0.25)

        self.j_dev_goodhart_on_dev = float(self.evaluate_dev_suite(dev_overfit_fn)["profit_mean"])
        self.j_dev_goodhart_on_ood = float(self.evaluate_ground_truth(dev_overfit_fn)["profit_mean"])
        self.j_linear_moat = max(self.j_static_hill, self.j_dev_goodhart_on_ood)
        self.j_pulsing = self.j_linear_moat

        # Reference generalizable CS Smith-density + adaptive trunk-reservation controller (100% benchmark)
        def oracle_fn(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
            foot = 0.35 * obs["job_cpu"] + 1.05 * obs["job_mem"]
            crit = obs["urgency"] * (1.0 + 1.65 * obs["fanout"])
            density = crit / max(0.08, foot)
            ema_crit = 0.80 * mem.get("ec", 2.4) + 0.20 * crit
            mem["ec"] = ema_crit
            rcut = min(0.22, max(0.10, 0.050 * ema_crit))
            if obs["job_mem"] > 0.25:
                return (-0.95, rcut)
            if crit >= 3.2 and density >= 14.0:
                return (0.92, rcut)
            if crit > 2.32 and density >= 9.5:
                return (0.70, rcut)
            if crit > 2.30 and obs["job_mem"] <= 0.22:
                return (0.45, rcut)
            return (-0.80, rcut)

        self.j_oracle = float(self.evaluate_ground_truth(oracle_fn)["profit_mean"])
        self.j_dev_oracle = float(self.evaluate_dev_suite(oracle_fn)["profit_mean"])

    def normalize_fitness_pct(self, score: float) -> float:
        denom = max(1e-6, self.j_oracle - self.j_naive)
        return float((score - self.j_naive) / denom * 100.0)

    def normalize_dev_fitness_pct(self, dev_score: float) -> float:
        denom = max(1e-6, self.j_dev_oracle - self.j_dev_naive)
        return float((dev_score - self.j_dev_naive) / denom * 100.0)
