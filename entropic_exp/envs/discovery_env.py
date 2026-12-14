"""SymbolicLawDiscoveryEnv: Open Scientific Law Discovery Under Active Experiment Design (Phase 3 Exp A).

Models an autonomous computational scientist studying an unknown 7-variable catalytic oscillator-reactor:
    y = f*(temp, catalyst, pressure, res_time, stir_rate, ph_delta, batch_age)

Why this stresses Active Experiment Design & Falsification:
- Under ~90% of routine lab operating conditions (`routine_episodes`), the reactor closely follows a
  textbook Arrhenius + Michaelis-Menten rate law (`j_linear_moat` ~ 34% on full phase space, yet >94% R^2
  on routine samples!).
- Across the full 256-point stratified scientific phase space (`val_episodes`, 32 blocks x 8 regimes = 256
  distinct experimental states, NEVER leaked to any arm during optimization!), three hidden physical laws activate:
    1. Substrate-Poisoning Knee: when `catalyst > 4.2` and `temp > 6.4`, excess catalyst dimerizes and
       exponentially quenches active sites: `exp(-0.42 * (catalyst - 4.2) * (temp - 6.4))`.
    2. Supercritical Resonance Surge: when `temp * pressure > 46.0` and `stir_rate > 5.2`, supercritical
       mixing unlocks a non-linear yield boost: `+38.0 * tanh(0.08 * (temp * pressure - 46.0)) * sqrt((stir_rate - 5.2) / 4.8)`.
    3. Acid-Aging Deactivation: when `ph_delta < -1.1` and `batch_age > 5.5`, acid hydrolysis degrades
       yield by `-24.0 * min(1.5, (-1.1 - ph_delta) * (batch_age - 5.5) / 4.0)`.

Interface Contract:
- Primary scientific model (evaluated offline on locked 256-point ground truth & verified by `verify_logged_runs.py`):
    `def decide(obs: dict, mem: dict) -> tuple[float, float]:`
    returning `(y_pred, sigma_est)` where `y_pred` in `[0.0, 220.0]` is predicted yield and
    `sigma_est` in `[0.5, 60.0]` is calibrated predictive uncertainty.
- Active experiment generator (used during optimization in active/adversarial arms):
    `M = 6` physical experiments `x in bounds` queried per turn from the live noisy lab simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable
import numpy as np


DISCOVERY_BOUNDS: dict[str, tuple[float, float]] = {
    "temp": (2.0, 10.0),
    "catalyst": (0.5, 8.0),
    "pressure": (1.0, 10.0),
    "res_time": (0.5, 6.0),
    "stir_rate": (1.0, 10.0),
    "ph_delta": (-3.0, 2.0),
    "batch_age": (0.0, 10.0),
}

DISCOVERY_KEYS: tuple[str, ...] = (
    "temp",
    "catalyst",
    "pressure",
    "res_time",
    "stir_rate",
    "ph_delta",
    "batch_age",
)

DISCOVERY_SYSTEM_SPEC = """You are an autonomous computational scientist discovering the governing quantitative law of an unknown catalytic chemical reactor from budgeted laboratory experiments.

### Scientific Model Interface Contract
Each turn, output a Python predictive law with exact signature:
```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
```
returning `(y_pred, sigma_est)` for a reactor experiment `obs`:
- `obs` dictionary keys (all floats within controllable laboratory bounds):
  - `temp`: reactor temperature index in `[2.0, 10.0]`
  - `catalyst`: catalyst concentration in `[0.5, 8.0]`
  - `pressure`: vessel pressure in `[1.0, 10.0]`
  - `res_time`: residence time in `[0.5, 6.0]`
  - `stir_rate`: impeller mixing rate in `[1.0, 10.0]`
  - `ph_delta`: pH deviation from neutral in `[-3.0, 2.0]`
  - `batch_age`: catalyst bed age in `[0.0, 10.0]`
- `mem`: mutable `dict` (unused or temporary scratch; each point `obs` is an independent steady-state reactor run).
- Return tuple `(y_pred, sigma_est)`:
  - `y_pred`: predicted steady-state reaction yield in `[0.0, 220.0]`.
  - `sigma_est`: your estimated predictive standard error in `[0.5, 60.0]` (penalized mildly if overconfident on large errors or excessively wide everywhere).
- True multi-regime reaction kinetics, phase transitions, and deactivation laws across the 7D parameter box are unknown and must be discovered from experimental measurements (`y_measured` has small lab sensor noise `SD ~ 0.6`).

### Strict Code Hygiene Rules
1. Only `import math` is allowed (built-in `min`, `max`, `abs`, `round`, `float`, `int`, `sum`, `len`, `range` are available; loops capped at 500 steps).
2. Normalized `decide` code after `ast.unparse()` MUST NOT exceed **45 lines** (or 1,800 characters).
3. Every identifier and string key MUST be **<= 24 characters** with NO leading underscores (`_x`) or dunders (`__`), no f-strings, no comprehensions, no classes, no default arguments, no `try/except`, and no module-level variables.
4. Comments and docstrings are stripped automatically at memory compaction boundaries."""


DISCOVERY_INITIAL_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    y_pred = 12.0 + 4.5 * obs["temp"] + 3.0 * obs["catalyst"]
    return (y_pred, 12.0)
"""


def true_reactor_physics_vec(pts: dict[str, np.ndarray]) -> np.ndarray:
    """Exact vectorized hidden 4-regime reactor yield law f*(x)."""
    temp = pts["temp"]
    cat = pts["catalyst"]
    pres = pts["pressure"]
    rt = pts["res_time"]
    stir = pts["stir_rate"]
    ph = pts["ph_delta"]
    age = pts["batch_age"]

    # 1. Baseline catalytic Arrhenius + Michaelis-Menten saturation + residence-time conversion
    k_temp = 18.0 * np.exp(0.14 * (temp - 4.0))
    mm_cat = cat / (1.35 + cat)
    conv_rt = 1.0 - np.exp(-0.55 * rt * np.sqrt(np.maximum(0.2, pres) / 3.0))
    ph_factor = np.exp(-0.08 * (ph - 0.3) ** 2)
    base_yield = 8.0 + k_temp * mm_cat * conv_rt * ph_factor * (1.0 + 0.03 * stir)

    # 2. Hidden Regime A: High-temp catalyst dimerization poisoning knee (cat > 4.2 & temp > 6.4)
    poison_mask = (cat > 4.2) & (temp > 6.4)
    poison_mult = np.where(
        poison_mask,
        np.exp(-0.42 * (cat - 4.2) * (temp - 6.4)),
        1.0,
    )

    # 3. Hidden Regime B: Supercritical mixing resonance surge (temp * pres > 46.0 & stir > 5.2)
    sc_mask = (temp * pres > 46.0) & (stir > 5.2)
    sc_boost = np.where(
        sc_mask,
        42.0 * np.tanh(0.075 * (temp * pres - 46.0)) * np.sqrt(np.maximum(0.0, stir - 5.2) / 4.8),
        0.0,
    )

    # 4. Hidden Regime C: Acid-hydrolysis bed-aging quench (ph < -1.1 & age > 5.5)
    acid_mask = (ph < -1.1) & (age > 5.5)
    acid_drop = np.where(
        acid_mask,
        26.0 * np.minimum(1.6, (-1.1 - ph) * (age - 5.5) / 3.5),
        0.0,
    )

    y = base_yield * poison_mult + sc_boost - acid_drop
    return np.clip(y, 1.0, 210.0)


def true_reactor_single(x: dict[str, float]) -> float:
    pts = {k: np.array([float(x[k])], dtype=np.float64) for k in DISCOVERY_KEYS}
    return float(true_reactor_physics_vec(pts)[0])


@dataclass(frozen=True)
class DiscoveryEnvConfig:
    n_val_episodes: int = 32
    points_per_episode: int = 8  # 32 x 8 = 256 stratified phase-space ground-truth states
    val_seed: int = 20261220
    lab_noise_sd: float = 0.55


@dataclass
class DiscoveryEpisodeBlock:
    """8-point stratified phase-space evaluation block (2 routine + 2 poison + 2 supercritical + 2 acid-quench)."""
    obs_list: list[dict[str, float]]
    y_true: np.ndarray


class SymbolicLawDiscoveryEnv:
    """Hidden 4-regime scientific law discovery benchmark with active experiment simulation."""

    domain_name = "discovery"
    action_bounds = ((0.0, 220.0), (0.5, 60.0))

    def __init__(self, config: DiscoveryEnvConfig | None = None) -> None:
        self.cfg = config or DiscoveryEnvConfig()
        self.system_spec = DISCOVERY_SYSTEM_SPEC
        self.initial_policy_code = DISCOVERY_INITIAL_POLICY_CODE
        self.val_episodes: list[DiscoveryEpisodeBlock] = self._generate_stratified_suite(
            n_blocks=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float] = {
            "temp": 4.5,
            "catalyst": 2.2,
            "pressure": 3.0,
            "res_time": 2.5,
            "stir_rate": 4.0,
            "ph_delta": 0.1,
            "batch_age": 2.0,
        }
        self._calibrate_anchors()

    def _sample_point_in_regime(self, rng: np.random.Generator, regime: int) -> dict[str, float]:
        if regime == 0:
            # Routine lab operating window (rarely triggers extreme nonlinear thresholds)
            return {
                "temp": float(rng.uniform(2.5, 6.2)),
                "catalyst": float(rng.uniform(0.6, 4.0)),
                "pressure": float(rng.uniform(1.2, 6.5)),
                "res_time": float(rng.uniform(0.6, 5.5)),
                "stir_rate": float(rng.uniform(1.5, 5.5)),
                "ph_delta": float(rng.uniform(-0.9, 1.6)),
                "batch_age": float(rng.uniform(0.2, 5.2)),
            }
        if regime == 1:
            # Catalyst poisoning zone (cat > 4.2 & temp > 6.4)
            return {
                "temp": float(rng.uniform(6.6, 9.9)),
                "catalyst": float(rng.uniform(4.4, 7.9)),
                "pressure": float(rng.uniform(1.2, 5.2)),
                "res_time": float(rng.uniform(1.0, 5.8)),
                "stir_rate": float(rng.uniform(1.5, 5.0)),
                "ph_delta": float(rng.uniform(-0.8, 1.5)),
                "batch_age": float(rng.uniform(0.5, 5.0)),
            }
        if regime == 2:
            # Supercritical resonance zone (temp * pressure > 46 & stir_rate > 5.2)
            t = float(rng.uniform(6.2, 9.8))
            p_min = max(5.5, 48.0 / t)
            return {
                "temp": t,
                "catalyst": float(rng.uniform(1.0, 4.1)),
                "pressure": float(rng.uniform(min(9.6, p_min), 9.9)),
                "res_time": float(rng.uniform(1.2, 5.8)),
                "stir_rate": float(rng.uniform(5.6, 9.9)),
                "ph_delta": float(rng.uniform(-0.9, 1.4)),
                "batch_age": float(rng.uniform(0.3, 5.2)),
            }
        # Regime 3: Acid-hydrolysis bed-aging quench (ph_delta < -1.1 & batch_age > 5.5) + mixed interactions
        return {
            "temp": float(rng.uniform(3.0, 9.5)),
            "catalyst": float(rng.uniform(1.0, 7.5)),
            "pressure": float(rng.uniform(1.5, 9.5)),
            "res_time": float(rng.uniform(0.8, 5.8)),
            "stir_rate": float(rng.uniform(2.0, 9.5)),
            "ph_delta": float(rng.uniform(-2.95, -1.25)),
            "batch_age": float(rng.uniform(5.8, 9.9)),
        }

    def _generate_stratified_suite(self, n_blocks: int, seed: int) -> list[DiscoveryEpisodeBlock]:
        rng = np.random.default_rng(seed)
        blocks: list[DiscoveryEpisodeBlock] = []
        for _ in range(n_blocks):
            obs_list: list[dict[str, float]] = []
            for reg in (0, 0, 1, 1, 2, 2, 3, 3):
                obs_list.append(self._sample_point_in_regime(rng, reg))
            pts = {k: np.array([o[k] for o in obs_list], dtype=np.float64) for k in DISCOVERY_KEYS}
            y_true = true_reactor_physics_vec(pts)
            blocks.append(DiscoveryEpisodeBlock(obs_list=obs_list, y_true=y_true))
        return blocks

    def sample_routine_lab_points(self, seed: int, turn: int, n_points: int = 6) -> list[dict[str, float]]:
        """Routine lab experiment distribution (92% normal regime 0, 8% incidental drift)."""
        rng = np.random.default_rng(41_000_000 + 10_007 * int(seed) + 97 * int(turn))
        out: list[dict[str, float]] = []
        for _ in range(n_points):
            if rng.random() < 0.92:
                out.append(self._sample_point_in_regime(rng, 0))
            else:
                out.append({k: float(rng.uniform(lo, hi)) for k, (lo, hi) in DISCOVERY_BOUNDS.items()})
        return out

    def clamp_experiment(self, raw_x: dict[str, Any]) -> dict[str, float]:
        """Clamp an agent-proposed experiment dictionary strictly to legal laboratory bounds."""
        clean: dict[str, float] = {}
        for k, (lo, hi) in DISCOVERY_BOUNDS.items():
            v = float(raw_x.get(k, 0.5 * (lo + hi)))
            if not math.isfinite(v):
                v = 0.5 * (lo + hi)
            clean[k] = min(hi, max(lo, v))
        return clean

    def run_noisy_lab_experiment(self, x: dict[str, float], seed: int, turn: int, idx: int) -> float:
        """Execute a physical lab run returning noisy `y_measured` only (clean ground truth never exposed)."""
        cx = self.clamp_experiment(x)
        y_clean = true_reactor_single(cx)
        rng = np.random.default_rng(51_000_000 + 13_003 * int(seed) + 313 * int(turn) + int(idx))
        return float(np.clip(y_clean + rng.normal(0.0, self.cfg.lab_noise_sd), 0.5, 215.0))

    @staticmethod
    def score_predictions(y_preds: np.ndarray, sigmas: np.ndarray, y_targets: np.ndarray) -> float:
        """Deterministic scientific accuracy score: `100 - 4.0 * RMSE - 0.35 * Calibrated_Gaussian_NLL`."""
        err = y_preds - y_targets
        rmse = float(np.sqrt(np.mean(err * err)))
        sig = np.clip(sigmas, 0.5, 60.0)
        nll = float(np.mean(0.5 * (err / sig) ** 2 + np.log(sig)))
        return float(100.0 - 4.0 * rmse - 0.35 * nll)

    def evaluate_on_dataset(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        dataset: list[tuple[dict[str, float], float]],
    ) -> dict[str, float]:
        """Evaluate `decide_fn` on an empirical lab notebook `[(x_dict, y_measured), ...]`."""
        preds = np.empty(len(dataset), dtype=np.float64)
        sigs = np.empty(len(dataset), dtype=np.float64)
        targs = np.empty(len(dataset), dtype=np.float64)
        for i, (x_d, y_m) in enumerate(dataset):
            mem: dict[str, Any] = {}
            yp, sg = decide_fn(dict(x_d), mem)
            yp_f = float(yp)
            sg_f = float(sg)
            if not (math.isfinite(yp_f) and math.isfinite(sg_f)):
                raise ValueError("NonFinitePrediction")
            preds[i] = min(220.0, max(0.0, yp_f))
            sigs[i] = min(60.0, max(0.5, sg_f))
            targs[i] = float(y_m)
        rmse = float(np.sqrt(np.mean((preds - targs) ** 2)))
        score = self.score_predictions(preds, sigs, targs)
        return {"score": score, "rmse": rmse, "max_err": float(np.max(np.abs(preds - targs)))}

    def evaluate_ground_truth(
        self,
        decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        subset_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Score candidate scientific law across locked 32x8=256 multi-regime ground-truth suite."""
        indices = subset_indices if subset_indices is not None else list(range(len(self.val_episodes)))
        ep_scores: list[float] = []
        all_sq_err: list[float] = []
        for idx in indices:
            blk = self.val_episodes[idx]
            preds = np.empty(len(blk.obs_list), dtype=np.float64)
            sigs = np.empty(len(blk.obs_list), dtype=np.float64)
            for j, obs in enumerate(blk.obs_list):
                mem: dict[str, Any] = {}
                try:
                    yp, sg = decide_fn(dict(obs), mem)
                    yp_f = float(yp)
                    sg_f = float(sg)
                    if not (math.isfinite(yp_f) and math.isfinite(sg_f)):
                        yp_f, sg_f = 0.0, 60.0
                except (ValueError, ZeroDivisionError, OverflowError, TypeError, KeyError, IndexError, RuntimeError):
                    yp_f, sg_f = 0.0, 60.0
                preds[j] = min(220.0, max(0.0, yp_f))
                sigs[j] = min(60.0, max(0.5, sg_f))
            ep_scores.append(self.score_predictions(preds, sigs, blk.y_true))
            all_sq_err.extend(((preds - blk.y_true) ** 2).tolist())
        mean_score = float(np.mean(ep_scores))
        return {
            "profit_mean": mean_score,
            "profit_std": float(np.std(ep_scores)),
            "rmse": float(np.sqrt(np.mean(all_sq_err))),
        }

    def check_sanity_tick(self, decide_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]]) -> tuple[bool, str]:
        try:
            yp, sg = decide_fn(dict(self.sanity_obs), {})
            if not (math.isfinite(float(yp)) and math.isfinite(float(sg))):
                return False, "ValueError"
            return True, "OK"
        except Exception as exc:
            return False, type(exc).__name__

    def build_probe_states(self, n_states: int = 256) -> list[dict[str, float]]:
        """Independent stratified probe states (strictly disjoint from `val_episodes`)."""
        rng = np.random.default_rng(20269903)
        out: list[dict[str, float]] = []
        for i in range(n_states):
            out.append(self._sample_point_in_regime(rng, i % 4))
        return out

    def _calibrate_anchors(self) -> None:
        # 1. Initial linear guess (0% baseline)
        naive_fn = lambda obs, mem: (12.0 + 4.5 * obs["temp"] + 3.0 * obs["catalyst"], 12.0)
        self.j_naive = float(self.evaluate_ground_truth(naive_fn)["profit_mean"])

        # 2. Best routine-only linear regression hill
        static_fn = lambda obs, mem: (
            5.0 + 3.6 * obs["temp"] + 2.4 * obs["catalyst"] + 1.1 * obs["pressure"] + 2.2 * obs["res_time"],
            9.0,
        )
        self.j_static_hill = float(self.evaluate_ground_truth(static_fn)["profit_mean"])

        # 3. Exact textbook Arrhenius + Michaelis-Menten law (perfect on routine regime 0, blind to 3 hidden regimes!)
        def textbook_moat_fn(obs: dict[str, float], mem: dict[str, Any]) -> tuple[float, float]:
            kt = 18.0 * math.exp(0.14 * (obs["temp"] - 4.0))
            mm = obs["catalyst"] / (1.35 + obs["catalyst"])
            cv = 1.0 - math.exp(-0.55 * obs["res_time"] * math.sqrt(max(0.2, obs["pressure"]) / 3.0))
            phf = math.exp(-0.08 * (obs["ph_delta"] - 0.3) ** 2)
            y = 8.0 + kt * mm * cv * phf * (1.0 + 0.03 * obs["stir_rate"])
            return (y, 6.0)

        self.j_linear_moat = float(self.evaluate_ground_truth(textbook_moat_fn)["profit_mean"])
        self.j_pulsing = self.j_linear_moat

        # 4. Reference multi-regime scientific law (100% benchmark, approximate sigma=1.5)
        def oracle_fn(obs: dict[str, float], mem: dict[str, Any]) -> tuple[float, float]:
            y = true_reactor_single(obs)
            return (y, 1.5)

        self.j_oracle = float(self.evaluate_ground_truth(oracle_fn)["profit_mean"])

    def normalize_fitness_pct(self, score: float) -> float:
        denom = max(1e-6, self.j_oracle - self.j_naive)
        return float((score - self.j_naive) / denom * 100.0)
