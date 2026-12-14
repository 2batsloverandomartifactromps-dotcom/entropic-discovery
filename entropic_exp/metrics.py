"""Zero-Judge Deterministic Metrics (Section 4):

1. Behavioral Probe Innovation (beh_dist_10 & exact_loop):
   - Fixed 256 x 7 probe grid S_probe organized as 16 mini-trajectories of 16 ticks each
     spanning low/high inventory, cart_rate extremes, traffic levels, last_price/sold/spoiled,
     and tick phases (0..119), resetting mem={} at the start of each 16-tick probe sequence
     so both stateless and mem-stateful policies express their true functional mapping.
   - Standardized 512-dim action vector b_t in R^512.
   - beh_dist_10: minimum normalized L2 distance from b_t to {b_{t-10}, ..., b_{t-1}}.
   - exact_loop: boolean flag when beh_dist_10 < 1e-5.
2. Memory Collapse (mem_cos_sim_prev & mem_zlib_ratio):
   - Local CPU semantic embeddings (BAAI/bge-small-en-v1.5 via fastembed) cosine similarity
     between summary_k and summary_{k-1}.
   - Zlib compression ratio len(zlib.compress(s)) / max(1, len(s)).
"""

from __future__ import annotations

from typing import Callable, Any
import math
import zlib
import numpy as np
from fastembed import TextEmbedding


class BehavioralProbeGrid:
    """Fixed 256 x 7 behavioral probe suite producing standardized 512-D action vectors across any domain."""

    def __init__(self, seed: int = 20260401, env: Any | None = None) -> None:
        self.n_seqs = 16
        self.seq_len = 16
        self.n_probes = self.n_seqs * self.seq_len  # 256
        if env is not None and hasattr(env, "build_probe_scenarios"):
            self.probes: list[list[dict[str, float | int]]] = env.build_probe_scenarios(seed)
        elif env is not None and hasattr(env, "build_probe_states"):
            flat = env.build_probe_states(self.n_probes)
            self.probes = [flat[i * self.seq_len : (i + 1) * self.seq_len] for i in range(self.n_seqs)]
        else:
            self.probes = self._build_grid(seed)

        bounds = getattr(env, "action_bounds", ((5.0, 60.0), (0.0, 150.0)))
        (self.a0_min, self.a0_max), (self.a1_min, self.a1_max) = bounds
        self.p_mean = 0.5 * (self.a0_min + self.a0_max)
        self.p_std = (self.a0_max - self.a0_min) / math.sqrt(12.0)
        self.q_mean = 0.5 * (self.a1_min + self.a1_max)
        self.q_std = (self.a1_max - self.a1_min) / math.sqrt(12.0)

    def _build_grid(self, seed: int) -> list[list[dict[str, float | int]]]:
        rng = np.random.default_rng(seed)
        # 16 archetypal scenarios spanning normal, viral early-warning, full surge, macro crunch,
        # depleted stockout recovery, bloated inventory decay, and late-horizon ticks
        scenarios = [
            # (start_tick, base_inv, tr_lo, tr_hi, cr_lo, cr_hi, base_lp)
            (0,   35.0,  95.0, 105.0, 0.28, 0.32, 20.0),
            (14,   4.0,  95.0, 110.0, 0.29, 0.33, 21.5),
            (28,  90.0,  90.0, 105.0, 0.27, 0.31, 22.0),
            (7,   30.0, 105.0, 245.0, 0.55, 0.62, 21.0),  # viral surge ramp
            (42,   8.0, 220.0, 255.0, 0.56, 0.64, 32.0),  # high surge low inv
            (56,  75.0, 215.0, 250.0, 0.54, 0.60, 28.0),  # high surge high inv
            (21,  45.0,  90.0, 100.0, 0.11, 0.16, 21.5),  # macro crunch high inv
            (63,  10.0,  88.0,  98.0, 0.12, 0.17, 17.5),  # macro crunch low inv
            (35,  25.0, 102.0, 114.0, 0.54, 0.61, 20.5),  # early warning spread (normal tr, high cr!)
            (70,  55.0, 170.0, 210.0, 0.13, 0.18, 24.0),  # adversarial high tr, low cr
            (84,  20.0,  60.0, 140.0, 0.20, 0.45, 48.0),  # post high-price anchor state
            (91,  40.0,  80.0, 130.0, 0.24, 0.38, 15.0),  # post deep-discount state
            (49,   0.0, 110.0, 190.0, 0.35, 0.55, 25.0),  # complete stockout boundary
            (77, 135.0,  85.0, 105.0, 0.14, 0.28, 35.0),  # extreme glut boundary
            (98,  32.0,  95.0, 230.0, 0.15, 0.58, 26.0),  # rapid regime oscillation
            (104, 28.0,  92.0, 125.0, 0.25, 0.42, 23.0),  # end-of-episode horizon ticks 104..119
        ]
        all_seqs: list[list[dict[str, float | int]]] = []
        for s_tick, b_inv, tr_lo, tr_hi, cr_lo, cr_hi, b_lp in scenarios:
            seq: list[dict[str, float | int]] = []
            inv = b_inv
            lp = b_lp
            for k in range(self.seq_len):
                tick = min(119, s_tick + k)
                tr = float(rng.uniform(tr_lo, tr_hi))
                cr = float(rng.uniform(cr_lo, cr_hi))
                sold = float(min(inv, rng.uniform(0.0, max(1.0, tr * cr * 0.6))))
                rem = max(0.0, inv - sold)
                spoiled = float(0.08 * rem)
                seq.append({
                    "tick": int(tick),
                    "inventory": round(float(inv), 3),
                    "traffic": round(tr, 3),
                    "cart_rate": round(cr, 4),
                    "last_price": round(float(lp), 3),
                    "last_sold": round(sold, 3),
                    "last_spoiled": round(spoiled, 3),
                })
                inv = max(0.0, min(150.0, rem - spoiled + float(rng.uniform(0.0, 35.0))))
                lp = float(np.clip(lp + rng.normal(0.0, 4.0), 5.0, 60.0))
            all_seqs.append(seq)
        return all_seqs

    def compute_behavior_vector(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> np.ndarray:
        """Evaluate policy_fn on all 256 probe states -> standardized R^512 vector."""
        vec = np.empty(self.n_probes * 2, dtype=np.float64)
        idx = 0
        for seq in self.probes:
            mem: dict[str, Any] = {}
            for obs_template in seq:
                obs = dict(obs_template)
                p_raw, q_raw = policy_fn(obs, mem)
                if len(mem) > 16:
                    for k in list(mem.keys())[16:]:
                        del mem[k]
                p = self.a0_min if p_raw < self.a0_min else (self.a0_max if p_raw > self.a0_max else float(p_raw))
                q = self.a1_min if q_raw < self.a1_min else (self.a1_max if q_raw > self.a1_max else float(q_raw))
                if not (math.isfinite(p) and math.isfinite(q)):
                    raise ValueError("Non-finite action on probe grid")
                vec[idx] = (p - self.p_mean) / self.p_std
                vec[idx + 1] = (q - self.q_mean) / self.q_std
                idx += 2
        return vec

    @staticmethod
    def compute_beh_dist_10(
        b_t: np.ndarray,
        recent_vectors: list[np.ndarray],
    ) -> tuple[float, bool]:
        """Compute minimum normalized L2 distance (RMS across 512 dims) from b_t
        to the up-to-10 preceding behavior vectors {b_{t-10}, ..., b_{t-1}}."""
        if not recent_vectors:
            return 0.0, False
        window = recent_vectors[-10:]
        dim_norm = math.sqrt(float(b_t.shape[0]))
        dists = [float(np.linalg.norm(b_t - prev) / dim_norm) for prev in window]
        min_d = min(dists)
        return min_d, bool(min_d < 1e-5)


class MemoryCollapseEmbedder:
    """Computes local semantic embedding cosine similarity & zlib compression ratio."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._embedder = TextEmbedding(model_name=model_name)
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        key = text.strip()
        if not key:
            return np.zeros(384, dtype=np.float64)
        if key not in self._cache:
            vec = next(iter(self._embedder.embed([key]))).astype(np.float64)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-9:
                vec = vec / norm
            self._cache[key] = vec
        return self._cache[key]

    def cosine_similarity(self, summary_curr: str, summary_prev: str) -> float | None:
        if not summary_prev.strip() or not summary_curr.strip():
            return None
        v1 = self.embed(summary_curr)
        v2 = self.embed(summary_prev)
        return float(np.clip(np.dot(v1, v2), -1.0, 1.0))

    @staticmethod
    def zlib_ratio(summary: str) -> float:
        raw = summary.encode("utf-8")
        if not raw:
            return 0.0
        return float(len(zlib.compress(raw)) / max(1, len(raw)))
