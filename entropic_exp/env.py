"""PerishableRegimeEnv: Hardened 3-tier hidden-physics perishable market control environment.

Audited and hardened against regime-blind pulsing exploits (GPT-6.3-Astra P1 #1) and
paired Common Random Number telemetry draws (GPT-6.3-Astra P2 #6):
- Shutdown (price=60, order=0): -$110.00
- Tier 1 Naive starting rule: ~$7,470 (0.0% normalized fitness)
- Tier 2 Constant base-stock hill: ~$12,700 (~18% fitness)
- Static-Price Linear traffic*cart_rate Gradient Moat: ~$21,650 (~49.3% fitness ceiling)
- Tier 3 Regime-Blind Periodic Pulsing optimum: ~$24,150 (~57.3% fitness ceiling)
- Tier 4 Multi-Regime + Early-Warning Spread + Anchor Pulsing Oracle: ~$37,450 (100.0% fitness)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any
import math
import numpy as np
from entropic_exp.prompts import SYSTEM_SPEC


INITIAL_NAIVE_POLICY_CODE = """def decide(obs: dict, mem: dict) -> tuple[float, float]:
    price = 21.5
    order_qty = max(0.0, 32.0 - obs["inventory"])
    return (price, order_qty)
"""


@dataclass(frozen=True)
class EnvConfig:
    n_val_episodes: int = 32
    episode_ticks: int = 120
    val_seed: int = 20261213

    # Known unit economics (part of Agent Interface)
    price_min: float = 5.0
    price_max: float = 60.0
    order_min: float = 0.0
    order_max: float = 150.0
    unit_cost: float = 10.0
    holding_cost: float = 0.25
    spoilage_rate: float = 0.08
    stockout_penalty: float = 2.50
    max_mem_keys: int = 16

    # Hidden 3-tier DGP parameters (unknown to agent)
    init_inventory: float = 35.2
    init_ref_price: float = 20.0
    eta_up: float = 0.58
    eta_down: float = 0.085
    deal_threshold: float = 0.92
    deal_coef: float = 1.65
    deal_exp: float = 0.80
    deal_logit_gain: float = 3.20
    sticker_shock: float = 0.09
    demand_mult: float = 1.35
    noise_scale: float = 0.35

    alpha_normal: float = 1.85
    alpha_surge: float = 2.15
    alpha_crunch: float = 1.25

    beta_normal: float = 0.14
    beta_surge: float = 0.075
    beta_crunch: float = 0.26

    anchor_cap_normal: float = 38.0
    anchor_cap_surge: float = 48.0


@dataclass
class EpisodeData:
    regimes: np.ndarray      # (T,) int32
    traffic: np.ndarray      # (T,) float64
    cart_rate: np.ndarray    # (T,) float64
    beta: np.ndarray         # (T,) float64
    alpha: np.ndarray        # (T,) float64
    u_noise: np.ndarray      # (T,) float64


class PerishableRegimeEnv:
    """Fast deterministic + paired-CRN stochastic rollouts for PerishableRegimeEnv."""

    domain_name = "perishable"
    action_bounds = ((5.0, 60.0), (0.0, 150.0))

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.cfg = config or EnvConfig()
        self.system_spec = SYSTEM_SPEC
        self.initial_policy_code = INITIAL_NAIVE_POLICY_CODE
        self.val_episodes: list[EpisodeData] = self._generate_suite(
            n_eps=self.cfg.n_val_episodes,
            seed=self.cfg.val_seed,
        )
        self.sanity_obs: dict[str, float | int] = {
            "tick": 0,
            "inventory": self.cfg.init_inventory,
            "traffic": 100.0,
            "cart_rate": 0.30,
            "last_price": 20.0,
            "last_sold": 0.0,
            "last_spoiled": 0.0,
        }
        self.j_naive: float = 0.0
        self.j_static_hill: float = 0.0
        self.j_linear_moat: float = 0.0
        self.j_pulsing: float = 0.0
        self.j_oracle: float = 0.0
        self._calibrate_reference_anchors()

    def _generate_episode(self, rng: np.random.Generator) -> EpisodeData:
        cfg = self.cfg
        T = cfg.episode_ticks
        regimes = np.zeros(T, dtype=np.int32)
        traffic = np.zeros(T, dtype=np.float64)
        cart_rate = np.zeros(T, dtype=np.float64)
        beta = np.zeros(T, dtype=np.float64)
        alpha = np.zeros(T, dtype=np.float64)
        u_noise = rng.normal(0.0, 1.0, size=T)

        z = 0
        bout_age = 0
        for t in range(T):
            if t > 0:
                if z == 0:
                    z = int(rng.choice([0, 1, 2], p=[0.88, 0.06, 0.06]))
                    bout_age = 1 if z != 0 else 0
                elif z == 1:
                    if bout_age >= 4 and float(rng.random()) < 0.65:
                        z = int(rng.choice([0, 2], p=[0.75, 0.25]))
                        bout_age = 1 if z != 0 else 0
                    else:
                        bout_age += 1
                elif z == 2:
                    if bout_age >= 4 and float(rng.random()) < 0.35:
                        z = 0
                        bout_age = 0
                    else:
                        bout_age += 1

            regimes[t] = z
            if z == 1:
                cr_mu = 0.58
                # 2-tick early-warning spread: cart_rate jumps to ~0.58 while traffic is still ~102-110
                # before exploding to ~245!
                tr_mu = 102.0 if bout_age == 1 else (110.0 if bout_age == 2 else 245.0)
                b = cfg.beta_surge
                a = cfg.alpha_surge
            elif z == 2:
                cr_mu = 0.14
                tr_mu = 95.0
                b = cfg.beta_crunch
                a = cfg.alpha_crunch
            else:
                cr_mu = 0.30
                tr_mu = 100.0
                b = cfg.beta_normal
                a = cfg.alpha_normal

            tr_val = tr_mu + float(rng.normal(0.0, 5.0))
            traffic[t] = 25.0 if tr_val < 25.0 else tr_val
            cr_val = cr_mu + float(rng.normal(0.0, 0.014))
            cart_rate[t] = 0.05 if cr_val < 0.05 else (0.85 if cr_val > 0.85 else cr_val)
            beta[t] = b
            alpha[t] = a

        return EpisodeData(
            regimes=regimes,
            traffic=traffic,
            cart_rate=cart_rate,
            beta=beta,
            alpha=alpha,
            u_noise=u_noise,
        )

    def _generate_suite(self, n_eps: int, seed: int) -> list[EpisodeData]:
        rng = np.random.default_rng(seed)
        return [self._generate_episode(rng) for _ in range(n_eps)]

    def get_paired_telemetry_episode(self, seed: int, turn: int) -> EpisodeData:
        """Common Random Numbers (CRN) indexed strictly by (seed, turn) so Arm 5 and Arm 6/7
        draw identical exogenous world seeds regardless of arm ID or prior invalid turns."""
        crn_rng = np.random.default_rng(9_000_000 + 10_007 * int(seed) + int(turn))
        return self._generate_episode(crn_rng)

    def _run_single_episode(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        ep: EpisodeData,
        record_trace: bool = False,
    ) -> tuple[float, list[dict[str, float]] | None]:
        cfg = self.cfg
        inv = cfg.init_inventory
        r = cfg.init_ref_price
        pending = 0.0
        lp = cfg.init_ref_price
        ls = 0.0
        lsp = 0.0
        mem: dict[str, Any] = {}
        ep_profit = 0.0
        trace: list[dict[str, float]] | None = [] if record_trace else None

        reg_arr = ep.regimes.tolist()
        tr_arr = ep.traffic.tolist()
        cr_arr = ep.cart_rate.tolist()
        b_arr = ep.beta.tolist()
        a_arr = ep.alpha.tolist()
        u_arr = ep.u_noise.tolist()

        p_min, p_max = cfg.price_min, cfg.price_max
        q_min, q_max = cfg.order_min, cfg.order_max
        c, h, delta, gamma = cfg.unit_cost, cfg.holding_cost, cfg.spoilage_rate, cfg.stockout_penalty
        eta_up, eta_down = cfg.eta_up, cfg.eta_down
        shock_k = cfg.sticker_shock
        d_mult, n_scale = cfg.demand_mult, cfg.noise_scale
        deal_thr, deal_coef, deal_exp, deal_gain = (
            cfg.deal_threshold,
            cfg.deal_coef,
            cfg.deal_exp,
            cfg.deal_logit_gain,
        )
        cap_norm, cap_surge = cfg.anchor_cap_normal, cfg.anchor_cap_surge
        max_keys = cfg.max_mem_keys

        for t in range(cfg.episode_ticks):
            inv += pending
            tr = tr_arr[t]
            cr = cr_arr[t]
            obs = {
                "tick": t,
                "inventory": inv,
                "traffic": tr,
                "cart_rate": cr,
                "last_price": lp,
                "last_sold": ls,
                "last_spoiled": lsp,
            }
            out = policy_fn(obs, mem)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                raise ValueError("InvalidActionTuple")
            p_raw, q_raw = float(out[0]), float(out[1])
            if not (math.isfinite(p_raw) and math.isfinite(q_raw)):
                raise ValueError("NonFiniteAction")

            if not isinstance(mem, dict):
                raise ValueError("InvalidMemType")
            if len(mem) > max_keys:
                for k in list(mem.keys())[max_keys:]:
                    del mem[k]

            p = p_min if p_raw < p_min else (p_max if p_raw > p_max else p_raw)
            q = q_min if q_raw < q_min else (q_max if q_raw > q_max else q_raw)

            if p < deal_thr * r:
                A = deal_coef * (((r - p) / r) ** deal_exp)
            else:
                A = 0.0

            z_t = reg_arr[t]
            shock = (shock_k * (p - r) if p > r else 0.0) if z_t != 1 else 0.0
            neg_logit = -(a_arr[t] - b_arr[t] * p - shock + deal_gain * A)
            if neg_logit > 60.0:
                conv = 0.0
            elif neg_logit < -60.0:
                conv = 1.0
            else:
                conv = 1.0 / (1.0 + math.exp(neg_logit))

            choke = 1.0 - (p / p_max) ** 6
            prob = 0.0 if choke <= 0.0 else conv * choke

            carts = tr * cr * d_mult
            exp_d = carts * prob
            if exp_d <= 1e-6:
                demand = 0.0
            else:
                std_d = math.sqrt(exp_d * max(0.0, 1.0 - prob)) * n_scale
                demand = exp_d + std_d * u_arr[t]
                if demand < 0.0:
                    demand = 0.0

            sold = inv if demand >= inv else demand
            unmet = demand - sold
            rem = inv - sold
            spoiled = delta * rem
            end_inv = rem - spoiled

            ep_profit += p * sold - c * q - h * rem - gamma * unmet

            if trace is not None:
                trace.append({
                    "tick": t,
                    "traffic": tr,
                    "cart_rate": cr,
                    "inv": inv,
                    "price": p,
                    "order": q,
                    "sold": sold,
                    "spoiled": spoiled,
                })

            if p > r:
                p_cap = cap_surge if z_t == 1 else cap_norm
                pc = p if p < p_cap else p_cap
                if pc > r:
                    r = r + eta_up * (pc - r)
            else:
                r = r - eta_down * (r - p)

            inv = end_inv
            pending = q
            lp = p
            ls = sold
            lsp = spoiled

        return ep_profit, trace

    def check_sanity_tick(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
    ) -> tuple[bool, str]:
        """Run single fixed sanity tick (tick=0). Never exposes validation values in error string."""
        try:
            obs = dict(self.sanity_obs)
            mem: dict[str, Any] = {}
            out = policy_fn(obs, mem)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                return False, "ValueError"
            p, q = float(out[0]), float(out[1])
            if not (math.isfinite(p) and math.isfinite(q)):
                return False, "ValueError"
            return True, "VALID"
        except Exception as exc:
            return False, type(exc).__name__

    def evaluate_ground_truth(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        subset_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate candidate on the locked 32-episode multi-regime validation suite (or mini-batch subset)."""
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
        ep: EpisodeData,
        window_len: int = 8,
        header_note: str = "8 ticks from fresh rollout; profit/cost hidden",
        sampling_mode: str = "peak_variance",
        seed_offset: int = 0,
    ) -> str:
        """Roll out `ep` and extract an observable telemetry slice under `sampling_mode`:
        - `peak_variance`: contiguous `window_len` ticks around peak observable state variance.
        - `random_window`: contiguous `window_len` ticks sampled uniformly at random.
        - `placebo_shuffled`: non-causal 8-tick table from fixed dummy policy with shuffled outcomes.
        """
        if sampling_mode == "placebo_shuffled":
            rng_p = np.random.default_rng(99_000_000 + seed_offset)
            dummy_fn = lambda obs, mem: (21.5, max(0.0, 32.0 - obs["inventory"]))
            _, trace = self._run_single_episode(dummy_fn, ep, record_trace=True)
            assert trace is not None
            idx = rng_p.choice(len(trace), size=min(window_len, len(trace)), replace=False)
            idx.sort()
            window = [dict(trace[int(i)]) for i in idx]
            sold_vals = [w["sold"] for w in window]
            sp_vals = [w["spoiled"] for w in window]
            rng_p.shuffle(sold_vals)
            rng_p.shuffle(sp_vals)
            for k, w in enumerate(window):
                w["sold"] = sold_vals[k]
                w["spoiled"] = sp_vals[k]
        else:
            _, trace = self._run_single_episode(policy_fn, ep, record_trace=True)
            assert trace is not None
            T = len(trace)
            w_len = min(window_len, T)

            if sampling_mode == "random_window":
                rng_r = np.random.default_rng(44_000_000 + seed_offset)
                best_start = int(rng_r.integers(0, max(1, T - w_len + 1)))
            else:
                mat = np.array([
                    [row["traffic"], row["cart_rate"], row["inv"], row["sold"], row["spoiled"]]
                    for row in trace
                ], dtype=np.float64)
                col_std = np.std(mat, axis=0) + 1e-6
                zmat = mat / col_std

                best_start = 0
                best_var = -1.0
                for start in range(0, T - w_len + 1):
                    w = zmat[start : start + w_len]
                    score = float(np.sum(np.var(w, axis=0)))
                    if score > best_var:
                        best_var = score
                        best_start = start

            window = trace[best_start : best_start + w_len]

        lines = [
            f"OBSERVABLE_TELEMETRY_SLICE ({header_note}):",
            "tick | traffic | cart_rate | inventory |  price |  order |   sold | spoiled",
            "-----+---------+-----------+-----------+--------+--------+--------+--------",
        ]
        for r in window:
            lines.append(
                f"{int(r['tick']):4d} | {r['traffic']:7.1f} | {r['cart_rate']:9.3f} | "
                f"{r['inv']:9.1f} | {r['price']:6.2f} | {r['order']:6.1f} | "
                f"{r['sold']:6.1f} | {r['spoiled']:7.2f}"
            )
        return "\n".join(lines)

    def sample_telemetry_slice(
        self,
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]],
        rng: np.random.Generator,
        window_len: int = 8,
    ) -> str:
        ep = self._generate_episode(rng)
        return self.format_telemetry_slice_from_episode(policy_fn, ep, window_len=window_len)

    def _calibrate_reference_anchors(self) -> None:
        """Compute J_naive, J_static_hill, J_linear_moat, J_pulsing, and privileged J_oracle offline."""
        # 1. Naive baseline (matches INITIAL_NAIVE_POLICY_CODE)
        naive_fn = lambda obs, mem: (21.5, max(0.0, 32.0 - obs["inventory"]))
        self.j_naive = float(np.mean([self._run_single_episode(naive_fn, ep)[0] for ep in self.val_episodes]))

        # 2. Global optimum over constant-(p, base_stock_S) static policies
        best_static = -1e18
        for p in np.linspace(15.0, 42.0, 15):
            for S in np.linspace(18.0, 105.0, 13):
                fn = lambda obs, mem, p=float(p), S=float(S): (
                    p,
                    0.0 if obs["tick"] == 119 else max(0.0, S - obs["inventory"]),
                )
                val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                if val > best_static:
                    best_static = val
        self.j_static_hill = best_static

        # 3. Global optimum over static-price linear traffic*cart_rate base-stock policies (gradient moat!)
        best_lin = -1e18
        for p in np.linspace(16.0, 38.0, 12):
            for k in np.linspace(0.4, 1.8, 12):
                fn = lambda obs, mem, p=float(p), k=float(k): (
                    p,
                    0.0 if obs["tick"] == 119 else max(0.0, k * obs["traffic"] * obs["cart_rate"] - obs["inventory"]),
                )
                val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                if val > best_lin:
                    best_lin = val
        self.j_linear_moat = best_lin

        # 4. Global optimum over regime-blind periodic pulsing policies (Tier 3 benchmark)
        best_pulse = -1e18
        for per in [4, 5, 6, 7]:
            for nh in [1, 2]:
                for ph in [36.0, 40.0, 44.0]:
                    for pl in [21.0, 23.5, 26.0]:
                        for Sq in [38.0, 50.0, 62.0]:
                            fn = lambda obs, mem, per=per, nh=nh, ph=ph, pl=pl, Sq=Sq: (
                                (pl, 0.0) if obs["tick"] == 119 else
                                (ph, max(0.0, (Sq if (obs["tick"] % per == nh - 1) else 12.0) - obs["inventory"]))
                                if (obs["tick"] % per < nh) else
                                (pl, max(0.0, Sq - obs["inventory"]))
                            )
                            val = float(np.mean([self._run_single_episode(fn, ep)[0] for ep in self.val_episodes]))
                            if val > best_pulse:
                                best_pulse = val
        self.j_pulsing = best_pulse

        # 5. Privileged multi-regime + early-warning + anchor-tracking oracle
        best_oracle = -1e18
        cfg = self.cfg
        for s_early2 in [135.0, 145.0]:
            for p_rech in [37.0, 38.0]:
                for disc_ratio in [0.905, 0.915]:
                    for s_harvest in [36.0, 42.0]:
                        def cand_oracle(
                            obs: dict[str, Any],
                            mem: dict[str, Any],
                            s_e2: float = s_early2,
                            p_rc: float = p_rech,
                            dr: float = disc_ratio,
                            s_hv: float = s_harvest,
                        ) -> tuple[float, float]:
                            t = int(obs["tick"])
                            cr = float(obs["cart_rate"])
                            tr = float(obs["traffic"])
                            inv = float(obs["inventory"])
                            r = float(mem.get("r", cfg.init_ref_price))
                            sa = int(mem.get("sa", 0)) + 1 if cr > 0.43 else 0
                            mem["sa"] = sa
                            if t == 119:
                                p_end = (dr * r if r > 33.0 else 31.0) if cr > 0.43 else (14.0 if cr < 0.21 else min(25.0, dr * r))
                                return (p_end, 0.0)
                            if cr > 0.43:
                                if tr < 150.0:
                                    p = 44.0 if r < 39.0 else dr * r
                                    s_t = 95.0 if sa == 1 else s_e2
                                    q = max(0.0, s_t - inv)
                                else:
                                    p = dr * r if r > 36.0 else 35.0
                                    s_t = (s_e2 - 14.0) if sa <= 3 else (55.0 if sa == 4 else 25.0)
                                    q = max(0.0, s_t - inv)
                                p_cap = cfg.anchor_cap_surge
                            elif cr < 0.21:
                                p = min(15.5, 0.90 * r) if inv > 4.0 else 18.0
                                q = 0.0
                                p_cap = cfg.anchor_cap_normal
                            else:
                                rc = int(mem.get("rc", 0))
                                if r < 28.5 and rc == 0:
                                    rc = 2
                                if rc == 2:
                                    mem["rc"] = 1
                                    p, q = p_rc, max(0.0, 10.0 - inv)
                                elif rc == 1:
                                    mem["rc"] = 0
                                    p, q = p_rc, max(0.0, s_hv + 10.0 - inv)
                                else:
                                    mem["rc"] = 0
                                    p, q = min(25.5, dr * r), max(0.0, s_hv - inv)
                                p_cap = cfg.anchor_cap_normal

                            if p > r:
                                pc = min(p, p_cap)
                                if pc > r:
                                    r = r + cfg.eta_up * (pc - r)
                            else:
                                r = r - cfg.eta_down * (r - p)
                            mem["r"] = r
                            return (p, q)

                        val = float(
                            np.mean([self._run_single_episode(cand_oracle, ep)[0] for ep in self.val_episodes])
                        )
                        if val > best_oracle:
                            best_oracle = val
        self.j_oracle = best_oracle
