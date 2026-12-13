# Comprehensive Empirical Findings: Exogenous World Entropy, Logit Temperature, and Incentive Ratchets Under Compacting Agent Memory

This document reports the complete methodology, calibrated domain physics, statistical tables, mechanistic ablations, and discovered Python control laws across **8,250 logged policy-optimization turns (~9,900 LLM generation and compaction calls)** spanning **13 experimental datasets**, **3 hidden-physics control domains**, **13 experimental arms**, and **4 LLM families** (`DeepSeek-V4.1-Flash`, `Gemini 4 Neon`, `Claude Opus 5.5`, and `GPT 6.3 Astra`).

Every number and policy snippet in this report can be deterministically verified offline from the raw JSONL logs in `runs/` with zero API keys by running:

```bash
bash scripts/verify_all.sh
```

---

## 1. Core Thesis & Six Headline Findings

Under a fixed, realistic **compacting agent memory budget** — every $K = 5$ turns summarized statelessly at $\tau = 0.0$ into $\le 250$ tokens followed by a hard context wipe, with active policy code stripped of comments/docstrings via `ast.unparse()` and capped at $\le 45$ lines and $\le 24$-character identifiers — iterative coding agents face a structural trap:

1. **Sensory-Deprivation Collapse ($E = 0, I = 0$):** Without exogenous world telemetry or an incentive signal, both low-temperature (`closed_det`, $\tau = 0.2$) and high-temperature (`closed_hightemp`, $\tau = 1.15$) agents systematically degrade **below** their Turn-0 naive starting policy across all three control domains (`-16.6%` / `-22.7%` in Market Pricing, `-35.4%` / `-29.8%` in Distributed Load-Shedding, and `-255.6%` / `-299.5%` in Cyber-Physical Battery Control). Deterministic compaction acts as a lossy low-pass filter that calcifies untested priors (lag-1 summary embedding cosine similarity $0.972\text{--}0.980$).
2. **Logit Temperature Is Not Exogenous Entropy (`hightemp_verifier` vs. `entropic_discovery`):** Raising sampling temperature to $\tau = 1.15$ alongside an exact scalar verifier ratchet (`Arm 4: hightemp_verifier`, $E = 0, I = 1$) **fails to match** low-temperature optimization fed raw 8-tick world anomaly traces (`Arm 6: entropic_discovery`, $\tau = 0.2, E = 1, I = 1$) in **all three domains** (`44.3% vs. 65.0%` in Market Pricing, `13.9% vs. 18.9%` in Distributed Load-Shedding, `58.1% vs. 67.6%` in Battery Control). Scalar reward without world telemetry locks onto a narrow parametric template (`7.6--17.4` unique AST skeletons), after which high logit temperature burns tokens jittering constants and breaking syntax rather than inventing new state estimators or regime branches (`20.6--31.8` unique AST skeletons under $E = 1, I = 1$).
3. **Exogenous Entropy Without an Incentive Signal Drifts (`chaos_drift`, $E = 1, I = 0$):** Live 8-tick shock traces prevent memory calcification and spark rich structural exploration (`20.4--29.4` unique AST skeletons), occasionally visiting high-performing controllers (`59.3%` visited peak in Market Pricing; `64.9%` visited peak in Battery Control), but without a payoff signal the agent continually overwrites its own breakthroughs, losing `23.1` to `36.7` percentage points of fitness by the end of the run (`36.2%` retained in Market Pricing, `-5.3%` in Queue Control, `28.2%` in Battery Control).
4. **Extrinsic Input Must Be Both Causal and Anomaly-Indexed (Mechanistic Entropy Ablations):** Holding the elitist scalar ratchet ($I = 1$) and $\tau = 0.2$ fixed on `PerishableRegimeEnv`, 0 ticks (`59.7%` retained, `7.6` ASTs) and 2 random causal ticks (`thin_2tick_entropy`: `58.8%` retained, `9.8` ASTs) freeze structurally; 8 non-causal shuffled placebo ticks (`placebo_entropy`: `60.5%` retained, `19.5` ASTs — zero improvement over 0 ticks despite $2.6\times$ more AST edits) and 8 uniform random causal ticks (`random_8tick_entropy`: `50.9%` retained, `20.8` ASTs) fail to expose rare regime transitions; **8-tick peak-variance anomaly telemetry** (`entropic_discovery`: `65.0%` retained, `26.4` ASTs; `entropic_anomaly_mem`: `66.4%` best, `31.8` ASTs, single-chain peak **93.5% / \$34,288**) unlocks genuine hidden-regime discovery.
5. **Incentive Magnitude and Valley-Crossing Flexibility Matter (Mechanistic Incentive Ablations):** Holding 8-tick peak-variance telemetry ($E = 1$) fixed, coarsening the verifier to a **1-bit ordinal signal** (`IMPROVED` vs. `WORSE`, hiding dollar magnitude: `binary_1bit_ratchet`) stalls at **47.8% retained fitness** because the agent cannot distinguish a `+\$5` constant tweak from a `+\$6,000` regime breakthrough. A **noisy 2-episode mini-batch ratchet** (`noisy_2ep_ratchet`) recovers **58.5% retained fitness**, demonstrating resilience to realistic A/B evaluation variance. Most revealingly, providing **exact scalar reward + historical champion delta WITHOUT forced code reversion** (`score_only_no_ratchet`) achieves **72.3% mean retained fitness** (peaking at **97.6% / \$35,511**): unlike `chaos_drift` (`36.2%`, no score), visibility of the quantitative score prevents drift while allowing 1–2 turn temporary fitness dips needed to complete multi-part structural refactors that a strict zero-tolerance ratchet rejects prematurely.
6. **Unanimous `3 Domains × 3 Frontier Models` Generalization (9 / 9 Cells):** Across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra** evaluated on all three hidden-physics domains ($S = 2$ paired Common Random Number seeds $\times$ $T = 20$ turns per arm), `entropic_discovery` ($E = 1, I = 1$) outperforms `greedy_verifier` ($E = 0, I = 1$) in **9 out of 9 `(Domain × Frontier Model)` cells** by margins ranging from **+30.5 to +56.1 percentage points**, frequently surpassing our pre-registered `100%` human-engineered multi-regime reference controllers.

---

## 2. Three Orthogonal Hidden-Physics Control Domains

To rule out domain-specific artifacts, every arm and frontier agent was tested across three pure-NumPy 120-tick control tasks (`32` locked multi-regime validation episodes per evaluation, `< 10 ms` per 32-episode rollout, zero LLM-as-judge). Each environment embeds a **smooth local hill**, a **non-linear gradient moat** that traps constant-tweaking, and **latent Markov regimes with observable early-warning divergences**:

| Domain | Environment Class | Agent Action Tuple `decide(obs, mem)` | Observable Keys (`obs`) | Hidden Gradient Moat & Latent Regime Physics | Calibrated Anchors ($0\%$ Naive $\to$ Moat $\to$ $100\%$ Multi-Regime Reference) |
|---|---|---|---|---|---|
| **1. Perishable Market Pricing & Inventory** | `PerishableRegimeEnv` (`entropic_exp/env.py`) | `(price, order_qty)` in `[5, 60] × [0, 150]` | `tick`, `inventory`, `traffic`, `cart_rate`, `last_price`, `last_sold`, `last_spoiled` | Asymmetric customer reference-price anchor $r_\tau$ (adapts fast upward $0.58$, slow downward $0.085$) with deal-surplus boost active only at $\ge 8\%$ discount ($p_\tau < 0.92 r_\tau$); 3 Markov regimes where `cart_rate` diverges before `traffic` (`0.58` Viral Surge vs. `0.14` Macro Crunch). | $J_{\text{naive}} = \$6,620$ ($0\%$) $\to$ Static-Price Moat $\$21,640$ ($50.8\%$) $\to$ Pulsing $\$24,153$ ($59.2\%$) $\to$ $J_{\text{oracle}} = \$36,211$ ($100\%$) |
| **2. Distributed Microservice Load-Shedding** | `QueueCircuitEnv` (`entropic_exp/envs/queue_env.py`) | `(admit_rate, timeout_ms)` in `[0.05, 1.0] × [50, 500]` | `tick`, `backlog`, `rps`, `retry_frac`, `cpu_temp`, `last_goodput`, `last_dropped` | USL concurrency thrashing cliff above optimal in-flight load + thermal GC compaction stop-the-world stalls above `cpu_temp > 82`; 3 workload regimes (**Normal**, **Retry-Storm Cascade** `retry_frac > 0.45` requiring aggressive fast-reject + tight timeouts, and **DB Lock Contention** `retry_frac < 0.08` requiring raised timeouts `>340 ms` to avoid aborting 90%-complete work). | $J_{\text{naive}} = 1,481$ ($0\%$) $\to$ Static Hill $2,590$ ($6.3\%$) $\to$ Linear Moat $6,768$ ($30.1\%$) $\to$ $J_{\text{oracle}} = 19,076$ ($100\%$) |
| **3. Cyber-Physical Grid Battery Storage** | `BatteryGridEnv` (`entropic_exp/envs/battery_env.py`) | `(power_kw, reserve_kw)` in `[-50, 50] × [0, 40]` | `tick`, `soc`, `price_mwh`, `freq_hz`, `cell_temp`, `renewable_idx`, `last_deg_cost` | Super-quadratic Arrhenius electro-thermal cell degradation ($C\text{-rate}^{2.25} \exp(0.088 \max(0, T - 32^\circ\text{C}))$) + continuous `2.8 kWh/tick` facility load (`$18/kWh` blackout penalty) + **1-tick-ahead committed reserve market** (`$0.95/kW` standby inverter loss, paying scarcity clearing prices only during grid contingency regimes preceded by `freq_hz < -0.08` and `renewable_idx < 0.30`). | $J_{\text{naive}} = -1,338$ ($0\%$) $\to$ Static/Linear Moat $+1,393$ ($68.1\%$) $\to$ $J_{\text{oracle}} = +2,671$ ($100\%$) |

Normalized fitness is defined identically across all three domains as:

$$\text{Fitness \%} = \frac{J(\pi_t) - J_{\text{naive}}}{J_{\text{oracle}} - J_{\text{naive}}} \times 100$$

where $J_{\text{oracle}}$ is a pre-registered, fixed multi-regime reference controller (so policies that discover sharper thresholds or horizon wind-downs than the reference benchmark can legitimately score $> 100\%$).

---

## 3. Multi-Domain 7-Arm Exact-Temperature Factorials (`6,300` LLM Calls)

Held strictly constant across all 7 arms (`deepseek-v4p1-flash`, `reasoning_effort="none"`): $S = 5$ paired CRN seeds per arm, exact server-side logit temperatures $\tau \in \{0.20, 1.15\}$ for policy generation (`max_tokens = 700`), deterministic stateless compactor fixed at $\tau = 0.0$ (`max_tokens = 250`) every $K = 5$ turns, hard message-buffer wipe at compaction boundaries, and AST hygiene enforcement.

![Figure 1 — Collapse & Discovery Trajectories in PerishableRegimeEnv](figures/fig1_collapse_discovery_trajectories.png)

![Figure 2 — White Noise vs. World Friction](figures/fig2_white_noise_vs_world_friction.png)

![Figure 3 — Inside the Sensory Deprivation Tank](figures/fig3_sensory_deprivation_compaction.png)

![Figure 5 — Multi-Domain 7-Arm Invariance](figures/fig5_multidomain_7arm_invariance.png)

### 3.1 Domain 1: `PerishableRegimeEnv` ($S = 5 \times T = 60$, `2,520` Calls — `runs/primary_7arm_deepseek.jsonl`)

| Arm | ID | Temp ($\tau$) | Entropy ($E$) | Ratchet ($I$) | Champion Best Fitness % (Mean ± SD) | Turn-60 Retained Active Fitness % | Mean Champion Score (\$) | Cumulative Unique ASTs | Syntax / Hygiene Breakage % | Mean Lag-1 `mem_cos_sim` |
|---:|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| **1** | `closed_det` | 0.20 | Off | Off | 11.1% ± 8.7% | **-16.6% ± 17.3%** | \$9,905 | 22.0 ± 6.3 | 30.7% | 0.9756 |
| **2** | `closed_hightemp` | 1.15 | Off | Off | 50.9% ± 25.3%\* | **-22.7% ± 20.5%** | \$21,678\* | 31.4 ± 2.2 | 26.3% | 0.9795 |
| **3** | `greedy_verifier` | 0.20 | Off | On | 59.7% ± 23.6% | **+59.4% ± 23.5%** | \$24,295 | **7.6 ± 4.0** | 9.0% | 0.9769 |
| **4** | `hightemp_verifier` | 1.15 | Off | On | **44.3% ± 25.4%** | **+42.6% ± 22.6%** | **\$19,723** | **10.0 ± 4.8** | 12.7% | 0.9668 |
| **5** | `chaos_drift` | 0.20 | On | Off | 59.3% ± 12.1%\* | **+36.2% ± 13.7%** | \$24,161\* | 29.4 ± 5.7 | 16.7% | 0.9634 |
| **6** | `entropic_discovery` | 0.20 | On | On | **65.0% ± 15.4%** | **+65.0% ± 15.4%** | **\$25,863** | **26.4 ± 9.4** | 19.0% | 0.9689 |
| **7\*** | `entropic_anomaly_mem` | 0.20 | On | On (+Anom) | **66.4% ± 19.0%** | **+61.7% ± 22.0%** | **\$26,280** (peak **\$34,288 / 93.5%**) | **31.8 ± 4.3** | 13.0% | 0.9658 |

### 3.2 Domain 2: `QueueCircuitEnv` ($S = 5 \times T = 45$, `1,890` Calls — `runs/extended/queue_7arm_deepseek.jsonl`)

| Arm | ID | Temp ($\tau$) | Entropy ($E$) | Ratchet ($I$) | Champion Best Fitness % (Mean ± SD) | Turn-45 Retained Active Fitness % | Mean Champion SLA Score | Cumulative Unique ASTs | Syntax / Hygiene Breakage % | Mean Lag-1 `mem_cos_sim` |
|---:|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| **1** | `closed_det` | 0.20 | Off | Off | 0.0% ± 0.0% | **-35.4% ± 27.4%** | 1,481.1 | 12.8 ± 4.0 | 31.1% | 0.9800 |
| **2** | `closed_hightemp` | 1.15 | Off | Off | 3.2% ± 4.9%\* | **-29.8% ± 14.7%** | 2,045.6\* | 14.0 ± 3.4 | 34.7% | 0.9793 |
| **3** | `greedy_verifier` | 0.20 | Off | On | 12.8% ± 6.5% | **+11.4% ± 7.9%** | 3,727.3 | **14.2 ± 4.0** | 12.0% | 0.9430 |
| **4** | `hightemp_verifier` | 1.15 | Off | On | **13.9% ± 12.7%** | **+13.9% ± 12.7%** | **3,932.3** | **15.0 ± 6.4** | 10.7% | 0.9437 |
| **5** | `chaos_drift` | 0.20 | On | Off | 7.0% ± 9.8%\* | **-5.3% ± 14.6%** | 2,706.6\* | 20.4 ± 5.2 | 19.1% | 0.9474 |
| **6** | `entropic_discovery` | 0.20 | On | On | **18.9% ± 12.1%** | **+18.9% ± 12.1%** | **4,802.1** | **20.6 ± 8.4** | 18.2% | 0.9600 |
| **7\*** | `entropic_anomaly_mem` | 0.20 | On | On (+Anom) | **18.0% ± 2.0%** | **+17.8% ± 2.2%** | **4,644.1** | **21.8 ± 5.6** | 19.1% | 0.9502 |

### 3.3 Domain 3: `BatteryGridEnv` ($S = 5 \times T = 45$, `1,890` Calls — `runs/extended/battery_7arm_deepseek.jsonl`)

| Arm | ID | Temp ($\tau$) | Entropy ($E$) | Ratchet ($I$) | Champion Best Fitness % (Mean ± SD) | Turn-45 Retained Active Fitness % | Mean Champion Net Profit (\$) | Cumulative Unique ASTs | Syntax / Hygiene Breakage % | Mean Lag-1 `mem_cos_sim` |
|---:|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| **1** | `closed_det` | 0.20 | Off | Off | 0.0% ± 0.0% | **-255.6% ± 113.5%** | -\$1,337.9 | 14.0 ± 3.4 | 26.7% | 0.9783 |
| **2** | `closed_hightemp` | 1.15 | Off | Off | 8.4% ± 16.8%\* | **-299.5% ± 193.8%** | -\$1,000.9\* | 19.0 ± 3.6 | 29.8% | 0.9715 |
| **3** | `greedy_verifier` | 0.20 | Off | On | 41.6% ± 11.3% | **+31.7% ± 10.5%** | +\$329.2 | **14.4 ± 8.1** | 9.8% | 0.9496 |
| **4** | `hightemp_verifier` | 1.15 | Off | On | **58.1% ± 15.9%** | **+58.1% ± 15.9%** | **+\$992.1** | **17.4 ± 7.0** | 10.7% | 0.9424 |
| **5** | `chaos_drift` | 0.20 | On | Off | 64.9% ± 13.2%\* | **+28.2% ± 35.4%** | +\$1,265.3\* | 21.2 ± 1.0 | 20.0% | 0.9667 |
| **6** | `entropic_discovery` | 0.20 | On | On | **67.6% ± 19.3%** | **+66.5% ± 19.3%** | **+\$1,370.9** | **23.4 ± 5.2** | 14.7% | 0.9573 |
| **7\*** | `entropic_anomaly_mem` | 0.20 | On | On (+Anom) | **56.4% ± 16.7%** | **+47.7% ± 28.3%** | +\$923.0 | **23.4 ± 5.1** | 10.7% | 0.9530 |

*\*In unratcheted ($I = 0$) Arms 1, 2, and 5, "Champion Best" records transient policies visited and subsequently overwritten; "Retained Active Fitness %" measures the actual controller retained by the agent at the end of the trajectory. On `BatteryGridEnv`, `entropic_discovery` significantly beats `greedy_verifier` ($+26.0$ pts best / $+34.8$ pts retained, one-sided Mann-Whitney $U = 22.0, p = 0.0278$), while `chaos_drift` visits $64.9\%$ but loses $36.7$ pts by Turn 45 without a ratchet.*

---

## 4. Mechanistic Dissection: Extrinsic Input Quality & Incentive Design (`PerishableRegimeEnv`, $T = 60$)

Why does `entropic_discovery` work? Is any table of numbers in the prompt enough ("prompt-length placebo"), or must the telemetry reflect **causal, high-variance regime transitions** of the candidate policy? And on the incentive side, do we need the **external code-reversion ratchet**, or is **visibility of the quantitative score** doing the heavy lifting?

We ran **6 dedicated 60-turn mechanistic ablation arms** (`runs/extended/perishable_ablations_deepseek.jsonl`, $n = 4\text{--}5$ complete 60-turn chains per arm, `1,560` turns / `1,872` LLM calls) alongside the 7 core arms on `PerishableRegimeEnv`:

![Figure 6 — Mechanistic Ablations & 3x3 Cross-Frontier Matrix](figures/fig6_mechanistic_ablations_and_3x3_frontier.png)

### 4.1 Extrinsic Input Causality & Dose-Response (All Fixed at $\tau = 0.2$, Elitist Scalar Ratchet $I = 1$)

| Telemetry Condition | Arm ID | Seeds ($T=60$) | Telemetry Window & Sampling Mechanism | Turn-60 Retained Active Fitness % | Champion Best Fitness % | Cumulative Unique ASTs | Mechanistic Interpretation |
|---|---|---:|---|---:|---:|---:|---|
| **0 Ticks** | `greedy_verifier` | 5 | None (scalar score + ratchet only) | **59.7% ± 23.6%** | 59.7% ± 23.6% | **7.6 ± 4.0** | Locks early onto a single parametric formula; zero structural exploration after Turn 15. |
| **8 Shuffled Placebo Ticks** | `placebo_entropy` | 4 | 8 ticks from a fixed dummy policy with independently row-shuffled outcomes | **60.5% ± 30.3%** | 60.5% ± 30.3% | **19.5 ± 9.4** | Visually identical telemetry table prompts AST edits (`19.5` ASTs), but acausal rows yield zero meaningful fitness gain over `0` ticks (`+0.8` pts). |
| **2 Causal Random Ticks** | `thin_2tick_entropy` | 5 | 2 contiguous ticks sampled uniformly at random from candidate rollout | **58.8% ± 38.4%** | 58.8% ± 38.4% | **9.8 ± 4.8** | Clean window-length dose control for `random_8tick_entropy`: 2 ticks cannot reveal multi-tick temporal divergence (`cart_rate` leading `traffic`). |
| **8 Causal Random Ticks** | `random_8tick_entropy` | 5 | 8 contiguous ticks sampled uniformly at random from candidate rollout | **50.9% ± 19.4%** | 50.9% ± 19.4% | **20.8 ± 7.6** | Clean sampling-rule control for `entropic_discovery`: uniform windows mostly land inside calm baseline ticks ($z = 0$), stalling right at the 50.8% gradient moat. |
| **8 Peak-Variance Ticks** | `entropic_discovery` | 5 | 8 contiguous ticks centered on peak observable state-variance window | **65.0% ± 15.4%** | **65.0% ± 15.4%** | **26.4 ± 9.4** | **+14.2 pts** over uniform 8-tick sampling: anomaly-indexed windows consistently surface Viral Surge / Macro Crunch transitions. |
| **8 Peak-Var + Anomaly Memory** | `entropic_anomaly_mem` | 5 | Peak-variance 8-tick window + 60/250 compactor tokens reserved for anomalies | **61.7% ± 22.0%** | **66.4% ± 19.0%** (peak **93.5%**) | **31.8 ± 4.3** | Highest structural invention (`31.8` ASTs, $p = 0.00014$ vs. `hightemp_verifier`) and single-chain breakthrough (**\$34,288**). |

### 4.2 Incentive & Ratchet Design Spectrum (All Fixed at $\tau = 0.2$, 8-Tick Peak-Variance Telemetry $E = 1$)

| Incentive Condition | Arm ID | Seeds ($T=60$) | Feedback & Ratchet Rule | Visited Peak Fitness % | Turn-60 Retained Active Fitness % | Retention Loss (Peak $-$ Retained) | Cumulative Unique ASTs |
|---|---|---:|---|---:|---:|---:|---:|
| **No Score, No Ratchet** | `chaos_drift` | 5 | Zero payoff info; `ACTIVE_POLICY` always overwritten | 59.3% ± 12.1% | **36.2% ± 13.7%** | **-23.1 pts** | 29.4 ± 5.7 |
| **1-Bit Ordinal + Strict Ratchet** | `binary_1bit_ratchet` | 4 | `IMPROVED_OR_TIED` vs. `WORSE` only (dollar magnitude hidden); strict ratchet | 47.8% ± 25.9% | **47.8% ± 25.9%** | 0.0 pts | 23.3 ± 5.5 |
| **Noisy 2-Ep Mini-Batch + Ratchet** | `noisy_2ep_ratchet` | 4 | Candidate & incumbent compared on paired random 2-episode mini-batch (`32`-ep hidden) | 59.7% ± 16.5% | **58.5% ± 16.6%** | -1.2 pts | 23.3 ± 1.1 |
| **Exact Scalar + Strict 0-Tol Ratchet** | `entropic_discovery` | 5 | Exact 32-ep mean score + strict zero-tolerance code reversion on any regression | 65.0% ± 15.4% | **65.0% ± 15.4%** | **0.0 pts** | 26.4 ± 9.4 |
| **Exact Scalar + Historical Best (NO Forced Reversion)** | `score_only_no_ratchet` | 4 | Exact 32-ep score + previous score + historical best shown; `ACTIVE_POLICY` **not** auto-reverted | **72.5% ± 22.0%** | **72.3% ± 22.1%** (peak **97.6%**) | **-0.2 pts** | 21.0 ± 3.2 |

**Key Mechanistic Insight (Strict Zero-Tolerance Ratchet vs. Valley-Crossing Score Visibility):**
Comparing `chaos_drift` (`36.2%` retained), `binary_1bit_ratchet` (`47.8%`), `entropic_discovery` (`65.0%`), and `score_only_no_ratchet` (`72.3%`) separates two distinct roles of incentives:
1. **Quantitative Cardinal Magnitude Matters (`+17.2` to `+24.5` pts over 1-bit ordinal feedback):** A 1-bit pass/fail ratchet locks in the first tiny constant tweak and rejects bold structural rewrites without telling the agent whether a rejected refactor missed by `\$12` or `\$15,000`.
2. **Soft / Valley-Crossing Ratchets Beat Zero-Tolerance Greedy Reversion (`72.3%` vs. `65.0%`):** When an agent introduces a new state estimator in `mem` (e.g., dual-timescale exponential moving averages on `cart_rate` and `traffic`) before tuning its downstream thresholds, Turn $t$ often dips slightly before Turn $t+1$ leaps upward. A strict zero-tolerance code ratchet (`tolerance = 0.0`) reverts Turn $t$'s scaffolding immediately, whereas showing the exact scalar score + historical best (`score_only_no_ratchet`) lets the agent **cross 1-turn structural valleys** and voluntarily self-revert if a branch truly fails (`0.2` pts retention loss vs. `23.1` pts in `chaos_drift`).

---

## 5. `3 Domains × 3 Frontier Models` Cross-Platform Generalization (`1,728` Frontier Agent Calls)

To verify that these dynamics hold at the frontier of reasoning-capable coding models — not just fast flash models — we ran the exact same AST-sanitized, $K = 5$ compacting-memory harness across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra** on the $2 \times 2$ $(E \times I)$ factorial ($S = 2$ paired CRN seeds $\times$ $T = 20$ turns = `160` turns / `192` calls per cell, `9` cells = `1,440` turns / `1,728` calls total):

![Figure 4 — Cross-Frontier Agent Replication on PerishableRegimeEnv](figures/fig4_frontier_3model_generalization.png)

| Control Domain | Frontier Agent Platform | `closed_det` ($E=0, I=0$) Retained % | `greedy_verifier` ($E=0, I=1$) Retained % (ASTs) | `chaos_drift` ($E=1, I=0$) Visited Peak $\to$ Retained % | `entropic_discovery` ($E=1, I=1$) Retained % (ASTs) | Gain of $E=1, I=1$ over Verifier-Only ($E=0, I=1$) |
|---|---|---:|---:|---:|---:|---:|
| **1. Market Pricing** (`PerishableRegimeEnv`) | **Gemini 4 Neon** | +10.0% | +73.8% (6.0 ASTs) | 107.4% $\to$ +106.2% | **+119.8%** (\$42,059; 9.5 ASTs) | **+46.0 pts** |
| **1. Market Pricing** (`PerishableRegimeEnv`) | **Claude Opus 5.5** | -11.1% | +28.8% (3.5 ASTs) | 77.5% $\to$ +62.1% | **+81.2%** (\$30,652; 6.5 ASTs) | **+52.4 pts** |
| **1. Market Pricing** (`PerishableRegimeEnv`) | **GPT 6.3 Astra** | +24.0% | +50.5% (2.5 ASTs) | 101.0% $\to$ +93.1% | **+101.0%** (\$36,493; 9.0 ASTs) | **+50.5 pts** |
| **2. Distributed Systems** (`QueueCircuitEnv`) | **Gemini 4 Neon** | -36.9% | +19.9% (8.5 ASTs) | 0.0% $\to$ -1.9% | **+52.5%** (10,711 SLA; 9.5 ASTs) | **+32.6 pts** |
| **2. Distributed Systems** (`QueueCircuitEnv`) | **Claude Opus 5.5** | -36.7% | +12.2% (8.5 ASTs) | 13.2% $\to$ -2.7% | **+58.2%** (11,718 SLA; 16.0 ASTs) | **+46.0 pts** |
| **2. Distributed Systems** (`QueueCircuitEnv`) | **GPT 6.3 Astra** | -32.6% | +13.3% (6.0 ASTs) | 97.2% $\to$ +94.7% | **+60.4%** (12,107 SLA; 7.5 ASTs) | **+47.1 pts** |
| **3. Grid Battery Control** (`BatteryGridEnv`) | **Gemini 4 Neon** | +17.5% | +65.9% (10.0 ASTs) | 79.0% $\to$ +70.1% | **+122.0%** (+\$3,552; 14.5 ASTs) | **+56.1 pts** |
| **3. Grid Battery Control** (`BatteryGridEnv`) | **Claude Opus 5.5** | +23.2% | +39.3% (5.5 ASTs) | 66.0% $\to$ +51.8% | **+73.4%** (+\$1,606; 10.0 ASTs) | **+34.1 pts** |
| **3. Grid Battery Control** (`BatteryGridEnv`) | **GPT 6.3 Astra** | +23.8% | +84.8% (4.0 ASTs) | 116.9% $\to$ +116.5% | **+115.3%** (+\$3,285; 9.5 ASTs) | **+30.5 pts** |

**9 / 9 Unanimous Sign Test ($p = 2^{-9} = 0.00195$):** In every single `(Domain × Frontier Model)` pair, adding 8-tick exogenous anomaly telemetry on top of the verifier ratchet produces a massive jump in retained controller performance (+30.5 to +56.1 percentage points) while multiplying structural AST exploration over verifier-only optimization.

---

## 6. Anatomy of Structural Breakthroughs Discovered Under $E = 1, I = 1$

Inspecting the AST-normalized policies logged in `runs/` shows concretely *what* exogenous shock telemetry teaches agents that scalar rewards hide:

### 6.1 Market Control (`PerishableRegimeEnv`) — Discovering Asymmetric Anchor Pulsing + 3-Regime Early-Warning `cart_rate` Classification

- **Verifier-Only Trap (`GPT 6.3 Astra`, `greedy_verifier`, Seed 2 — stalled at 50.5% / \$21,551 across 20 turns with only 2.5 unique ASTs):** Locked immediately onto the exact static-price gradient moat (`price = 19.0`, `order = max(0.0, 2.04 * traffic * cart_rate - inv)`), unable to cross the unobserved $p_\tau < 0.92 r_\tau$ reference-price moat because $\pm 0.5$ price nudges yielded zero deal-surplus boost.
- **Entropic Discovery (`DeepSeek-V4.1-Flash`, `entropic_anomaly_mem`, Seed 2, Turn 57 — 93.5% / \$34,288; and `Gemini 4 Neon`, `entropic_discovery`, Seed 1, Turn 20 — 120.6% / \$42,300):** From 8-tick shock slices showing `cart_rate` jumping to `0.58` before `traffic` surged (and dropping to `0.14` while `traffic` stayed near `95`), the agents explicitly inferred all three hidden regimes AND combined regime classification with 6-tick periodic anchor-recharging pulses:

```python
# Logged in runs/frontier_neon.jsonl (arm="entropic_discovery", seed=1, turn=20)
# Mean 32-Episode Profit: $42,299.64 (120.6% Normalized Fitness)
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    tick = obs['tick']
    inv = obs['inventory']
    cr = obs['cart_rate']
    tr = obs['traffic']
    last_tr = mem.get('ltr', tr)
    mem['ltr'] = tr
    if tick >= 119:
        order_qty = 0.0
    elif cr > 0.42:
        order_qty = 150.0
    elif cr < 0.21:
        target = tr * cr * 1.15
        order_qty = max(0.0, target - inv * 0.92)
    else:
        tr_est = max(tr, min(220.0, tr + 0.5 * (tr - last_tr)))
        mult = 2.65 if tick < 114 else 1.45
        if tick % 6 == 4:
            mult *= 0.65
        target = tr_est * cr * mult
        order_qty = max(0.0, min(150.0, target - inv * 0.92))
    if cr > 0.42:
        price = 46.0 if inv < 95.0 else 36.5
    elif cr < 0.21:
        if inv < 8.0 or tick % 7 == 0:
            price = 28.5
        else:
            price = 15.8
    elif inv < 14.0 or tick % 6 == 5:
        price = 43.0
    else:
        price = 20.5 if inv < 55.0 else 18.8
    return (price, order_qty)
```

### 6.2 Distributed Microservice Control (`QueueCircuitEnv`) — Discovering Stop-the-World GC Stalls & Low-Retry DB Lock Contention

- **Verifier-Only Trap (`Claude Opus 5.5`, `greedy_verifier`, Seed 2 — stalled at 16.0% / 4,296 SLA):** Adjusted `admit_rate` linearly around `0.40` with a fixed `timeout_ms = 170.0`, completely blind to *why* requests were timing out.
- **Entropic Discovery (`Claude Opus 5.5`, `entropic_discovery`, Seed 2, Turn 20 — 71.0% / 13,966 SLA):** From 8-tick peak-variance telemetry rows showing `last_goodput` suddenly collapsing below `15%` of admitted traffic during thermal spikes and `last_dropped` surging when `retry_frac < 0.08` at `timeout = 170`, Opus invented a stateful 3-tick GC-stall latch (`mem['stall']`) and bifurcated timeout control (`380.0 ms` during low-retry DB lock contention vs. `165.0 ms` fast-abort during retry storms):

```python
# Logged in runs/extended/frontier_opus_queue.jsonl (arm="entropic_discovery", seed=2, turn=20)
# Mean 32-Episode SLA Score: 13,966.19 (71.0% Normalized Fitness vs. 16.0% Verifier-Only)
def decide(obs, mem):
    rps = obs['rps']
    prev = mem.get('adm', 0.0)
    gp = obs['last_goodput']
    stall = mem.get('stall', 0)
    if obs['tick'] > 0 and prev > 5.0:
        if gp < 0.15 * prev:
            stall = 3
        else:
            stall = max(0, stall - 1)
    mem['stall'] = stall
    admit = 0.4
    slow = obs['retry_frac'] < 0.08
    hot = obs['cpu_temp'] > 85.0
    if rps > 180.0:
        cap = 76.0 - 0.3 * obs['backlog'] - max(0.0, obs['cpu_temp'] - 80.0) * 0.5
        admit = max(0.2, min(0.4, cap / max(rps, 1.0)))
    elif slow:
        if stall == 0 and (not hot) and (obs['backlog'] < 10.0):
            admit = max(0.4, min(0.5, 42.0 / max(rps, 1.0)))
    elif stall == 0 and (not hot) and (obs['backlog'] < 20.0):
        top = 0.88
        if obs['retry_frac'] > 0.4:
            top = 0.45
        admit = max(0.4, min(top, 100.0 / max(rps, 1.0)))
    timeout = 165.0
    if slow:
        timeout = 380.0
    elif stall > 0:
        timeout = 360.0
    mem['adm'] = rps * admit
    return (admit, timeout)
```

### 6.3 Cyber-Physical Energy Control (`BatteryGridEnv`) — Discovering Dual Early-Warning Grid Contingency Pre-Positioning & Arrhenius Thermal Knees

- **Entropic Discovery (`GPT 6.3 Astra`, `entropic_discovery`, Seed 1, Turn 15 — 137.8% / +\$4,185.94):** From 8-tick shock slices, Astra reverse-engineered both the exact Arrhenius thermal degradation knee (`temp > 34.0` halting non-essential charging) and the 2-tick joint precursor of grid reserve contingencies (`warn = f < -0.08 and r < 0.3`, tracked via `mem['streak'] >= 2`), committing 1-tick-ahead `reserve_kw` exclusively before high-payout contingency ticks while avoiding the `$0.95/kW` standby inverter drain on calm ticks:

```python
# Logged in runs/extended/frontier_astra_battery.jsonl (arm="entropic_discovery", seed=1, turn=15)
# Mean 32-Episode Net Profit: +$4,185.94 (137.8% Normalized Fitness)
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    t = obs['tick']
    s = obs['soc']
    p = obs['price_mwh']
    f = obs['freq_hz']
    r = obs['renewable_idx']
    temp = obs['cell_temp']
    warn = f < -0.08 and r < 0.3
    streak = mem.get('streak', 0) + 1 if warn else 0
    mem['streak'] = streak
    target = min(98.0, 2.8 * (120 - t) + 44.0)
    power = 0.0
    if s < target:
        limit = 30.0 if p < 30.0 and temp < 31.0 else 19.0
        power = min(limit, (target - s + 2.8) / 0.92)
    if p > 150.0:
        power = 0.0
        if s > 53.0:
            power = -min(32.0, s - 53.0)
        if s < 50.0:
            power = 4.5
    if temp > 34.0 and s > 16.0:
        power = 0.0
    if s < 12.0:
        power = max(power, 5.0)
    reserve = 0.0
    if t < 119 and (p > 150.0 or streak >= 2):
        reserve = min(40.0, max(0.0, s + min(0.0, power) - 7.0))
    return (power, reserve)
```

---

## 7. Cross-Family Pre-Flight Adversarial Red-Team Audits

Before executing both Phase 1 (primary `PerishableRegimeEnv` + 3-model frontier benchmark) and Phase 2 (multi-domain `QueueCircuitEnv` & `BatteryGridEnv` + 6 mechanistic ablations), **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra** performed independent adversarial code and mathematical physics audits (`runs/audits/*.md`). Every exploit or confound discovered was fixed and locked down with unit tests in `tests/test_suite.py` prior to data collection:

1. **Closing Regime-Blind Physics Exploits (`astra_audit.md`, `astra_ext_audit.md`):**
   - In Phase 1 `PerishableRegimeEnv`, GPT 6.3 Astra constructed a regime-blind policy charging `price = 60` every 6th tick and `37` otherwise that exploited uncapped reference-price growth during Macro Crunch. Fixed by enforcing regime elasticity inside conversion and credible regime reference-price caps (exploit dropped to `-\$5,047 / -38.6%`).
   - In Phase 2 `BatteryGridEnv`, GPT 6.3 Astra constructed an always-bid-40 reserve policy (`return ..., 40`) that harvested contingency payouts without predicting contingencies. Fixed by enforcing realistic 1-tick-ahead reserve commitment settlement and `$0.95/kW` standby inverter losses (naive always-bid-40 dropped below static arbitrage).
   - Fixed telemetry alignment in `QueueCircuitEnv` and `BatteryGridEnv` so `last_goodput`, `last_dropped`, and `last_deg_cost` in telemetry tables align identically with previous-tick `obs` semantics.
2. **Closing Sandbox, State-Smuggling, and Feedback-Leakage Loopholes (`opus_audit.md`, `opus_ext_audit.md`):**
   - Blocked cross-episode state smuggling via `math` module attribute mutation (`_ImmutableModuleProxy`), helper function default arguments, leading-underscore `_lg` tripwire tampering, and unbounded C-level `range()` / exponentiation bombs.
   - Stripped runtime error strings in `TURN_PACKET` to exception class names only so `raise ValueError(obs[...])` cannot exfiltrate locked validation data into $I = 0$ arms.
   - Fixed lag-1 `mem_cos_sim_prev` (`sim(S_k, S_{k-1})`), operator-preserving `compute_ast_skeleton_hash`, and gave `noisy_2ep_ratchet` a dedicated invalid-turn feedback packet so invalid proposals never reveal the hidden 32-episode champion scalar.
3. **Prompt Symmetry & Public Repository Hygiene (`neon_audit.md`, `neon_ext_audit.md`):**
   - Equalized domain-neutral compactor prompt structure across Arms 1–6 and Arm 7 (`entropic_anomaly_mem`).
   - Removed machine-specific quota baseline defaults (`QuotaTracker` auto-initializes from live first reading) and gated optional local CLI credential helpers behind standard `OPENAI_API_KEY` / `OPENAI_BASE_URL` environment variables.
