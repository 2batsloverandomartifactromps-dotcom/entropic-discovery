# Comprehensive Empirical Findings: Exogenous World Entropy, Logit Temperature, Incentive Ratchets, and Open-Ended Autonomous Research Harnesses

This document reports the complete methodology, calibrated domain physics, statistical tables, mechanistic ablations, research-harness experiments, and discovered Python laws across **10,554 logged policy-optimization turns (~13,044 LLM generation, compaction, and adversarial falsification calls)** spanning **25 experimental datasets**, **6 hidden-physics & computer-science discovery domains**, **29 experimental & research-harness arms**, and **4 LLM families** (`DeepSeek-V4.1-Flash`, `Gemini 4 Neon`, `Claude Opus 5.5`, and `GPT 6.3 Astra`).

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

---

# Part II: Engineering an Open-Ended Frontier Research Harness (Phase 3 — Experiments A–D, `2,304` Frontier Turns / `3,144` Frontier Calls)

Phases 1 and 2 established the first-order law of compacting agents when an oracle supplies peak-variance world telemetry and a clean ground-truth verifier exists. In **true open-ended scientific and computer-science research**, however, four harder barriers arise:
1. **No Anomaly Oracle (`Experiment A`):** The agent must design its own experiments under a fixed lab budget without falling into confirmation-bias probing.
2. **Deep Multi-Turn Structural Valleys (`Experiment B`):** Breakthroughs require 3+ coupled components across memory-compaction wipes where partial implementations temporarily degrade fitness.
3. **Long-Horizon Memory Compaction (`Experiment C`):** Frequent context wipes (`8` full wipes across 32 turns) risk smoothing out dead-end warnings or losing architectural diversity.
4. **Proxy-Benchmark Goodharting (`Experiment D`):** Real researchers only see a small development benchmark ($J_{\text{dev}}$) during iteration and must generalize to unseen Out-Of-Distribution regimes ($J_{\text{test}}$) rather than overfitting visible test cases.

We evaluated **16 research-harness architectures across 4 controlled experiments (`runs/phase3/*.jsonl`)**, running every arm across **all three frontier reasoning platforms (`Gemini 4 Neon`, `Claude Opus 5.5`, and `GPT 6.3 Astra`; $S = 2$ paired seeds/platform = $N = 6$ frontier trajectories/arm, `96` trajectories = `2,304` turns / `3,144` frontier calls)**.

---

## 8. Experiment A — Manufacturing Exogenous Entropy Without an Oracle (`SymbolicLawDiscoveryEnv`)

**Setup (`entropic_exp/envs/discovery_env.py`):** Each turn ($T = 20, K = 5$ compactions), the agent outputs a 7-variable predictive scientific law `decide(obs, mem) -> (y_pred, sigma_est)` for an unknown catalytic reactor and runs **$M = 6$ new noisy lab experiments** (`SD = 0.55`). **No arm ever sees the locked 256-state stratified OOD ground-truth test suite (`val_episodes`)**; candidates are ratcheted strictly on empirical measurements collected in the agent's own lab notebook ($N_0 = 16$ routine runs + $6$/turn). Under routine lab conditions, the system obeys a textbook Arrhenius + Michaelis-Menten rate law (`54.4%` OOD moat), hiding three nonlinear regimes (high-temp catalyst dimerization poisoning, supercritical `temp * pressure` mixing resonance, and acid-aging hydrolysis quench).

![Figure 7 — Experiment A: Active Surprise Probing & Cross-Family Falsification](figures/fig7_active_falsification_science.png)

| Arm | Experiment Design Mechanism ($M = 6$ Runs / Turn) | Empirical Ratchet Objective | Pooled OOD Scientific Fitness % ($N=6$, Mean ± SEM) | Hidden-Regime Probe Hit Rate % | Peak Falsification Surprise | Neon / Opus 5.5 / Astra OOD % | Statistical Contrast vs. `A1` |
|---|---|---|---:|---:|---:|---:|---|
| **`A1_passive_iid`** | Routine passive lab stream (92% normal regime) | Cumulative notebook score | **54.45% ± 2.78%** | 4.59% | 39.63 | 53.8% / 58.6% / 50.9% | Baseline (trapped at **54.4% textbook moat**) |
| **`A2_self_probing`** | Agent designs 6 `<EXPERIMENTS>` freely | Cumulative notebook score | **67.37% ± 3.45%** | 59.44% | 55.11 | 64.6% / 59.9% / 77.6% | **+12.92 pts** (Welch $p = 0.0247$, paired $p = 0.0421$, `5/6` wins) |
| **`A3_surprise_probing`** | Agent targets prediction surprise `|y_meas - y_pred|` | 50% notebook + **50% Top-12 Pinned Counterexamples** | **74.51% ± 2.18%** | **70.00%** | **70.31** | **72.4% / 71.6% / 79.6%** | **+20.07 pts** (Welch $t = 5.18, p = 0.00049$, paired $p = 0.0098$) |
| **`A4_cross_family_adversary`** | Rival model family picks 6 max-error `<EXPERIMENTS>` | 50% notebook + 50% Top-12 Pinned Counterexamples | **61.84% ± 2.96%** | **92.35%** | **87.18** | 60.6% / 66.9% / 58.0% | +7.39 pts (Mann-Whitney $p = 0.0660$; `44` calls vs. `24`) |

**Key Discovery — The Falsification vs. Causal-Identifiability Trade-Off:**
- Passive routine data (`A1`) traps every frontier model right on the `54.4%` textbook Arrhenius moat (`54.45% ± 2.78%`), even though models achieve tiny RMSE on their own 136-point routine notebooks.
- **Surprise-driven active probing + Top-12 Counterexample Pinning (`A3`) dominates both per-turn and per-LLM-call (`74.51% ± 2.18%`, $p = 0.00049$, Figure 7A–B)**, enabling `GPT 6.3 Astra` (`82.2%` on Seed 1) to explicitly uncover catalyst poisoning (`exp(-0.16 * (c - 3.4)**2)`), pressure-stirring coupling (`min(p, s)`), and negative-pH aging (`-ph_delta * batch_age`) without ever seeing a held-out test point.
- **Why `A3` (`74.5%`) beat unconstrained adversarial corner-maximization `A4` (`61.8%`) despite `A4` achieving higher surprise (`87.2` vs. `70.3`) and `92.4%` non-routine probes (Figure 7C):** The pure max-error adversary slammed all 7 variables to simultaneous extreme corners (`temp=10, catalyst=8, pressure=10, ph_delta=-3, batch_age=10`), triggering all three hidden nonlinear regimes *simultaneously* and confounding variable attribution! By contrast, scientist-directed surprise probing (`A3`, `70%` non-routine + `30%` controlled interior contrasts) balanced falsifying shocks with clean single-variable causal identification.

---

## 9. Experiment B — Crossing Deep Multi-Turn Valleys Across Compaction Wipes (`CoupledRelayEnv`)

**Setup (`entropic_exp/envs/relay_env.py`):** A 120-tick two-hop packet relay with a 2-tick uplink propagation pipe, a 1-tick storm precursor impulse `3` ticks ahead of wireless erasure storms, AGC-equalized SNR, and stochastic channel slot jitter (`56.7%` stateless reactive moat). Crossing to `100%` requires 3 coupled mechanisms (`mem` delay-countdown latch + `fec_ratio >= 0.38` parity + synchronized `send_rate <= 20.5` SRAM wire-slot pacing); adding FEC + timer *without* rate-pacing plunges fitness into a `23.8%` congestion valley across $T = 24$ turns ($K = 4$ compactions = `6` hard context wipes).

![Figure 8 — Experiment B: Valley-Crossing Ratchet & Archive Topologies](figures/fig8_deep_valley_portfolio_ratchets.png)

| Arm | Ratchet / Portfolio Topology ($E = 1$, `30` Calls/Chain) | Pooled Retained Fitness % ($N=6$, Mean ± SEM) | Visited Peak % | Unique ASTs | Neon / Opus 5.5 / Astra Retained % | Mechanistic Finding |
|---|---|---:|---:|---:|---:|---|
| **`B1_strict_0tol_ratchet`** | Single `ACTIVE_POLICY`, zero-tolerance reversion | **63.82% ± 6.51%** | 63.82% | 9.67 | 63.3% / **53.8%** / 74.4% | Reliably protects gains; crosses moat when model emits coupled 3-part jump in 1 turn. |
| **`B2_unratcheted_score_visible`** | Single buffer overwritten every turn, exact scores shown | **50.91% ± 5.08%** | 55.41% | **11.83** | 42.2% / 46.7% / 63.8% | **Boundary condition of Phase 2 `score_only_no_ratchet`:** loses **-12.90 pts** on deep multi-wipe valleys (`3/3` models worse than `B1`). |
| **`B3_grace_period_worktree`** | Protected Champion + **3-turn Grace Explorer Worktree** | **62.75% ± 5.42%** | 62.75% | 9.83 | **75.9%** / 47.7% / 64.7% | Fastest early-epoch climb (leads all arms Turns 2–18, Figure 8A); boosts **Gemini 4 Neon +12.6 pts** (`63.3% -> 75.9%`). |
| **`B4_qd_map_elites_archive`** | **3-Niche Structural MAP-Elites Archive** (Simple / Branched / Stateful-`mem`) | **59.46% ± 10.13%** | 59.46% | 8.00 | 67.1% / 30.2% / **81.2%** | Unlocks highest overall ceiling on **GPT 6.3 Astra (`81.2%`)** & beats `B1` on Neon (`67.1%`), but splits 24-turn budget across niches on Opus (`30.2%`). |

**Key Discovery — Boundary Condition on Soft Ratchets:** While removing forced reversion (`score_only_no_ratchet`) helped cross shallow 1-turn refactors in Phase 2 (`72.3%`), **on a 3-component deep valley spanning 6 context wipes it suffers severe backward drift (`50.91%`, Figure 8A pink curve)**. Protecting a locked global champion is non-negotiable; pairing that champion with a **3-turn Grace Worktree (`B3`)** or **Stateful-`mem` MAP-Elites Niche (`B4`)** unlocks higher ceilings (`75.9%` on Neon, `81.2%` on Astra) when the turn budget is sufficient (`>= 10` turns per active niche).

---

## 10. Experiment C — Long-Horizon Epistemic Memory Topology (`8` Full Context Wipes, `QueueCircuitEnv`)

**Setup:** $T = 32$ turns on `QueueCircuitEnv` with hard context wipes every **$K = 4$ turns (`8` compactions)** under an identical `<= 250`-token memory cap across all four arms, tracking champion-safe post-wipe amnesia revisits (`amnesia_revisit_count`, counting only re-emissions of previously *falsified* AST skeletons that were never accepted).

![Figure 9 — Experiment C: Long-Horizon Epistemic Memory Topologies](figures/fig9_long_horizon_epistemic_memory.png)

| Arm | Memory Data Structure (`<= 250` Tokens, `8` Wipes) | Total LLM Calls / Chain | Pooled Retained Fitness % ($N=6$, Mean ± SD) | Unique ASTs Explored | Syntax Breakage % | Champion-Safe Amnesia Loops | Neon / Opus 5.5 / Astra Retained % |
|---|---|---:|---:|---:|---:|---:|---:|
| **`C1_flat_prose_compaction`** | Unstructured abstractive LLM prose summary | 40.0 | **73.07% ± 31.82%** | 14.67 | 9.90% | 0.00 | **86.4%** / 31.5% / **101.4%** |
| **`C2_anomaly_split_compaction`** | 2-section mechanics + anomaly-reserved LLM summary | 40.0 | **71.05% ± 25.68%** | 13.17 | 6.77% | 0.17 | 66.1% / 50.3% / 96.7% |
| **`C3_typed_epistemic_graveyard`** | 4-register Epistemic Ledger + memory-bounded `#hash` Tabu tags | 40.0 | **63.68% ± 23.17%** | 13.50 | 13.02% | 0.17 | 85.1% / 48.5% / 57.5% |
| **`C4_nonparametric_episodic_ledger`** | **Deterministic Zero-LLM Diff + Counterexample Ledger** | **32.0 (-20%)** | **67.63% ± 15.03%** | **18.83** | **5.21%** | 0.33 | 70.1% / **50.9%** / 81.9% |

**Three Mechanistic Insights on Long-Horizon Memory:**
1. **Zero-LLM Non-Parametric Episodic Memory (`C4`) Maximizes Structural Exploration & Halves Variance at 20% Lower Compute:** Replacing abstractive LLM summarization with a deterministic Python transition-diff + raw anomaly ledger (`C4`, **0 compactor LLM calls**) increases unique AST architectures explored by **+28% to +43%** (`18.83` ASTs vs. `13.17–14.67`), halves syntax breakage (`5.21%`), cuts cross-seed SD in half (`15.03%` vs. `31.82%`), lifts `Claude Opus 5.5` by **+19.4 pts** (`31.5% -> 50.9%`), and matches LLM-compacted trajectories call-for-call up to its 32-call budget (Figure 9C).
2. **Typed Epistemic Registers (`C3`) Accelerate Early Breakthroughs (`Turns 4–14`):** Explicitly separating `[CHAMPION_INVARIANT]`, `[PINNED_ANOMALIES]`, `[FALSIFIED_GRAVEYARD]`, and `[NEXT_FALSIFIABLE_BET]` produces the steepest early jump after Wipes 1 and 2 (`~53%` by Turn 11 vs. `~35%` for `C1`/`C2`, Figure 9A), though rigid graveyard aversion can over-constrain late-stage exploitation on `Astra`.
3. **AST-Normalized Code Carry-Over Already Suppresses True Amnesia Loops (`0.00–0.33` revisits/32 turns):** Once parameter tweaks of accepted champions are properly distinguished from falsified dead-end skeletons, carrying `ast.unparse(ACTIVE_POLICY)` across wipes anchors frontier models against repeating dead skeletons.

---

## 11. Experiment D — The Integrated Omega Research Harness vs. Proxy-Benchmark Goodharting (`DynamicDAGSchedulerEnv`)

**Setup (`entropic_exp/envs/scheduler_env.py`):** Frontier agents synthesize an online cluster & DAG task-scheduling heuristic `decide(obs, mem) -> (pool_pref, reserve_cut)` ($T = 20, K = 5$). Standard loops optimize against an **8-workload public Dev Benchmark ($J_{\text{dev}}$)** with predictable periodic bursts, while true scientific progress is measured offline on a **locked 32-workload Out-Of-Distribution Research Test Suite ($J_{\text{test}}$, never exposed to any arm)** containing aperiodic Poisson DAG storms, elephant-before-DAG fragmentation waves, and high-urgency/high-fanout heavy-RAM analytics decoys.

![Figure 10 — Experiment D: End-to-End Omega Research Harness vs. Proxy Goodharting](figures/fig10_omega_harness_anti_goodhart.png)

| End-to-End Harness Architecture | Calls / Chain | Visible Dev Fitness $J_{\text{dev}}$ % | **Locked OOD Test Fitness $J_{\text{test}}$ % ($N=6$, Mean ± SEM)** | **Goodhart Overfitting Gap ($J_{\text{dev}} - J_{\text{test}}$)** | Unique ASTs | **Neon / Opus 5.5 / Astra OOD %** | Statistical Contrast vs. `D1` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`D1_standard_dev_verifier`** (Scalar `J_dev` ratchet + flat prose) | 24.0 | 78.60% | **38.82% ± 3.59%** (`SD=8.8%`) | **+39.78% (Severe Overfit)** | 5.83 | 44.8% / 29.6% / 42.1% | Baseline |
| **`D2_entropic_dev_ratchet`** (Dev anomaly traces + `J_dev` ratchet) | 24.0 | 89.72% | **58.99% ± 8.36%** (`SD=20.5%`) | **+30.73% (Dev Overfit)** | 7.33 | 74.8% / 59.9% / 42.3% | **+20.17 pts** (Mann-Whitney $p = 0.0325$, `5/6` wins) |
| **`D3_homogeneous_self_play_harness`** (Typed Memory + QD Archive + **Same-Model** Stress Gen) | 44.0 | 76.97% | **84.14% ± 7.62%** (`SD=18.7%`) | **-7.17% (Zero Overfit)** | 7.00 | **97.5%** / 60.2% / **94.8%** | **+45.33 pts** (`6/6` wins, paired $t = 7.05, p = 0.00089$) |
| **`D4_omega_cross_family_harness`** (Typed Memory + QD Archive + **Cross-Family** Stress Gen) | 44.0 | **90.12%** | **95.10% ± 1.53%** (**`SD=3.7%`!**) | **-4.98% (Zero Overfit)** | **10.50** | **95.4% / 96.9% / 93.0%** | **+56.28 pts** (`6/6` wins, paired $t = 12.19, p = 7\times 10^{-5}$, Welch $t = 13.16, p < 10^{-6}$) |

### Anatomy of Goodhart Overfitting (`D1`) vs. Cross-Family Omega Discovery (`D4`)

Comparing **Claude Opus 5.5** on Seed 2 under the standard verifier loop (`D1`: `79.5%` Dev $\to$ **`34.0%` OOD**) versus the cross-family Omega Research Harness (`D4`, where **Gemini 4 Neon** acted as Opus's adversarial workload stress-tester: `88.0%` Dev $\to$ **`98.4%` OOD**) exposes the exact algorithmic difference:

```python
# 1. D1_standard_dev_verifier (Claude Opus 5.5, Seed 2, Turn 20 — runs/phase3/exp_d_opus.jsonl)
# Visible Dev Fitness: 79.5%  --->  True Locked OOD Fitness: 34.0% (+45.5% Goodhart Collapse!)
# FATAL BLIND SPOT: `if (crit >= 3.5 or rel > 2.2) and foot <= ff: return (0.9, cut)`
# Admits EVERY high-crit job to Fast Pool with bypass pref=0.9 regardless of RAM footprint (`foot`),
# allowing OOD Heavy Analytics Elephants (crit >= 3.5, ram = 0.45) to thrash & monopolize Fast Pool!
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    fan, ram, ff = obs['fanout'], obs['job_mem'], obs['free_fast']
    crit = obs['urgency'] * (1.0 + fan)
    foot = max(obs['job_cpu'], ram)
    if obs['tick'] == 0 or 'avg' not in mem:
        mem['avg'], mem['hot'] = 1.5, 0.3
    mem['avg'] = 0.9 * mem['avg'] + 0.1 * crit
    mem['hot'] = 0.9 * mem['hot'] + (0.1 if crit > 3.0 else 0.0)
    hot = mem['hot']
    rel = crit / max(mem['avg'], 0.3)
    val = rel / (0.3 + foot)
    cut = min(0.75, 0.05 + 0.45 * hot + 0.2 * max(0.0, 0.25 - ff))
    if (crit >= 3.5 or rel > 2.2) and foot <= ff:
        return (0.9, cut)
    ...
```

```python
# 2. D4_omega_cross_family_harness (Claude Opus 5.5 falsified by Gemini 4 Neon, Seed 2, Turn 20)
# Visible Dev Fitness: 88.0%  --->  True Locked OOD Fitness: 98.4% (Generalizes ABOVE Dev!)
# BREAKTHROUGH: Neon's stress workloads exposed high-crit elephant fragmentation, forcing Opus to
# discover true Smith density `crit / (foot + 0.05)` AND guard `pref = 0.9` behind `foot <= 0.3`,
# while capping `foot > 0.3 and crit > 6.5` at `pref = 0.6 < 0.65` so elephants NEVER bypass trunk reserve `cut`!
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    urg, fan, ram, ff = obs['urgency'], obs['fanout'], obs['job_mem'], obs['free_fast']
    crit = urg * (1.0 + fan)
    foot = max(obs['job_cpu'], ram)
    ema = 0.85 * mem.get('ema', 1.8) + 0.15 * crit
    mem['ema'] = ema
    hot = 0.8 * mem.get('hot', 0.3) + 0.2 * (1.0 if crit > 4.0 else 0.0)
    mem['hot'] = hot
    ratio = crit / (ema + 1e-06)
    density = crit / (foot + 0.05)
    if ram > 0.4 and fan < 0.5:
        return (-1.0, 0.0)
    pref = -0.5
    if density > 14.0:
        pref = 0.3
    if density > 9.0 and ratio > 0.9:
        pref = 0.5
    if foot > 0.3 and crit > 6.5:
        pref = 0.6
    if foot <= 0.3 and (crit > 4.5 or ratio > 1.6):
        pref = 0.9
    idle = ff > 0.55 and fan >= 0.5 and (foot <= 0.3)
    if pref < 0.0 and idle:
        pref = 0.4
    base = 0.08 + 0.3 * hot + (0.5 * foot if pref < 0.55 else 0.0)
    cut = 0.22 + 0.2 * hot if pref == 0.6 else base
    return (pref, min(0.75, max(0.0, cut)))
```

**Why Cross-Family Falsification (`D4: 95.10% ± 1.53%`) Beat Compute-Matched Homogeneous Self-Play (`D3: 84.14% ± 7.62%`):**
Notice that `D3` and `D4` use the **exact same LLM call budget (`44.0` calls/chain)**, exact same Typed Epistemic Memory, and exact same 3-Niche Quality-Diversity Archive. Yet in `D3`, **Claude Opus 5.5** attacking *its own* scheduler stalled at `60.22%` OOD (and `60.0%` syntax breakage across `D3`), whereas swapping the stress-generator to a **heterogeneous model family (`D4`)** jumped Opus 5.5 by **+36.7 percentage points to `96.94%` OOD**, lifted total architectural exploration from `7.0` to `10.5` unique ASTs, and collapsed cross-model standard deviation **5-fold** (`18.67%` $\to$ `3.74%`). Different model families possess **decorrelated inductive blind spots**: an adversary from a rival model family probes failure modes the builder model did not think to guard against.

---

## 12. Phase 3 Pre-Flight Cross-Family Red-Team Audits

Just as in Phases 1 and 2, all three Phase 3 environments and `research_harness.py` underwent independent adversarial audits by **GPT 6.3 Astra** (`runs/audits/astra_phase3_audit.md`), **Claude Opus 5.5** (`runs/audits/opus_phase3_audit.md`), and **Gemini 4 Neon** (`runs/audits/neon_phase3_audit.md`) prior to full execution:

1. **GPT 6.3 Astra** discovered a `96.05%` stateless float-ACK side-channel exploit on an early draft of `CoupledRelayEnv` and a `96.35%` footprint-blind `urgency * fanout` shortcut on `DynamicDAGSchedulerEnv`; both were eliminated (locked down in `test_phase3_redteam_exploits_defeated` at `29.2%` and `< 70%`) via realistic packet jitter, 3-tick storm impulse lead, and high-urgency/high-fanout Heavy Analytics Elephants.
2. **Claude Opus 5.5** caught a subtle metric bug where rejected constant-tweaks of an accepted champion would mark the champion's own AST skeleton as falsified (`amnesia_revisit_count` / Tabu alerts), caught potential OOD validation crash side-channels in `Exp A` & `Exp D`, and ensured `D3`/`D4` stress fallback defaults match the dev distribution rather than OOD modes.
3. **Gemini 4 Neon** enforced strict `<= 250`-token memory-bounded Tabu checking (eliminating any out-of-band Python hash-set confound in `C3`/`C4`), equalized `1,100`-token output budgets in `A2`/`A3` vs. `A4`, neutralized `B3`/`B4` status prompts, and added `cum_llm_calls` compute-normalized efficiency logging.

