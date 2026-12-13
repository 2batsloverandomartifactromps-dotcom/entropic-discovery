# Entropic Discovery: Exogenous World Entropy vs. Logit Noise & Incentive Ratchets Under Compacting Agent Memory

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Offline Verification](https://img.shields.io/badge/Zero--API_Replay-8%2C250_Turns_Verified-059669.svg)](scripts/verify_all.sh)

> **Can internal LLM sampling temperature ($\tau = 1.15$) plus an exact verifier reward replace exogenous world entropy ($\tau = 0.2$ + raw observable shock traces) when an autonomous coding agent operates under periodic memory compaction?**
>
> **No.** Across **8,250 logged policy-optimization turns (~9,900 LLM generation & compaction calls)** spanning **3 hidden-physics control domains**, **13 experimental & mechanistic ablation arms**, and **4 model families** (`DeepSeek-V4.1-Flash`, `Gemini 4 Neon`, `Claude Opus 5.5`, and `GPT 6.3 Astra`), verifier-only optimization locks onto a local parametric hill and structurally flatlines—even at $\tau = 1.15$. Genuine algorithmic discovery requires **both** causal, anomaly-indexed exogenous world telemetry ($E = 1$) to break local priors **and** a quantitative payoff signal ($I = 1$) to retain structural breakthroughs across lossy memory compactions.

For the full statistical breakdown, mathematical environment specifications, 13-arm ablation tables, and discovered Python controllers, see **[`FINDINGS.md`](FINDINGS.md)**.

---

## Quickstart: Zero-API-Key Deterministic Verification (~15 Seconds on CPU)

Every trajectory turn logged across all 13 JSONL datasets in [`runs/`](runs/) includes the exact AST-sanitized Python `candidate_code` and `active_policy_code`. Anyone cloning this repository can run the unit & red-team regression suite, **deterministically replay every logged policy from scratch across all three 32-episode validation environments with zero API keys**, and regenerate all six publication figures (`figures/fig1`–`fig6`) and [`runs/comprehensive_report.json`](runs/comprehensive_report.json):

```bash
git clone https://github.com/2batsloverandomartifactromps-dotcom/entropic-discovery.git
cd entropic-discovery

python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Runs pytest suite + exact-match zero-API replay of all 8,250 logged turns + regenerates Figures 1-6
bash scripts/verify_all.sh
```

---

## Key Empirical Findings

### 1. Temperature Is Not Exogenous Entropy (7-Arm Exact-Temperature Factorials Across 3 Domains)

Holding model weights (`deepseek-v4p1-flash`), turn budget, stateless deterministic compaction (`temperature = 0.0` into $\le 250$ tokens every $K = 5$ turns with hard context wipe), and AST code hygiene ($\le 45$ lines, $\le 24$-char identifiers, zero comments/docstrings surviving compaction) strictly constant across $S = 5$ paired seeds per arm (`6,300` calls):

![Figure 1 — Collapse & Discovery Trajectories](figures/fig1_collapse_discovery_trajectories.png)

![Figure 2 — White Noise vs. World Friction](figures/fig2_white_noise_vs_world_friction.png)

- **Closed-Box Collapse (`Arms 1 & 2`, $E=0, I=0$):** Without world traces or payoff feedback, repeated 250-token compactions calcify untested priors (lag-1 summary cosine similarity `0.972–0.980`), driving retained policy performance **below** the Turn-0 naive policy in every domain (`-16.6%` / `-22.7%` in Market Pricing, `-35.4%` / `-29.8%` in Microservice Queue Control, `-255.6%` / `-299.5%` in Grid Battery Control).
- **High-Temperature Verifier Trap (`Arm 4: hightemp_verifier`, $\tau = 1.15, E=0, I=1$):** Raising logit temperature to $\tau = 1.15$ under an exact scalar verifier ratchet fails to cross hidden gradient moats—stalling at **44.3%** best fitness (`10.0` unique AST skeletons) vs. **65.0%** (`26.4` ASTs) for `Arm 6: entropic_discovery` ($\tau = 0.2, E=1, I=1$) and **66.4%** (`31.8` ASTs, single-chain peak **93.5% / \$34,288**) for `Arm 7*: entropic_anomaly_mem` in `PerishableRegimeEnv`, with the same ordering replicated in `QueueCircuitEnv` (`13.9%` vs. `18.9%`) and `BatteryGridEnv` (`58.1%` vs. `67.6%`).
- **Unratcheted Chaos (`Arm 5: chaos_drift`, $\tau = 0.2, E=1, I=0$):** Raw 8-tick shock telemetry drives broad structural AST invention (`20.4–29.4` unique ASTs) and visits strong policies (`59.3%` in Market Pricing; `64.9%` in Battery Control), but without an incentive signal the agent overwrites its own discoveries (`36.2%` and `28.2%` retained).

![Figure 5 — Domain Invariance Across Market Pricing, Distributed Load-Shedding, and Grid Battery Control](figures/fig5_multidomain_7arm_invariance.png)

| Arm | Temp ($\tau$) | Entropy ($E$) | Ratchet ($I$) | Market (`PerishableRegimeEnv`, $T=60$) Retained % / ASTs | Systems (`QueueCircuitEnv`, $T=45$) Retained % / ASTs | Energy (`BatteryGridEnv`, $T=45$) Retained % / ASTs |
|---|---:|:---:|:---:|---:|---:|---:|
| `1: closed_det` | 0.20 | Off | Off | -16.6% (22.0 ASTs) | -35.4% (12.8 ASTs) | -255.6% (14.0 ASTs) |
| `2: closed_hightemp` | 1.15 | Off | Off | -22.7% (31.4 ASTs) | -29.8% (14.0 ASTs) | -299.5% (19.0 ASTs) |
| `3: greedy_verifier` | 0.20 | Off | On | +59.4% (**7.6 ASTs**) | +11.4% (**14.2 ASTs**) | +31.7% (**14.4 ASTs**) |
| `4: hightemp_verifier` | 1.15 | Off | On | +42.6% (**10.0 ASTs**) | +13.9% (**15.0 ASTs**) | +58.1% (**17.4 ASTs**) |
| `5: chaos_drift` | 0.20 | On | Off | +36.2% (29.4 ASTs) | -5.3% (20.4 ASTs) | +28.2% (21.2 ASTs) |
| **`6: entropic_discovery`** | **0.20** | **On** | **On** | **+65.0% (26.4 ASTs)** | **+18.9% (20.6 ASTs)** | **+66.5% (23.4 ASTs)** |
| **`7*: entropic_anomaly_mem`** | **0.20** | **On** | **On (+Anom)** | **+61.7% / 66.4% best (31.8 ASTs)** | **+17.8% / 18.0% best (21.8 ASTs)** | **+47.7% / 56.4% best (23.4 ASTs)** |

---

### 2. Mechanistic Dissection & `3 × 3` Cross-Frontier Generalization

To isolate *which* properties of extrinsic input and incentives drive discovery, we ran **6 mechanistic ablation arms** on `PerishableRegimeEnv` ($T = 60$, `1,872` calls) and replicated the core $2 \times 2$ $(E \times I)$ factorial across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra** on all **3 control domains** (`9` domain-model cells, `1,728` frontier calls):

![Figure 6 — Mechanistic Dissection & 3x3 Cross-Frontier Generalization](figures/fig6_mechanistic_ablations_and_3x3_frontier.png)

- **Extrinsic Input Must Be Causal and Anomaly-Indexed (Figure 6A):** Shuffled non-causal 8-tick placebo tables (`placebo_entropy`: `60.5%` retained vs. `59.7%` at `0` ticks—zero meaningful fitness gain despite `19.5` AST edits), thin 2-tick causal windows (`thin_2tick_entropy`: `58.8%`, `9.8` ASTs), and uniform random 8-tick windows (`random_8tick_entropy`: `50.9%`, `20.8` ASTs) all trail **8-tick peak-variance anomaly telemetry** (`entropic_discovery`: **65.0%**, `26.4` ASTs; `entropic_anomaly_mem`: **66.4% best**, `31.8` ASTs), proving that discovery is driven by causal exposure to high-variance regime transitions rather than prompt length or formatting.
- **Cardinal Magnitude & Valley-Crossing Flexibility Beat 1-Bit Ratchets (Figure 6B):** Coarsening feedback to a 1-bit ordinal signal (`binary_1bit_ratchet`: `47.8%` retained) cripples search, whereas noisy 2-episode mini-batch ratchets remain resilient (`noisy_2ep_ratchet`: `58.5%`). Providing exact cardinal score + historical champion delta *without* zero-tolerance auto-reversion (`score_only_no_ratchet`) reaches **72.3% mean retained fitness** (peaking at **97.6% / \$35,511**), allowing temporary 1-turn fitness dips required by multi-turn structural refactors.
- **9 / 9 Unanimous Cross-Frontier Wins (`p = 0.00195`, Figure 6C):** Across every `(Domain × Frontier Model)` cell, `entropic_discovery` ($E=1, I=1$) decisively beats `greedy_verifier` ($E=0, I=1$):

| Frontier Agent | Market (`PerishableRegimeEnv`) Verifier $\to$ Entropic | Systems (`QueueCircuitEnv`) Verifier $\to$ Entropic | Energy (`BatteryGridEnv`) Verifier $\to$ Entropic |
|---|---|---|---|
| **Gemini 4 Neon** | `73.8%` $\to$ **`119.8%`** (**+46.0 pts**) | `19.9%` $\to$ **`52.5%`** (**+32.6 pts**) | `65.9%` $\to$ **`122.0%`** (**+56.1 pts**) |
| **Claude Opus 5.5** | `28.8%` $\to$ **`81.2%`** (**+52.4 pts**) | `12.2%` $\to$ **`58.2%`** (**+46.0 pts**) | `39.3%` $\to$ **`73.4%`** (**+34.1 pts**) |
| **GPT 6.3 Astra** | `50.5%` $\to$ **`101.0%`** (**+50.5 pts**) | `13.3%` $\to$ **`60.4%`** (**+47.1 pts**) | `84.8%` $\to$ **`115.3%`** (**+30.5 pts**) |

---

## Anti-Cheating Hygiene & Harness Invariants

Coding-capable models will accidentally or cleverly smuggle uncompressed state across memory boundaries unless constrained. [`entropic_exp/hygiene.py`](entropic_exp/hygiene.py) and [`entropic_exp/harness.py`](entropic_exp/harness.py) enforce five strict invariants across every arm:

1. **AST Comment/Docstring Stripping & Identifier Cap:** Every candidate policy is parsed via Python `ast`, validated against a strict node allowlist (no imports other than read-only `math`, no leading underscores/dunders, no attributes writes, no default arguments, no classes, no comprehensions, every identifier and string literal $\le 24$ characters), and re-emitted via `ast.unparse()` ($\le 45$ lines, $\le 1,800$ chars). Zero comments or docstrings survive compaction.
2. **Deterministic Stateless Compactor:** Every $K = 5$ turns, the message buffer is summarized at `temperature = 0.0`, `max_tokens = 250` across **all** arms (including $\tau = 1.15$ arms) using domain-neutral section templates so compactor variance never confounds generation variance.
3. **Hard Context Wipe:** At turn $5k + 1$, the raw turn buffer is wiped completely; the agent sees only `SYSTEM_SPEC`, `COMPACTED_MEMORY` ($\le 250$ tokens), `ACTIVE_POLICY` (`ast.unparse()`), and `TURN_PACKET`.
4. **Causal Orthogonality & Paired Common Random Numbers (CRN):** All arms are scored offline on the exact same locked 32-episode multi-regime suite (`val_seed` fixed per domain), with zero scores or validation exception strings leaked to $I = 0$ arms and `(seed, turn)`-indexed CRN rollout draws across all $E = 1$ arms.
5. **Zero-Judge Deterministic Metrics:** Normalized fitness (`fitness_pct`), `256 × 7` probe-grid behavioral distance (`beh_dist_10`, `exact_loop`), operator-preserving canonical AST skeleton novelty (`ast_skeleton_hash`, `cumulative_unique_asts`), and lag-1 summary embedding cosine similarity (`mem_cos_sim_prev` via `BAAI/bge-small-en-v1.5` + `mem_zlib_ratio`).

---

## Running New Experiments

To run any of the 3 control domains (`perishable`, `queue`, `battery`) or arm suites (`7arm`, `6arm`, `2x2`, `ablations`, or comma-separated arm IDs) against any OpenAI-compatible `/v1/chat/completions` endpoint (OpenAI, Fireworks, vLLM, sglang, etc.):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.fireworks.ai/inference/v1"          # or https://api.openai.com/v1, http://127.0.0.1:8000/v1
export OPENAI_MODEL="accounts/fireworks/models/deepseek-v4p1-flash"     # or any chat-completions model slug

# Run the 7-arm exact-temperature factorial on PerishableRegimeEnv
.venv/bin/python scripts/run_experiments.py \
  --suite primary_7arm \
  --domain perishable \
  --arms 7arm \
  --seeds 5 \
  --turns 60 \
  --compact-k 5 \
  --api-concurrency 10 \
  --chain-concurrency 10 \
  --out runs/custom_perishable_7arm.jsonl

# Verify deterministic replay and regenerate all figures & statistical reports
bash scripts/verify_all.sh
```

---

## Repository Structure

```text
entropic-discovery/
├── entropic_exp/
│   ├── arms.py              # Core 7-arm factorial + 6 mechanistic entropy & incentive ablation specs
│   ├── env.py               # Domain 1: PerishableRegimeEnv (market pricing, asymmetric anchor, 3 Markov regimes)
│   ├── envs/
│   │   ├── queue_env.py     # Domain 2: QueueCircuitEnv (distributed load-shedding, USL cliff, GC & DB regimes)
│   │   ├── battery_env.py   # Domain 3: BatteryGridEnv (grid storage arbitrage, Arrhenius aging, 1-tick reserves)
│   │   └── __init__.py      # Unified domain registry (`make_env`)
│   ├── hygiene.py           # AST sanitizer, loop/range/pow tripwires, immutable math proxy, AST skeleton hasher
│   ├── metrics.py           # 256x7 multi-domain BehavioralProbeGrid & BAAI/bge-small-en-v1.5 collapse embedder
│   ├── prompts.py           # Turn prompt builder & domain-neutral stateless compactor templates
│   ├── providers.py         # Async OpenAI-compatible exact-temp client + metered CLI agent runners
│   └── harness.py           # Core turn/compaction loop, causal-orthogonal TURN_PACKET, deduplicating resume
├── scripts/
│   ├── run_experiments.py   # Multi-domain, multi-suite experiment runner CLI
│   ├── verify_logged_runs.py# Zero-API deterministic policy replay & AST hash certificate verifier
│   ├── analyze_and_plot.py  # Statistical hypothesis tests & publication Figures 1-4
│   ├── analyze_extended.py  # Multi-domain invariance, mechanistic ablations & Figures 5-6
│   └── verify_all.sh        # One-command offline reproduction (pytest + replay verifier + figure generation)
├── tests/
│   └── test_suite.py        # Unit & adversarial red-team regression tests across domains, hygiene, and harness
├── runs/
│   ├── *.jsonl              # Primary 7-arm & Perishable 3-frontier raw turn logs
│   ├── extended/*.jsonl     # Queue & Battery 7-arm factorials, 6 mechanistic ablations, Queue & Battery frontier logs
│   ├── audits/*.md          # Pre-flight adversarial red-team audits by Neon, Opus 5.5, and GPT 6.3 Astra
│   └── comprehensive_report.json
├── figures/                 # High-DPI publication figures (fig1..fig6.png)
├── FINDINGS.md              # Full scientific report, ablation tables, and discovered Python control laws
└── LICENSE                  # Apache License 2.0
```

---

## Provenance & Cross-Family AI Refereeing

This benchmark, codebase, and empirical study were built and cross-audited through multi-agent collaboration across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra**, alongside exact-temperature sweeps on **DeepSeek-V4.1-Flash**. Prior to data collection in both phases, all three frontier models acted as independent adversarial referees ([`runs/audits/`](runs/audits/)), uncovering and patching regime-blind physics exploits, cross-episode sandbox state-smuggling vectors, invalid-turn mini-batch scalar leaks, and compactor prompt asymmetries. Every logged policy score in [`runs/`](runs/) is machine-checked via deterministic NumPy replay in [`scripts/verify_logged_runs.py`](scripts/verify_logged_runs.py).

## License

Released under the [Apache License 2.0](LICENSE).
