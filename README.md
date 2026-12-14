# Entropic Discovery & Open-Ended Autonomous Research Harnesses

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Offline Verification](https://img.shields.io/badge/Zero--API_Replay-10%2C554_Turns_%2F_8%2C365_Policies_Verified-059669.svg)](scripts/verify_all.sh)

> **What does an autonomous AI agent actually need under finite, compacting memory to achieve genuine algorithmic and scientific breakthroughs—without collapsing into dogma, stalling at local hills, or Goodharting proxy benchmarks?**
>
> Across **10,554 logged optimization turns (~13,044 LLM calls)** spanning **25 datasets**, **6 hidden-physics & computer-science discovery domains**, **29 experimental & research-harness arms**, and **4 LLM families** (`DeepSeek-V4.1-Flash`, `Gemini 4 Neon`, `Claude Opus 5.5`, and `GPT 6.3 Astra`):
> 1. **Part I — First-Order Law of Compacting Agents (`8,250` turns, Figures 1–6):** Internal logit temperature ($\tau = 1.15$) + verifier reward fails to replace exogenous world entropy ($\tau = 0.2$ + causal peak-variance anomaly traces). Closed-box compaction calcifies priors and degrades performance below Turn-0 baselines; verifier-only search freezes on local parametric hills (`7.6–17.4` unique ASTs); pairing anomaly-indexed world traces with cardinal payoff feedback wins **9 / 9 `(Domain × Frontier Model)` cells** (`p = 0.00195`, **+30.5 to +56.1 pts**).
> 2. **Part II — Engineering an Open-Ended Research Harness (`2,304` frontier turns, Figures 7–10):** When no oracle selects anomalies and only a small dev benchmark is visible, standard verifier loops severely Goodhart (`78.6%` Dev $\to$ **`38.8%` OOD**). Combining **Surprise-Driven / Cross-Family Adversarial Falsification**, **Champion-Protected Stepping-Stone Archives**, and **Typed / Non-Parametric Epistemic Memory** (**Omega Cross-Family Research Harness**) eliminates Goodharting and reaches **`95.1% ± 1.5%` true OOD generalization** across Gemini 4 Neon (`95.4%`), Claude Opus 5.5 (`96.9%`), and GPT 6.3 Astra (`93.0%`) (`+56.3` pts over standard loops, $p = 7 \times 10^{-5}$; `+11.0` pts and **5x lower SD** than compute-matched single-model self-play).

For complete mathematical specifications, all 29-arm statistical tables, hypothesis tests, and discovered Python controllers, see **[`FINDINGS.md`](FINDINGS.md)**.

---

## Quickstart: Zero-API-Key Deterministic Verification (~20 Seconds on CPU)

Every logged turn across all 25 JSONL datasets in [`runs/`](runs/) stores the exact AST-sanitized Python `candidate_code` and `active_policy_code`. Clone and run one command to execute all `16` unit & red-team regression tests, **deterministically replay all `8,365` valid logged policies across all `10,554` turns from scratch on CPU with zero API keys (0 discrepancies)**, and regenerate all **10 publication figures (`figures/fig1`–`fig10`)** and JSON statistical reports:

```bash
git clone https://github.com/2batsloverandomartifactromps-dotcom/entropic-discovery.git
cd entropic-discovery

python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Runs 16 pytest tests + exact zero-API replay of all 10,554 turns + regenerates Figures 1-10
bash scripts/verify_all.sh
```

---

## Part I: Exogenous World Entropy vs. Logit Noise & Incentive Ratchets (Figures 1–6)

Held strictly constant across arms: periodic stateless compaction (`temperature = 0.0` into $\le 250$ tokens every $K = 5$ turns with hard context wipe) and strict AST hygiene (`ast.unparse()` stripping all comments/docstrings, $\le 45$ lines, $\le 24$-char identifiers, immutable `math` proxy, zero cross-episode state).

![Figure 1 — Collapse & Discovery Trajectories](figures/fig1_collapse_discovery_trajectories.png)

![Figure 2 — White Noise vs. World Friction](figures/fig2_white_noise_vs_world_friction.png)

![Figure 5 — Multi-Domain 7-Arm Invariance](figures/fig5_multidomain_7arm_invariance.png)

![Figure 6 — Mechanistic Ablations & 3x3 Cross-Frontier Generalization](figures/fig6_mechanistic_ablations_and_3x3_frontier.png)

| Frontier Agent | Market (`PerishableRegimeEnv`) Verifier $\to$ Entropic | Systems (`QueueCircuitEnv`) Verifier $\to$ Entropic | Energy (`BatteryGridEnv`) Verifier $\to$ Entropic |
|---|---|---|---|
| **Gemini 4 Neon** | `73.8%` $\to$ **`119.8%`** (**+46.0 pts**) | `19.9%` $\to$ **`52.5%`** (**+32.6 pts**) | `65.9%` $\to$ **`122.0%`** (**+56.1 pts**) |
| **Claude Opus 5.5** | `28.8%` $\to$ **`81.2%`** (**+52.4 pts**) | `12.2%` $\to$ **`58.2%`** (**+46.0 pts**) | `39.3%` $\to$ **`73.4%`** (**+34.1 pts**) |
| **GPT 6.3 Astra** | `50.5%` $\to$ **`101.0%`** (**+50.5 pts**) | `13.3%` $\to$ **`60.4%`** (**+47.1 pts**) | `84.8%` $\to$ **`115.3%`** (**+30.5 pts**) |

---

## Part II: Engineering an Open-Ended Frontier Research Harness (Figures 7–10)

To move from controlled benchmarks to **arbitrary, unknown research problems**, Phase 3 ([`entropic_exp/research_harness.py`](entropic_exp/research_harness.py)) tests four core research-harness mechanisms directly across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra** ($N = 6$ paired frontier trajectories per arm, `2,304` turns / `3,144` frontier calls):

### Experiment A — Active Experiment Design & Surprise Pinning (`SymbolicLawDiscoveryEnv`)
When no oracle hands the agent anomalies (zero held-out test scores ever shown; agent runs $M = 6$ lab experiments/turn on an unknown 7D reactor), passive routine science stalls dead on the `54.4%` textbook Arrhenius moat (**`54.45% ± 2.78%`**). **Surprise-driven active probing + Top-12 Counterexample Pinning (`A3`)** jumps OOD scientific law accuracy to **`74.51% ± 2.18%`** (**+20.1 pts**, Welch $t = 5.18, p = 0.00049$), outperforming both unconstrained self-probing (`67.4%`) and pure corner-shock adversaries (`61.8%`, which sacrifice controlled single-variable identifiability by firing `92.4%` simultaneous multi-corner shocks).

![Figure 7 — Experiment A: Active Surprise Probing & Falsification](figures/fig7_active_falsification_science.png)

### Experiment B — Crossing Multi-Turn Structural Valleys (`CoupledRelayEnv`)
On a two-hop packet relay requiring **3 coupled mechanisms** across 6 hard context wipes (where partial FEC without wire-rate pacing drops fitness into a `23.8%` congestion valley), Phase 2's unratcheted score-visible rule (`B2`) suffers backward drift (**`50.91% ± 5.08%`**, `-12.9` pts below strict ratcheting across all 3 models). Protecting a locked global champion is essential (`63.8%`), while **3-Turn Grace Worktrees (`B3`)** accelerate early-epoch discovery (boosting Gemini 4 Neon to **`75.9%`**) and **3-Niche MAP-Elites Archives (`B4`)** reach the top frontier ceiling on GPT 6.3 Astra (**`81.2%`**).

![Figure 8 — Experiment B: Multi-Turn Valley-Crossing Topologies](figures/fig8_deep_valley_portfolio_ratchets.png)

### Experiment C — Long-Horizon Epistemic Memory Across 8 Full Wipes (`QueueCircuitEnv`, `T = 32, K = 4`)
Under an identical `<= 250`-token memory ceiling across 8 context wipes, **eliminating abstractive LLM summarization** via a deterministic **Non-Parametric Episodic Diff & Counterexample Ledger (`C4`)** saves **20% of total LLM calls** (`32` vs. `40`), explores **+28% to +43% more unique AST architectures (`18.83` ASTs)**, halves syntax breakage (`5.21%`) and cross-seed SD (`15.0%` vs. `31.8%`), and lifts Claude Opus 5.5 by `+19.4` pts (`31.5%` $\to$ `50.9%`), while 4-register **Typed Epistemic Ledgers (`C3`)** produce the fastest early-wipe acceleration (Turns 4–14).

![Figure 9 — Experiment C: Long-Horizon Epistemic Memory Topologies](figures/fig9_long_horizon_epistemic_memory.png)

### Experiment D — The Omega Cross-Family Research Harness vs. Proxy Goodharting (`DynamicDAGSchedulerEnv`)
On online heterogeneous cluster DAG scheduling (optimizing on `8` periodic dev workloads, evaluated offline on `32` locked OOD workloads), standard dev-set verifier loops severely Goodhart (`78.6%` Dev $\to$ **`38.8% ± 3.6%` OOD**, `+39.8%` overfitting gap). Combining **Typed Epistemic Memory + 3-Niche QD Stepping-Stone Archive + Heterogeneous Cross-Family Adversarial Workload Generation (`D4: Omega Harness`)** eliminates Goodharting and achieves **`95.10% ± 1.53%` OOD generalization** (`+56.3` pts over `D1`, $p = 7 \times 10^{-5}$; `+11.0` pts and **5x lower SD** than compute-matched single-model self-play `D3`, lifting Opus 5.5 from `60.2%` in self-play to **`96.9%`** via cross-family blind-spot decorrelation).

![Figure 10 — Experiment D: End-to-End Omega Research Harness vs. Proxy Goodharting](figures/fig10_omega_harness_anti_goodhart.png)

---

## Running Experiments

```bash
# Part I / Phase 2 OpenAI-compatible exact-temperature suites (perishable | queue | battery)
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4.1-mini"

.venv/bin/python scripts/run_experiments.py \
  --suite primary_7arm --domain perishable --arms 7arm \
  --seeds 5 --turns 60 --compact-k 5 --out runs/custom_run.jsonl

# Part II / Phase 3 Frontier Research Harness Experiments (A | B | C | D across neon | opus | astra)
.venv/bin/python scripts/run_phase3.py \
  --exp D --builder opus --seeds 2 --api-concurrency 4 --chain-concurrency 4 \
  --out runs/phase3/custom_exp_d.jsonl
```

---

## Repository Structure

```text
entropic-discovery/
├── entropic_exp/
│   ├── arms.py                 # Core 7-arm factorial + 6 mechanistic entropy & incentive ablations
│   ├── env.py                  # Domain 1: PerishableRegimeEnv (market pricing & asymmetric anchor)
│   ├── envs/
│   │   ├── queue_env.py        # Domain 2: QueueCircuitEnv (distributed load-shedding & GC/DB regimes)
│   │   ├── battery_env.py      # Domain 3: BatteryGridEnv (grid storage arbitrage & 1-tick reserves)
│   │   ├── discovery_env.py    # Domain 4: SymbolicLawDiscoveryEnv (7D active scientific law discovery)
│   │   ├── relay_env.py        # Domain 5: CoupledRelayEnv (2-hop 3-component structural valley)
│   │   ├── scheduler_env.py    # Domain 6: DynamicDAGSchedulerEnv (online DAG scheduling & anti-Goodhart)
│   │   └── __init__.py         # Unified 6-domain registry (`make_env`)
│   ├── hygiene.py              # AST sanitizer, loop/range/pow tripwires, immutable math, AST skeleton hash
│   ├── metrics.py              # 256x7 BehavioralProbeGrid & BAAI/bge-small-en-v1.5 collapse embedder
│   ├── prompts.py              # Turn prompt builder & domain-neutral stateless compactor templates
│   ├── providers.py            # Async OpenAI-compatible client + metered CLI agent runners
│   ├── harness.py              # Phase 1-2 factorial loop with paired CRN & deduplicating resume
│   └── research_harness.py     # Phase 3 Lab: Active Probing, Cross-Family Falsifiers, QD/Grace, Epistemic Memory
├── scripts/
│   ├── run_experiments.py      # Phase 1-2 experiment runner CLI
│   ├── run_phase3.py           # Phase 3 Experiments A-D frontier research harness runner CLI
│   ├── verify_logged_runs.py   # Zero-API deterministic replay verifier across all 6 domains & 25 datasets
│   ├── analyze_and_plot.py     # Statistical tests & Figures 1-4
│   ├── analyze_extended.py     # Multi-domain invariance, mechanistic ablations & Figures 5-6
│   ├── analyze_phase3.py       # Phase 3 statistical analysis & CS-paper Figures 7-10
│   └── verify_all.sh           # One-command offline reproduction (16 pytest tests + replay + Figures 1-10)
├── tests/
│   └── test_suite.py           # 16 unit & cross-family adversarial red-team regression tests
├── runs/
│   ├── *.jsonl                 # Phase 1 primary 7-arm & Perishable frontier trajectories
│   ├── extended/*.jsonl        # Phase 2 multi-domain 7-arm, 6 mechanistic ablations & 3x3 frontier logs
│   ├── phase3/*.jsonl          # Phase 3 Experiments A-D trajectories across Neon, Opus 5.5, and Astra
│   ├── audits/*.md             # 9 pre-flight adversarial red-team audits across Phases 1, 2, and 3
│   ├── comprehensive_report.json
│   └── phase3_report.json
├── figures/                    # 10 high-DPI publication figures (fig1..fig10.png)
├── FINDINGS.md                 # Complete two-part CS-paper empirical report & discovered Python laws
└── LICENSE                     # Apache License 2.0
```

---

## Provenance & Cross-Family AI Refereeing

Built, executed, and cross-audited collaboratively across **Gemini 4 Neon**, **Claude Opus 5.5**, and **GPT 6.3 Astra**, plus exact-temperature sweeps on **DeepSeek-V4.1-Flash**. Across all three phases, all three frontier model families served as independent pre-flight adversarial referees ([`runs/audits/`](runs/audits/)), uncovering and patching physics shortcuts, side-channel exploits, OOD crash leaks, champion-skeleton amnesia false positives, and memory-budget asymmetries before data collection. All `8,365` valid Python controllers across `10,554` logged turns are machine-verified offline via [`scripts/verify_logged_runs.py`](scripts/verify_logged_runs.py).

## License

Released under the [Apache License 2.0](LICENSE).
