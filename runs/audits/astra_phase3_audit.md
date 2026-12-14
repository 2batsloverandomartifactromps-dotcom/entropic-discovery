**Verdict: Both structural difficulty claims are falsified.** Discovery has independent sampling, but its validation inputs are exposed through a separate API.

Tested all 32 default validation episodes using AST-sanitized, compiled policies. No files modified.

## P1 — Relay: stateless policy achieves 96.05%

The environment itself provides writable, observable state through `q_local` and delayed acknowledgments.

```python
def decide(obs: dict, mem: dict) -> tuple[float, float]:
    a = round(obs["last_acked"], 2)
    if obs["burst_corr"] > .5:
        return 8, .37
    if a == 7.84 or a == 21.56:
        return 21, .37
    if a == 20.58 or a == 20.92 or a == 21.91 or a > 47 or obs["tick"] < 4:
        return 48, 0
    return (22, .37) if obs["q_local"] > 48 else (48, 0)
```

| Validation seed | Normalized fitness |
|---|---:|
| Default | **96.05%** |
| 42 | 95.85% |
| 43 | 95.55% |
| 44 | 94.67% |

The initial throttle creates a detectable backlog. Deterministic ACK values subsequently encode earlier actions and storm status.

**Lines:** `relay_env.py:199–208, 229–234, 241–244, 269–281`.

The pipe enforces temporal coordination, but does **not** enforce explicit `mem` usage. The necessity claim at lines 6–22 is untenable.

## P1 — Scheduler: criticality-only policy achieves 96.35%

```python
return obs["urgency"] * obs["fanout"] - 1, 0
```

No footprint, capacity, reservation, or memory inputs required. Even threshold `2` achieves **93.23%**.

Critical jobs have minimum product `1.85 × 1.35 = 2.4975`. Every other generated class has maximum product ≤1.4725. Consequently, a single threshold perfectly separates critical jobs.

**Lines:** `scheduler_env.py:164–190, 301–326, 494–496`.

The generator needs overlapping criticality distributions across materially different footprints.

## P2 — Discovery: validation inputs are recoverable

- **Routine sampling isolation passes.** Independent generators and seeds at `discovery_env.py:166–169, 228–249, 261–267`.
- **Strict API isolation fails.** `build_probe_states()` returns copies of every validation observation (`341–348`). `run_noisy_lab_experiment()` returns the clean target alongside the noisy measurement (`261–267`).

I recovered **256/256 exact validation targets** by composing these methods.

The current harness discards clean measurements (`research_harness.py:313,417`), so this establishes an API-level exposure, not demonstrated agent-facing leakage.

## P3 — Specification discrepancies

- `relay_env.py:54` advertises different ingress limits, loss penalties and latency costs from `193–195,278`.
- `scheduler_env.py:6` documents Fast capacity `1.00`, while `247` implements `0.42`.

**Scheduler telemetry passes.** Verified observation alignment across all 3,072 OOD ticks and window lengths 1, 8 and 96. Release timing, trace indexing and inclusive window endpoints are consistent (`scheduler_env.py:270–291,339–349,413–430`).

**Reproducibility note:** `scheduler_env.py` changed concurrently during the audit. Scheduler results above use the latest tested SHA-256 prefix `ee6ba6cebdc7`. The earlier version also admitted a footprint-only policy exceeding 100%.