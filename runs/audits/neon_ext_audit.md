### 1. Secrets / Public Repo Safety (`providers.py`)
No hardcoded secrets, tokens, or private IPs found (`127.0.0.1:8000` is loopback; keys are read from env or local config).

- **P2 — Hardcoded personal quota baselines:** `start_used_pct` defaults (`32.0`, `27.0`, `17.0`) and `query_codex_used_pct()`'s `17.0` fallback reflect a single machine's snapshot instead of querying live initial usage (or defaulting to `None`/auto-init). On another machine or week, this can trip `QuotaCapReachedError` immediately or mis-meter the 16% delta.
- **P2 — `shell=True` on local config:** `resolve_openai_compat_credentials` executes `!`-prefixed `apiKey` values from `~/.pi/agent/models.json` with `shell=True`. Fine for local personal use, but worth documenting or gating behind an opt-in flag in a public repo.

### 2. Experimental Clarity (6 Mechanistic Ablations)
- **P1 — Dual-flag footgun (`incentive_ratchet` vs. `incentive_mode`):** `score_only_no_ratchet` sets `incentive_ratchet=False` alongside `incentive_mode="score_no_ratchet"`. Any harness code branching on `arm.incentive_ratchet` instead of `arm.incentive_mode` will silently break this arm. Make `incentive_mode` the single source of truth (or derive `incentive_ratchet` as a `@property`).
- **P2 — `thin_2tick_entropy` control pairing:** It uses `random_window`, whereas `entropic_discovery` uses `peak_variance`. Note explicitly that its clean dose-response control is `random_8tick_entropy` (not `entropic_discovery`) to avoid confounding window size with anomaly indexing.
- **P2 — `noisy_2ep_ratchet` underspecified in `ArmSpec`:** Clarify whether the ratchet re-evaluates the incumbent on fresh 2-episode draws or retains its cached lucky score (winner's curse), and expose `eval_episodes` on `ArmSpec` rather than encoding `2ep` only in the mode string.
