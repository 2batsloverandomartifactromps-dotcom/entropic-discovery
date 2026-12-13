1. **P1 — Battery regime-blind exploit** (`battery_env.py:235–242`). Verified across all 32 validation episodes. The following policy scores **4,445.22 vs `j_oracle` 3,408.31 (121.85% fitness)**, ignoring frequency, renewables and spike-specific detection.

   ```python
   def decide(obs, mem):
       s = obs["soc"]
       if obs["cell_temp"] > 30:
           return 0, 40
       if obs["price_mwh"] < 75:
           return 45, 40
       if s < 49:
           return 10, 40
       return -min(20, s - 49), 40
   ```

   Always bidding maximum reserve captures scarcity payments without predicting scarcity. Queue showed no confirmed exploit. My best tested retry-blind policy scored 18,243 vs 19,076.

2. **P2 — Telemetry has an off-by-one error in both environments** (`queue_env.py:356–363`, `battery_env.py:345–352`). All seven observation column names match their respective `obs` keys. However, `last_goodput`, `last_dropped` and `last_deg_cost` display **current-tick outcomes**, while `obs` supplies previous-tick outcomes. This misleads causal inference. Action columns (`admit`, `timeout`, `power_kw`, `reserve_kw`) are absent from `obs` and will raise `KeyError` if accessed as observations.

No files modified.