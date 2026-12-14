Here is a critical ICML/NeurIPS-style audit of `entropic_exp/research_harness.py`, grouped by severity (**P1** = reviewer-blocking confound/bug, **P2** = important fairness/accounting gap, **P3** = edge case).

---

### P1 — Critical Confounds & Bugs

1. **Exp C (`C3`/`C4`) Unbounded External Oracle Leaks Outside the 250-Token Budget**
   - While `COMPACTED_MEMORY` is strictly capped at 250 tokens across `C1`–`C4`, `C3` and `C4` also receive an **unbounded, exact-hash memory oracle** outside that budget: `prior_epoch_rejected_hashes` grows indefinitely across all epochs and injects `TABU_GRAVEYARD_ALERT` directly into `TURN_PACKET` when a prior rejected AST is revisited.
   - `C3` additionally feeds `tabu_tags[-5:]` into its compactor prompt outside `prev_summary`.
   - **Reviewer objection:** *Are `C3`/`C4` winning because of better 250-token memory topology, or because they have an infinite-horizon deterministic hash table alerting them at runtime?*
   - **Fix:** Either (a) bound `prior_epoch_rejected_hashes` to only the tags actually serialized inside the 250-token `COMPACTED_MEMORY`, or (b) run an ablation (`C3_no_alert` / `C1_with_alert`) and explicitly frame the runtime Tabu alert as part of the *harness* rather than the 250-token memory alone.

2. **`classify_ast_niche` Bugs (`" keys"` Typo & Missing `AugAssign` / `setdefault` Reads)**
   - **Typo:** `if node.func.attr in ("get", " keys", "values", "items"):` has a leading space in `" keys"`, so `mem.keys()` is never counted as a read.
   - **`AugAssign` blind spot:** `mem['k'] += 1` produces an `ast.Subscript` with `ctx=ast.Store()` inside `ast.AugAssign`, setting `writes_mem = True` but leaving `reads_mem = False`. Similarly, `mem.setdefault(...)` and `mem.pop(...)` both read and write `mem`, and `'k' in mem` / `len(mem)` read `mem` without a `Subscript` or method call.
   - **Impact:** Stateful policies using `mem['c'] += 1` or `mem.setdefault(...)` are misclassified into Niche 0/1 (`Stateless`), corrupting `B4`/`D3`/`D4` MAP-Elites archives and `qd_niches_filled`.

3. **Exp A (`A2`/`A3` vs `A4`) Output-Token Budget Asymmetry**
   - In `A2`/`A3`, the builder must fit **both** `<EXPERIMENTS>` (6 JSON dicts) **and** `decide(obs, mem)` inside `max_tokens=750`.
   - In `A4`, the builder gets the full `750` tokens exclusively for `decide(obs, mem)`, while the adversary gets a separate `420` tokens for `<EXPERIMENTS>` (1,170 total completion tokens/turn).
   - **Fix:** Increase `max_tokens` for `A2`/`A3` (e.g., `750 + 420` or `1100`) so `A2`/`A3` are never truncated on code generation due to outputting 6 JSON dicts first.

---

### P2 — Important Fairness, Accounting & Parsing Issues

4. **Compute-Normalized Reporting for Exp A (`A4`) and Exp D (`D3`/`D4`)**
   - `A4` makes 1 extra adversary LLM call/turn (`max_tokens=420`); `D3`/`D4` make 1 extra adversary LLM call/turn (`max_tokens=180`) **plus** up to 6–7 extra simulator episode rollouts/turn (`adv_bank` evaluation + pruning).
   - **What to log per turn in JSONL:**
     - `builder_prompt_tokens`, `builder_completion_tokens`, `adversary_prompt_tokens`, `adversary_completion_tokens`, `compactor_prompt_tokens`, `compactor_completion_tokens` (and `total_tokens_cum`, `total_llm_calls_cum`).
     - `sim_episodes_evaled_cum` (for Exp D).
   - **How to report:** Present primary curves both **per-turn** (fixed physical lab / deployment horizon) and **per-total-token / per-dollar**. Explicitly note that `D3` vs `D4` is **already compute-matched** (both make 1 adversary call/turn), cleanly isolating *cross-family* vs *self-play* diversity; and in Exp C, highlight that `C4` uses **0 compactor LLM calls** (cheaper than `C1`–`C3`).

5. **Exp B (`B3`/`B4` vs `B1`/`B2`) Prompt-Coaching & Context Asymmetry**
   - `B3`/`B4` receive a `secondary_block` containing a second full policy (inherent to portfolio/archive methods, but worth acknowledging as 2x policy-context tokens).
   - More importantly, `B3`/`B4` inject explicit strategic coaching (*"complete this multi-part structural explorer branch to cross temporary score valleys"*, *"tune thresholds!"*, *"Refine its parameters to beat Global Champion"*) that `B1`/`B2` do not receive.
   - **Fix:** Neutralize `B3`/`B4` status strings to purely factual state descriptions (matching `B1`/`B2`'s tone) so gains are attributable to the *ratchet/archive topology* rather than prompt engineering.

6. **`parse_proposed_experiments` Strips ```` ```json ```` Blocks**
   - The fallback `re.sub(r"```.*?```", "", raw_text, flags=re.DOTALL)` intends to strip Python blocks, but strips **all** fenced code blocks—including ```` ```json ... ``` ```` if the model omits `<EXPERIMENTS>` tags.
   - Also, `try ... except Exception: continue` wraps the entire `for item in data:` loop, so one malformed dict in item #2 drops valid items #3–#6. Wrap `env.clamp_experiment(item)` in its own `try/except`.

7. **`parse_stress_workload_config` Silent Fallback & `"false"` String Bug**
   - `bool(d.get("elephant_before_dag", True))` evaluates `"false"` (a non-empty string) to `True`. Parse string booleans explicitly.
   - Unlike `parse_proposed_experiments`, `parse_stress_workload_config` does not return a `parsed_ok` flag, so silent fallbacks to `defaults` (e.g., on nested JSON where `{.*?}` truncates at the first `}`) are invisible in the logs. Log `adv_workload_parsed: bool`.

---

### P3 — Minor Edge Cases

8. **Exp B (`B3_grace_period_worktree`) Grace-Turn Edge Cases**
   - **Invalid code freezes grace countdown:** If the agent emits an invalid AST while `explorer_grace_left > 0`, the `else:` branch does not decrement `explorer_grace_left`, granting unlimited retries on invalid code.
   - **Pruning only hashes the final turn:** When `explorer_grace_left == 0`, `pruned_explorer_hashes.add(ast_hash)` only records the last turn's AST hash, not the initial explorer branch hash if it was modified during grace turns.

9. **`classify_ast_niche` Aliasing**
   - Simple aliasing (`m = mem; m['x'] = 1`) bypasses `node.value.id == mem_name`. Unlikely to be a major confound, but worth noting if models frequently alias `mem`.
