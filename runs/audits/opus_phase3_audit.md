I found three P1 problems: two that bias the experiments and one that makes the Exp C amnesia metric invalid. The verifier will agree with the logged scores, but that doesn't show selection was leak-free.

**These files were being edited while I audited.** During my read, someone changed the import to `prune_and_load_completed_chains` and fixed three bugs I would otherwise have reported:
- The compactor received 3-tuples where it unpacks pairs, which would have crashed at the first compaction (now converted at `:550`, `:910`, `:1207`).
- `classify_ast_niche` missed `mem[...] += ...`.
- It matched `" keys"` with a leading space (now fixed at `:96-105`).

Line numbers below are from the current version. Please re-check before citing them.

## P1

**1. Errors on the held-out test set decide validity and appear in the prompt (Exp A and D).** The held-out evaluation runs inside the same `try` as validation:
- Exp A: `research_harness.py:476-481`
- Exp D: `research_harness.py:1103-1107`

If a candidate crashes or returns non-finite values only on the held-out points, it is marked INVALID and rejected. The exception name is then printed into the next prompt (`:532`, `:1178`). An `OverflowError` that only fires in a hidden regime therefore tells the model something about that regime.

In Exp A the behaviour-vector probe states are the held-out inputs themselves (`discovery_env.py:341-348`, called at `:477`), so this path leaks too. The scores never reach a prompt or a ratchet decision; only this crash/validity signal does.

Fix: run the held-out and probe evaluations after the ratchet decision, in their own `try`. Log a crash flag and penalty score, never show it, and apply the same rule in the verifier.

**2. Exp D: the D3/D4 stress generator draws from the same family as the held-out suite.**
- The adversary's allowed ranges (`:191-197`) cover all four held-out modes (`scheduler_env.py:202-227`), and `periodic_lock` is forced off.
- When parsing fails, the defaults (0.30/0.32/True/1.06, `:175-181`) almost equal held-out mode 0 (0.28/0.30/True/1.06).
- D1/D2 never see a non-periodic workload.

No test instances overlap (the seeds differ), but D3/D4's gain is confounded with training on the test distribution. The paper needs a control arm that gets the same 6-slot bank filled with random non-periodic workloads and no adversary.

**3. The amnesia metric and tabu warnings fire on the champion's own structure.** `compute_ast_skeleton_hash` replaces all constants (`hygiene.py:377-429`). So one rejected parameter tweak of the champion puts the champion's skeleton in the rejected set (`:805`, `:831`, `:848`, `:1140`).

After that, every later tweak of the champion:
- counts toward `amnesia_revisit_count` (`:738-740`, `:1113-1115`);
- in C3/C4, triggers a `TABU_GRAVEYARD_ALERT` telling the model to abandon the champion's architecture (`:864`).

Hashes are never removed from the rejected set after acceptance. Fix: exclude the current champion's hash and any hash that was later accepted.

## P2

4. **Unguarded evaluations can kill whole runs.**
   - Exp A: the champion is called on new probe points at `:427` and `:452`. Clamped boundary points such as `batch_age=0` can make `math.log` fail.
   - Exp D: `:1076`, `:1080`, and the candidate's dev/stress evaluation at `:1122` are outside the `try`.
   - The probing arms (A2–A4, D3/D4) are more exposed, so failed runs bias which seeds survive.
5. **B3 bookkeeping.**
   - When the grace period expires, `:784` prunes the hash of the current turn's candidate, not the explorer's, so the same explorer skeleton can get grace again.
   - Rejections inside the explorer branch and turns accepted into the B4 archive never reach `current_epoch_rejected_hashes`. Amnesia counts therefore can't be compared across B1–B4.
6. **The "≤250 tokens" cap is not measured in tokens.** `truncate_to_token_budget` (`providers.py:40-64`) caps words and characters (about 190 words / 1,100 chars).
   - C4's numeric, pipe-separated ledger likely exceeds 250 real tokens, giving it more memory than C1–C3.
   - In C3, a full LLM summary (~1,000 chars) plus the tabu footer (~150 chars) goes over the cap. The truncation cuts from the end, which drops the newest tabu tags (`:905-906`).
   - C4's anomaly snapshot keeps only the first 4 lines (`:239`). The queue slice starts with 3 header lines (`queue_env.py:354-358`), so only one data row survives.
7. **What the verifier can't show.** It doesn't check `best_*`, `accepted_by_ratchet`, or D's dev-score and generalization-gap fields. It also can't replay ratchet decisions, because A's notebook points and D's stress configurations aren't logged. "Zero-API replay" certifies the logged scores, not that selection was leak-free.

## P3
- B3 grace isn't consumed on invalid turns (`:779`). The "Explorer promoted" message prints even when the winner wasn't the explorer.
- B4 archive acceptances are logged as `accepted_by_ratchet=False`. `classify_ast_niche` still misses `"k" in mem` and aliasing, and counts `del mem[k]` as a read.
- Exp D's QD archive starts with a dev-score entry (`:1009`) but later compares robust-objective entries, which are never re-scored as the stress bank changes.
- `best_profit_so_far` in A/D is an oracle maximum the agent couldn't select, so don't headline it. B/C have no held-out split at all; B2 shows that score as "Best Visited" (`:758`).
- A3 differs from A2 in both instructions and objective (50% weight on the counterexample bank), so the two effects are confounded.
- `run_phase3.py` never prunes partial runs after crashes or quota trips; only the next start does. The verifier docstring lists outdated domains.

## Q3: does the verifier agree?
Yes, for `active_profit_mean` and `candidate_profit_mean` across all 16 arms, including invalid and rejected turns:
- Logged values are `evaluate_ground_truth` on the same cleaned code.
- The verifier's default sanitize limits (`hygiene.py:152-156`) match the harness's 45/24.
- `make_env` covers discovery, relay, queue and scheduler.
- Invalid turns check only the active policy.
- B2's active policy equals its candidate, and B3/B4 log only the champion.

The one catch: once fix #1 lands, a valid candidate can crash on the held-out set, so the verifier must apply the same crash/penalty rule.

I didn't edit any files or run the tests. I tried to check the board for who is editing these files, but that call was denied.
