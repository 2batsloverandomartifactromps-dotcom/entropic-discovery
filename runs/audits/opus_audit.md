**P1: real loopholes and bugs**

1. **The loop tripwire can be bypassed in several ways.**
   - `_loop_guard` sits in the policy's globals, and the name passes every check. A body like `_loop_guard[0] = -10**18; while True: pass` hangs.
   - Comprehensions and C-level builtins are never instrumented: `sum(range(10**13))`, `[0]*10**10`, `10**10**9`.
   - Defaults run inside `compile_policy` when the code is compiled, outside any guard, for example `def decide(obs, mem, *, k=sum(range(10**13)))`. Keyword-only arguments aren't counted in `total_args` (hygiene.py:150), and helper defs can have any defaults.
   - `compile_policy` runs synchronously on the event loop (harness.py:205), so this freezes every chain. Calls made through `to_thread` can't be cancelled either.
   - Fix: run each candidate in a subprocess with a wall-clock limit and an rlimit.

2. **Mutable state persists across episodes, chains and the environment.**
   - Module-scope `Assign` only checks the value, not the target. So `math.pi = 0.0` passes and changes the one real `math` module shared by every thread, chain and the env.
   - Inside `decide`, `math.s = mem` or `math.n += 1` gives state that carries across episodes and turns.
   - Mutable defaults (`*, s=[]`) get around the "no module-level mutable state" rule the same way.
   - Side effect: probe vectors depend on the evaluation that ran before them, so `exact_loop` gives false negatives.

3. **Exception messages leak scores into arms that shouldn't see them.**
   - A policy can do `raise ValueError(mem['rev'])` at tick 119.
   - `str(exc)` from the locked validation rollout then goes into the TURN_PACKET (harness.py:212 → :54). This breaks the E=0/I=0 "no traces, no scores" separation.
   - Fix: report only the exception type name.

4. **`mem_cos_sim_prev` compares against the wrong summary from k=3 on.**
   - k=1: the value is None, and `prev` is set to S1.
   - k=2: it computes sim(S2, S1), which is correct.
   - k=3: it computes sim(S3, **S1**). From then on it is always sim(S_k, S_{k−2}).
   - Fix: compare against `memory_summary` before overwriting it, and remove `prev_memory_summary`.

5. **Uncaught exceptions can kill the whole experiment matrix.**
   - A hex literal longer than about 14k bits parses fine. Then `ast.unparse` raises `ValueError` because it exceeds the 4300-digit int-to-string limit.
   - Very deep nesting can raise `RecursionError`.
   - `sanitize_via_ast` and the skeleton hash have no try around them. `_worker` only catches `QuotaCapReachedError`, so `gather` aborts the matrix.

**P2**

6. **Policy code can still carry notes past each memory wipe.** The 45-line cap limits lines, not characters, so:
   - hex/int constants (about 1.7 KB each),
   - unlimited ≤24-char strings in a list or f-string pieces,
   - bare string statements that aren't the first statement.

   All of these survive in `ACTIVE_POLICY` across wipes. Add a character or token cap, a digit cap on numeric literals, and a limit on how many string constants are allowed.

7. **Invalid turns log `beh_dist_10 = 0.0`.** That looks like "maximal collapse" in averages, so high-temperature arms get biased. Log None/NaN instead. Also, the window covers the last 10 *valid* candidates, not the last 10 turns. This should be documented.

8. **Resuming a run duplicates rows.** `load_completed_chains` reruns partially finished chains from turn 1, appending to the same JSONL. This produces duplicate (arm, seed, turn) rows.

**P3**

9. **`compaction_epoch` is off by one.** It uses `turn // K`, so turns 5, 10, … are labeled with the next epoch even though they were generated under the previous memory. Use `(turn-1)//K`.

10. **The skeleton hash merges different functions.** All names become `VAR` and all attributes become `ATTR`, so `min`/`max` and `math.exp`/`math.log` hash the same. This undercounts `cumulative_unique_asts`.

11. **Telemetry on rejected candidates is confusing.** In I=1+E=1, a rejected candidate's telemetry is shown next to the champion's `ACTIVE_POLICY`, which confounds the next prompt.

12. **`mem_cos_sim` is carried forward on turns without compaction.** Per-turn means weight it 5×. Aggregate only on compaction turns.

13. **Minor information leak.** Format strings like `"{0.__globals__}".format(f)` aren't caught by the dunder check, which only looks at identifiers. This only leaks text representations, not objects.
