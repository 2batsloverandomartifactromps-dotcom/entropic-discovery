## Verdict

I found one real leak. It's in `noisy_2ep_ratchet`, when the candidate code is invalid. The other three arms behave as intended.

**P1: `noisy_2ep_ratchet` shows the 32-episode best score on invalid turns** (`harness.py:52-56`)
On the invalid path, `noisy_2ep_ratchet` is grouped with `elitist_scalar`, so the packet prints `Best Score So Far: {best_profit_so_far:,.2f}`. That number is the full 32-episode score. This arm is meant to show only 2-episode mini-batch scores, so any invalid proposal leaks the hidden scalar. The fix is to give `noisy_2ep_ratchet` its own branch, for example `"Noisy 2-Episode Mini-Batch Verifier: INVALID | Ratchet: REJECTED"`.

**P2: `best_profit_so_far` means "best ever tried", which skews `noisy_2ep_ratchet`** (`harness.py:294`, `:307`)
`best_profit_so_far` takes the max over every valid candidate's 32-episode score, including rejected ones. For `elitist_scalar` and `binary_1bit_ratchet` this changes nothing: with tolerance 0, a rejected candidate is always below the champion. In `noisy_2ep_ratchet`, though, a candidate can lose the 2-episode comparison while scoring higher on all 32 episodes. Its score then raises `best_profit_so_far` and `best_fitness_pct` even though the active policy never had it. Cross-arm "best" comparisons will flatter this arm, so use `active_*` for it or log a separate champion-best value.

## Arm by arm

- **`noisy_2ep_ratchet`, valid turns:** the packet shows only the mini-batch scores and delta, with the same two episodes for candidate and champion. `next_active_profit = cand_profit` (32-episode) is kept internal for logging, which is fine. The opening packet is also fine.
- **`binary_1bit_ratchet`:** it decides using the 32-episode score but reveals only 1 bit, as designed. With tolerance 0, `best_profit_so_far` always equals the champion's score, so the comparison is correct. The invalid-turn and opening packets show no numbers.
- **`score_only_no_ratchet`:** it shows the 32-episode scores on purpose. Every valid proposal replaces the active policy, and `Best Score Visited` is correct. On invalid turns it shows the active policy's score, which this arm is allowed to see.
- **`placebo_entropy`:** it uses the `elitist_scalar` packet, so showing the scalar is intended. Whether the telemetry is really cut off from the candidate depends on how `env.format_telemetry_slice_from_episode` treats `sampling_mode="placebo_shuffled"`. The harness still passes it `candidate_fn` (and `init_fn` on the first turn). I didn't read `envs.py`, so that part is unverified.
