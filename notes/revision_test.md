# A terminal query without the number of changes

15 December 2026 UTC. Defined after the [streaming simulation](hidden_test.md). Its 16,384-reading Likelihood errors under four unknown segments were .00293 on Single, .0150 on Twist and .0181 on Poly. The corresponding recomputed within-segment errors with known change locations were .000100, .000967 and .00123. These are development results. Test the [new selection rule](revision.md) on fresh histories.

## Conditions

Reuse the five sensor laws, fair signed gain, sign decay, coupling, unknown transformations and paired conditions in [the hidden-change design](hidden_test.md#data). Use NumPy default_rng([31700, seed, n]) as there, with fresh seeds 31901 through 31916. Use $n=64,256,1024,4096,16384$ and $J=1,2,4,16,n/4$ dropping duplicates. Draw 32 paths per seed. Select the model for each terminal history **without** passing it the actual number or positions of changes, gain signs or signal-law identity.

## Procedures

For each sensor channel alternate odd and even indices in two lists. Fit each of the following on each list independently. Break ties in the order below. Return $r/(m+1)$ as estimated cumulative probability at one-based rank $r$ within a reconstructed segment of length $m$.

1. Rank the entire list.
2. Use one split found as in [the two-stage calculation](revision.md#a-fast-candidate-for-one-unknown-change).
3. Use the forward Likelihood tree with the same weights and smoothing as before.
4. Recursively split by the two-stage contrast if it is greater than 1.25, 1.75 or 2.5 (three candidates). Bound the depth by twice the ceiling of the base-two log length.
5. Use the arithmetic average of forward and time-reversed Likelihood coordinates.
6. Use rank probability within a symmetric window of radius 32, then 512, clipped at the two ends (two candidates).

Use each list's partner comparisons as in the proof. Compare selecting among the first three with selecting among all nine. Include the plain unweighted mean of all nine and each individual candidate. Retain every selection, selection loss and reconstructed coordinate. Also sample **one** random assignment inside each adjacent pair with NumPy default_rng([31800, seed, n]) and the same bit for each channel in a history. Use the same assignments across segment counts. Compare the expanded selector on it and the average of its reconstructed coordinates with those of the expanded alternating selector. For the latter use the coordinate average before applying the nonlinear sensor law.

As references include canonical, zero, full-list Likelihood, pooled rank midpoints and ranks with known changes as in the streaming test. Add a revisable comparison using the same candidate choices made on one half to rebuild **on the whole record**. If the two halves choose different procedures, average the two full-record coordinates. This refitting heuristic may use the observations that informed selection. It has no bound from the selection argument. Include no label, gain, error or simulation parameter in deciding what to refit.

## Output

Use mean squared difference from the ideal posterior and sign loss as before. Save these alongside coordinate squared error, raw records, selected candidate indices, all prediction and coordinate arrays, cuts, shifts and training-free inputs. Preserve hashes. For each law, length and number of changes give paired marginal 95% Student intervals over seeds for each control minus the expanded alternating selector, and separately for the refitting heuristic and assignment average versus full-list Likelihood. Report the aggregate count, including short histories, stationary inputs, rapid changes and any reversals. The panel is diagnostic with no adjusted significance claim. Do not tune the cutoff on these test scores.

Use a low-priority single-thread CPU process for no more than 90 minutes, with GPUs disabled and up to 50 GiB of private records. Use a disposable seed outside the study for code checks and a cost measurement. The calculation is for terminal questions. It does not give earlier predictions from the same calibration pass.
