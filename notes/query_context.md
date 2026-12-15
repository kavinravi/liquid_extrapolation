# Does a calibration probe need the model's history?

Post-hoc investigation, 14 December 2026 UTC. The [earlier probes](queries.md) varied the number of observations, the state distribution and the history at the same time. They found low error for a fit to 768 self-generated transitions, and much larger errors with 16 or 24 basis evaluations. Fix the same five standardized Transformers, two laws, 12 fitting seeds, synthetic commands, and evaluation bank throughout. No retraining. This experiment uses no true state or label to fit the maps.

The reference **self** uses 32 independent trajectories with 24 steps of feedback. Compare four alternatives, each fitting the same four maps to 768 transitions.

* **Reset** takes exactly the same 768 input vectors, asking for a fresh one-token prediction for each. This isolates the change in context at the same states. Producing those states still requires the original 768 predictions.
* **Shuffle** reorders all input vectors with one fixed permutation (seed 171311) before querying 32 sequences of length 24. This retains each complete input vector and exposes it to unrelated context. This also requires the original predictions.
* **Fresh** generates 32 feedback paths with the original commands but starts a new context at each transition. It only needs 768 one-token evaluations.
* **Uniform** uses the same commands and 768 one-token evaluations at independent state coordinates uniform on [−1,1] (seed 171313). These probes can leave the observed state distribution.

For the same synthetic command tape, also fit prefixes of 1, 2, 4, 8 and 16 complete reference trajectories. This is descriptive. The first trajectory has at least five examples in each of the four cells. A subset of a batch represents query count, not a latency measurement.

Use the [paired two-law RMSE](aliasing.md) at 1.5. In each of twenty comparisons (five sources by four alternatives), test whether **self** has lower error, with two-sided sign flips and Holm adjustment across all twenty. Require every source and both projections qualified on ID for every pair, positive lower bound of the individual paired 95% interval, adjusted p below 0.05, mean improvement of at least 10% and no mean reversal at 1.125. Save every tape, network output, fitted map, free prediction and seed-level score. Source-tape integrity and sufficient rank are required. The experiment can establish an advantage under these probe distributions. It cannot certify a unique explanation for the effect.
