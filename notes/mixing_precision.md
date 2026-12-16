# Can a short batch-size check detect long-horizon differences?

15 December 2026. Descriptive diagnostic specified after multiple Strong Field runs failed the double-precision probe. Original [qualification rules](mixing_replication.md) stay in force. No fits are replaced.

Recompute the learned Field path using the exact saved weights in **every** Mild and Strong draw (59101–59132), including failures. Take all 256 test starts through 96 commands each. Compare one row at a time with batches of 128 in float32 and float64. Compare both with an independent implementation of the same learned two-layer map in extended precision. Benchmark the reference on the paths with greatest disagreement against an arbitrary precision calculation. The reference describes the fitted map and can itself be far from the true process.

For each query length compare the RMSE to truth, paired differences in predictions, and the fraction exceeding the original shape tolerances. Recompute the exact same 128-at-a-time predictions as the harness. Include the inferred initial sensitivity along each path and the first command at which the two evaluations differ, so that early network rounding can be distinguished from later amplification. Log all trajectories. The observed errors can change with math libraries, batch shapes and hardware.

On 59085 (arbitrary network), a 96-step single-row calculation extrapolated to all 256 starts took .81 seconds per precision on one CPU thread. Allow two low-priority workers at most 15 minutes per worker, including replay. Allow 1 GiB private storage. No training or GPU.
