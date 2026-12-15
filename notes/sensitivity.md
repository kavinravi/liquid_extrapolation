# Sensitivity grid

Specified while paired replication was in progress, before starting this grid. Treat the entire grid as exploration. A few early register scores were visible. It uses only development conditions and the first four follow-up seeds, 31, 53, 79 and 101. Use the same [replication](replication.md) implementation, metrics, interventions, ID requirements and storage. The [machine-readable grid](../configs/sensitivity.json) is authoritative.

**Question.** Does the relative ordering depend on position bias, the location and number of recurrent blocks, width, optimization or training budget? The purpose is to falsify an architectural explanation that holds only at one setting. Count all variants and failed ID checks. Do not report an individually optimized OOD winner. In particular comparing the best of many configurations against the default baseline is not a fair test.

For each of SwiGLU, GRU, LSTM, CfC, input-conditioned affine, feedback relaxation and gated delta, compare one change at a time against the same seed's base result. Cross every setting with all three original tasks.

| Name | Change | Interpretation |
| --- | --- | --- |
| base | Reuse the four corresponding replication seeds | Three learning rates including the base 0.003 |
| lr1, lr6 | 0.001 or 0.006 peak rate, same cosine multipliers | A fixed equal tuning grid |
| wide | Width 128, same four heads and 512 updates | Extra parameter and compute budget for every arm |
| no_pos | Causal mask, zero relative bias | Position-sensitive baseline diagnostic |
| first | Change the first block only | Recurrent state can influence subsequent attention |
| both | Independent recurrent cells in both blocks | More state, unchanged residual depth |
| long_fit | 1,024 updates, 64 warmup updates | Double training exposure for every arm |

First and both reuse the unmodified SwiGLU base, since moving SwiGLU between two identical SwiGLU blocks changes nothing. Do not count those duplicates in uncertainty estimates. All other runs use distinct optimization settings or architectures. Multiplying four seeds, three tasks and 47 new cases gives **564 fits**. A doubled training stream differs from the shorter one in total examples and in schedule. A shared seed need not imply an identical prefix when the generator changes total tensor shape. Validation and development batches remain paired.

Summarize per-setting means and paired differences. For a tuning sensitivity estimate, choose a learning rate within each task and arm by the *other three seeds'* mean ID error, with mean ID cross-entropy as register tiebreaker when available, then proximity to 0.003. Score that rate only on the omitted seed. This cross-fit estimate uses overlapping training folds. It is descriptive. Keep the independent 8-seed fixed-setting comparison primary. A timing comparison may use twice the updates of a faster model if recorded train times are close. Ratios outside 0.8–1.25 must be labeled unequal.

**Budget.** At most four GPU-hours in aggregate for this stage. Check the estimated cost from the replication before launch. One worker per idle device. Stop on resource contention or numerical failure, preserve all errors, and investigate before resuming. No H1 or H2 draws. No continuous monitoring jobs after the experiment.
