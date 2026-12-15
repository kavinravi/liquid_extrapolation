# A feedback comparison with identifiable variation in the input duration

14 December 2026 UTC. The [variable-duration pilot](cadence_pilot.md) had one seed and all 64 fits passed ID. Its fourfold RMSE on the cubic law was .01623 with ordinary hybrid feedback, .02713 with ordinary hybrid diagonal dynamics and .01280 with feedback and a fixed input projection. Local hinge improved over local diagonal on the cubic and absolute plants and gave .00234 on the asymmetric plant. The quadratic feedback model did poorly on the two symmetric nonlinear laws. Some of these observations inform this study. The serial and saturating systems have only been used in correctness checks.

Retain all 16 pilot models and the six tasks in the pilot description. Use 16 new training draws, 128 evaluation examples per random condition, and case seed 976103. Use the same training version as in the larger single-duration study with width 32, 768 optimizer updates, 48 warmup steps and 32 examples per batch. Measurement times are now independent and continuous in training. A fixed embedding is trained that way from initialization. The timing intervention from the previous experiment at a single cadence no longer preserves the training objective. No fitted parameters or examples are carried over.

See the [configuration](../configs/cadence_replication.json). To balance the four devices, draw 16 integers without replacement from 12101 through 12600 with NumPy default_rng(976099). Take the first draw giving between two and six task-seed groups per law per worker and exactly 24 total groups per worker under the existing hash assignment. This was draw 2,117. This gives 1,536 fits on 905,969,664 training tokens. Use the same storage, independent replay and device guards as in the [other studies](sweep_protocol.md), with a maximum of 115 minutes per worker subject to the remaining budget. Interruption or a retried arm blocks a positive claim for that pair.

## Tests

At each law compare the full path over 96 fresh commands of duration 1/32, holding the horizon at the training expectation of three. Use 48 commands of duration 1/16 for the mild check. Benefit is control minus candidate RMSE. The following 20 comparisons on each of six laws share one 120-test Holm correction.

| Candidate | Controls | Tests per law |
| --- | --- | ---: |
| Fixed diagonal and fixed feedback | The same hybrid with an ordinary duration input | 2 |
| Hybrid feedback | Hybrid diagonal | 1 |
| Fixed feedback | Fixed diagonal, paired, Riccati, hinge and the original token SwiGLU, GRU and liquid | 7 |
| Fixed hinge | Fixed diagonal and Riccati | 2 |
| Local feedback | Local diagonal, paired, reflection, Riccati and hinge | 5 |
| Local hinge | Local diagonal, Riccati and paired | 3 |

Use the same two-sided exact sign randomization, paired Student intervals, ineligible-pair handling and joint decision rule as the [single-cadence study](exposure_replication.md). Require all 16 pairs ID-qualified, one attempt per fit, adjusted p below .05, positive lower 95% bound, no reversal on the mild condition, mean absolute gain of at least .001 and at least 10% reduction. Require the full family. The evaluation histories are fixed across seeds. These tests condition on the sampled cases. Only the first four laws were used to guide development. Interpret success on the last two separately. The standard harness comparisons to GRU are descriptive.

Diagnostic outcomes include original-scale ID error, slow and fast response with the same commands, variable-duration extensions, held reaggregation, sustained commands, order effects, throughput, cost and [conditional tracer behavior](../scripts/exposure_scores.py). Subdivision drift of the local models should be less than .00001. The local diagonal has a commuting transition, so the contrast should also be below that level. Preserve all outputs and check the pairing by input tensors. Several models can learn effects of time via attention or use an arbitrary observation map after a cell, so these are tests of the complete estimator. An improvement of one relaxation shape on a law close to it cannot establish a general benefit from nonlinearity.
