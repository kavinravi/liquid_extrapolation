# Which short training rule transfers across new observation functions?

15 December 2026 UTC. Freeze the [random observation family and 24 architectures](surface_family.md) on seeds 36001 through 36096 inclusive, one new law and fit seed per pair block. None of these data have been used for design. Seed 35999 was used for development. In that pilot at power .4606 the lower, midpoint and upper anchored scalar models fitted .7236, .4903 and .2761 respectively, with Weak RMSE .2143, .0443 and .1569. The faster midpoint gave .0326 and direct joint estimation gave .0109. The optimal anchor may depend on the score family, optimizer and dynamics. This experiment uses new random draws under a chosen generating distribution. Changing the law, training bank and initial seed together precludes assigning all variation to one factor.

## Comparisons

Use the [same harness settings](../configs/surface_replication.json) on every draw with 768 updates of 32 histories of length 16. Train solely on sign loss. Use the [six statistical methods](signed_reference.md) as extra controls, including their additional assumptions and different training algorithms. Fit to the same inputs and all 393,216 sign labels per draw. Retain all sign histories and scores. Use terminal posterior RMSE on Weak (256 readings over one unit) as the primary endpoint and Mild (64) for a direction guard. In addition compare each Weak gain minus its ID counterpart (16). The analytic RMS construction controls evidence normalization across the two training spacings. This may help some optimizers. There is no theorem that it must help.

Test these directed contrasts, candidate first.

| Candidate | Comparators | Count |
| --- | --- | ---: |
| Pivot | Scalar, High, Fixed, Pivot Linear, Pivot Learn, Thirds, RMS, MLP Pivot, late Feedback | 9 |
| Fast Pivot | Pivot, Scalar, Fast RMS, Fixed | 4 |
| RMS | Scalar, High, Thirds, RMS Linear, RMS Learn, Fixed | 6 |
| Fast RMS | RMS, Scalar | 2 |
| MLP Pivot | MLP, MLP RMS, MLP Linear, MLP Fixed | 4 |
| MLP RMS | MLP | 1 |
| Late Feedback | Late liquid, late GRU, early Feedback | 3 |
| Late liquid | Late GRU | 1 |
| Early Feedback | Liquid, GRU, SwiGLU | 3 |
| Liquid | GRU, SwiGLU | 2 |
| Joint | All 24 neural models, Half, Weighted | 26 |
| Weighted | Plug-in, Corrected, Local Half | 3 |

For each of 64 comparisons and both endpoints use an exact two-sided binomial sign test, conditioning on the number of nonties, across the 96 independent draws. The null is equal chances of winning and losing. These tests need no symmetry of the gain magnitude. Also report the mean paired improvement in RMSE, marginal 95% Student interval, wins and ties. The intervals estimate the mean, which is distinct from the sign-test hypothesis. If either member of any pair fails the ID test or has a retry give the comparison adjusted input probability one. Report all outcomes even in that case. Make one Holm correction across 128 tests. For a positive result require adjusted probability below .05, majority wins, positive lower mean endpoint, gain of at least .01 and at least 10% of mean control RMSE, and nonnegative mean gain at Mild. To count a larger-than-ID result also require adjusted probability below .05, majority wins, positive lower interval bound and gain of at least .01 on the difference. Keep sign loss and all other grids descriptive. The usual harness comparisons to SwiGLU are secondary to these tests.

Report parameter error and prediction error separately, retaining all first attempts, all generated uniforms, state dictionaries, prediction vectors and paired checks. Rate and exponent errors are directly comparable for scalar models. Late models can also use the spacing from context. Fix the seed list regardless of qualification. With a missing first fit, keep its record and withhold claims requiring a complete comparison.

## Execution

Use the two-worker CPU allocation from the signed panel. The school SSH process has closed. Hide all GPUs. Use the harness hash on the task and seed, giving 47 and 49 paired blocks, with at most 85 minutes for each single-thread, low-priority worker. Use a further 55 minutes for the report and replay and 45 for regeneration and controls. The pilot took 69 seconds including replay. Allow 18 GiB of local artifacts. Additional studies of hidden curvature or longer grids require their own predeclared conditions and do not change this panel.
