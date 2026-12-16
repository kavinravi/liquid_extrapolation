# Prespecified projections of the 32-system velocity models

16 December 2026 UTC. [Projection argument and design](impact_reduction_pilot.md) · [Data and training](impact_replication.md) · [Extraction](../scripts/impact_reduction.py)

System 60091 gave Strong IID Live Liquid RMSE .6515 at 16 commands. Mean gave .6361, Block .4218, Circle .2588 and Unit .1783. Variation across contexts accounted for 6.3% of the local velocity error. The Live table gave .4211 before projection and .1295 after Unit. The worst arithmetic discrepancy was below $2\times10^{-10}$. All scores and forecasts replayed.

Apply the same procedure on the same 32 systems and **independent** paired test inputs after the parent study. This protocol follows part of the parent training. It uses no results from the new 32-system projections. It tests hypotheses about the learned coefficients. It is separate from the parent study's comparisons. Neither projection nor calibration choices are fitted on new observations.

## Paired decisions

For each amplitude, training design and test amplitude compare the following reductions, listing the candidate first.

* On each of four Live networks compare Mean with Native, First and Last. Compare Block with Mean, Circle with Block, Unit with Circle, Unit with Native and Unit with Mean. Also compare Unit with the Live table's Unit, and with Tied.
* On the Live table compare Block with Native, Circle with Block, Unit with Circle, Unit with Native and Unit with Tied.

This gives 45 pairs in each of 12 panels. For each pair test RMSE at lengths 4, 16 and 32 and the response at 16. The primary comparison is Unit versus Mean for Strong IID Live Liquid at length 16 with Strong test amplitudes. Use one Holm adjustment over all 2,160 tests.

Both parents must complete on the first attempt and meet both original short gates on all 32 draws. Require both predictions, including the reduced one, to meet both gates on the fresh four-step test at training amplitude on all 32 draws to qualify for a transfer decision. This extra check does not gate the four-step comparison at the training amplitude. Use the original paired decision rules, with RMSE threshold .001 and 10% of the higher mean, response threshold .01 and both effect directions treated equally. Report all scores and diagnostic failures. Count wrong inferred axes, check the projection identity, and measure mean local squared error before projection, after Mean and the fraction removed. Interpret the structural constraints as stronger priors.

The pilot took 40 seconds including replay and about 305 MiB privately. Use four low-priority single-thread workers up to 20 minutes each including replay. Allow 12 GiB private storage and five minutes for hash verification. No GPU.
