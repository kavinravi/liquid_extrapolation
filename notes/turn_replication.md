# Two reasons a scalar record can miss motion

15 December 2026 UTC. Replicate the [four training designs](turn_pilot.md) and [training-only recovery](turn_reference.md). Keep the excluded development draw 46991 separate. On that draw the diagnosed floor fell to zero only with both interventions. The regression achieved roughly $1.3\times10^{-8}$ Short RMSE in that setting, whereas the learned small models and larger sublayers remained well above it. The proposed invariant sublayer showed no clear incremental advantage over its static version. These observations motivate testing all models across independent draws, including checks against ID.

## Population and measurements

Use draws 47001 through 47024 inclusive. Retain every setting, including the paired timing and command uniforms, 192 evaluation histories, 384 updates with batch size 32 and the 20 architectures, unchanged. Use the same optimization seed for all arms of a draw. The calibration control is deterministic given its training bank. It estimates each point using the same 12,288 histories, with knowledge of the command equations and possible branches. It uses neither binary sign as input. Keep both references using true coefficients separate from all tests.

The independent unit is the **draw**, including the motion coefficients, initial conditions and optimizer seed. Test within each law separately. For each combination of order, timing and model within a draw, take the equally weighted mean of **squared** forecast errors over four worlds, 192 histories and all output tokens, then its square root. Never treat the four worlds as independent replicates. The primary endpoint is Short. The ID condition follows the training design, so use the Short benefit minus the ID benefit only for comparing two methods on the same design. Keep all other outcomes descriptive, including error at the last reading, repeated and permuted trajectories, and subdivision. Report the four-way decomposition of squared error into conditional variance and error against the conditional mean. The floor only covers the four signs at fixed common parameters.

Recheck all banks by regeneration. The same training records must lead to identical fitted weights, predictions and regression estimates in each indistinguishable group. Confirm all model predictions by same-device replay and repeat the calibration and scoring computations exactly apart from timing. Include failures and all ID outcomes. Require every fit in a paired draw to pass the ID check below half the zero-prediction error in **all four** worlds on the first attempt. No conditioning on a subset of favorable draws.

## Tests

Use 38 unordered method pairs within each of 12 conditions.

* Axis against each other large model including standalone GRU (11 pairs). Add the three pairs among Axis Static, Axis Phase and Axis Rate. Add Liquid against SwiGLU and GRU, and CfC against GRU.
* Both against each of the other seven small fitted models and against Regression, Axis, SwiGLU, GRU, Liquid and CfC (13 pairs). Add the three pairs among Linear, Phase and Rate.
* Regression against Local, Linear, Axis, Liquid and GRU (5 pairs).

Compare the two orders holding each timing fixed and the two timings holding each order fixed. Also compare Shown Stagger against Hidden Grid. These five design comparisons use the same Short test cases, for each of 21 feasible estimators and three laws. Thus 456 Short differences, 456 differences in excess of improvements on ID, and 315 design differences give one family of 1,227 two-sided tests. Exclude the two perfect-knowledge references from this family.

Use control minus candidate for the signed improvement, with the first named method or the design with more information as candidate. For unordered triples use Phase versus Static, Rate versus Static, Phase versus Rate, with Linear as the small model's static control. Test equality of sign probabilities among nonties by exact two-sided binomial probability. Use probability one for all ties and for multiplicity adjustment if any contributing draw fails qualification. Adjust all 1,227 together by Holm. Call a direction only for adjusted probability at most .05, all 24 draws qualified, a majority of 24 in that direction, a marginal paired 95% Student interval strictly on that side of zero, and at least .001 mean improvement and 10% of the larger mean. Require a same-direction decision on Short for any claim of additional benefit beyond ID, using the same requirements except the relative threshold for that second test. The intervals are descriptive. Statistical evidence for a design change does not by itself identify a mechanism.

## Resources

Run the full 23,040 fits, including duplicates as a control. Hash assignment over eight shards gives 2,820, 2,760, 2,620, 2,820, 2,900, 3,480, 2,860 and 2,780 respectively. At most four simultaneous low-priority single-thread CPU training workers for this study, up to 85 minutes each. Reserve 90 minutes afterward for reporting and exact prediction replay and 60 for calibration and verification. Allow 20 GiB of private storage for the harness and another 10 for the references. Disable all GPUs. Keep all traces and interruptions. Resume only under the same manifest.
