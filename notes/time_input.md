# Did the Transformer learn both time steps?

Development diagnostic, 14 December 2026 UTC, after seeing the [paired oscillator results](sweeps.md) and the first [signed map fits](transport.md). The fast oscillator's ID error around 0.13 passed the relative threshold. It was considerably higher than on the slow oscillator. A raw timestamp difference of only 0.015625 in the input is a possible confound.

## Encoding

Take five Transformer arms from [the varied-cohort study](../configs/alias_varied.json). Change **only** the final feature given to the initial linear embedding from $\Delta$ to $(\Delta/0.25-1)/(1/32)$. Keep raw time everywhere else, including any explicit gate and residual head. The feature becomes $-1$ or $+1$ during training. It is unbounded at test and equals 16 at the primary shift. We know these units from the two design times alone. Use the [same data, initial parameters and optimizer](../configs/time_input.json). Reuse every original fit for the unscaled arm. Build both from their original seed and compare the complete ordered parameter lists before optimization.

## Project the learned function onto four affine maps

Separate a network's ability to learn both on-grid responses from its ability to execute them off the training grid. For each model and fit, pass the first 2,048 training sequences through the frozen network in evaluation mode with the usual teacher input, in batches of 128. Use the network outputs as targets to fit one affine map of previous state and drive for each of the four combinations of time and mode. Retain these predictions and maps. Use only the training **inputs** and fitted network. These inputs themselves include a historical measured state. Supply no explicit response targets, ID examples, or generator information to this operation. The [signed order](transport.md) then gives an update on each held command at the three test times. No Transformer or true intermediate observation is used in this rollout. This is a separate fitted predictor that assumes a Markov state, two command modes and a suitable affine approximation. Also fit least squares using the true targets on the identical 2,048 sequences. This is a stronger control for the ceiling on affine tasks.

Verify that the projected predictor qualifies on the original ID one-step and free-rollout gates. Compute per-seed paired joint errors on the [three common shifts](aliasing.md). Include fresh direct and projected outputs for the standardized fit and all projections of the old raw-time fit. Report the RMS discrepancy at the two training times between a network and its projection. For any singular or nonfinite rollout retain the failure and preclude a positive conclusion. A successful projection cannot establish that the neural predictor would execute the same rule on its own.

## Decisions

Use separate families of five tests, one paired comparison per architecture in each. Report unadjusted paired 95% Student intervals over twelve seeds, exact two-sided sign flips, and Holm correction within each family. No reuse of the original ten-model family.

1. Does scaling improve ID free-rollout RMSE on the fast oscillator? Require at least a 10% reduction, both ID qualified in every pair, positive lower bound and corrected p below 0.05.
2. Does the scaled Transformer by itself beat the common-prediction lower bound from the regular-cohort experiment? Use the original 10% criterion on joint RMSE at 1.5, no mean reversal at 1.125, both worlds qualified in every pair, a positive lower bound and corrected p below 0.05.
3. Use the same criterion on the projection of the scaled Transformer. Require both original and projected ID qualification.
4. Does scaling improve the projected joint error over the projection of the raw-time model? Same decision rule as family 2 with the raw projection as the comparator, requiring ID qualification for all four versions on both worlds.

Report the two-step positive composition at doubled time separately. Each model's own directly evaluated error on 1.5 and both one-step scores are diagnostic. These are post-hoc mechanism tests on a known case set. No claim about new physical laws follows.
