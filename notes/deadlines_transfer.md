# Can two histories agree at a short deadline and reverse at a longer one?

16 December 2026 UTC · [Generator and scores](../scripts/deadlines.py) · [Trained networks](../scripts/deadlines_transfer.py) · [Fitted filters](../scripts/deadlines_controls.py) · [Decisions](../scripts/deadlines_contrasts.py) · [Tests](../tests/test_deadlines.py)

**Status.** Mechanistic follow-up on the new [three-stage law](response_rule.md). Developed the matching argument and verified an independent implementation of the histories before reading the [earlier experiment's results](history_transfer.md). The scoring details below came afterwards. The first group of three-stage models has finished training and is being replayed. We know the [choices made by the response selector](../results/sweeps/response_predictions.csv). No forecast scores from either three-stage training group or from the new histories have been examined. The question and data are independent of the [two-input commissioning test](crossover_transfer.md). In this experiment the candidates are two items with different past commands, driven by identical future commands on the same physical system.

## Problem

Which of two items will give the higher reading after the next hold? A short wait gives one answer. A longer wait can reverse that answer because of latent motion. For each problem construct two pairs that agree on all present readings, future commands, future times and **both true short-horizon readings**. In one pair the higher item switches between the deadlines. In the other the order is stable through both deadlines. Use a random common orientation. Both versions therefore have the same short answer and opposite long answers. Only past commands and their effects can distinguish them. No architecture is told which problem it is in.

At the long deadline even a rule with both exact short outcomes but no further history must be wrong on half of the comparisons, averaged over the two pairs. Conditional on these common inputs, any deterministic guess is right once and wrong once, and randomization cannot improve the expectation. The test asks a stricter question than whether a model predicts the average response level. A small error in absolute level may still reverse a ranking. The task is constructed to resolve sign, without observation noise. Report the sizes of the effects.

## Exact construction

Use the trained weights for Third, Average and Difference in the [first](../configs/chain_a.json) and [second](../configs/chain_b.json) cohorts. Include all 8 Transformers and all 32 training draws. Draw 128 problems at each seed using stream [477315, seed]. The three-stage chain is linear. Write $v=(x,y,z)$ for its state, $N$ for the matrix with ones on the first subdiagonal and zeros elsewhere, and $C$ for the measurement row. Under the same future command the output difference due to the initial state difference $\Delta$ is

$$
 e^{-kt}\left[d_0+kt d_1+\tfrac12(kt)^2d_2\right],\qquad d_i=C N^i\Delta .
$$

Reversing the columns of the matrix with rows $C,CN,CN^2$ gives a triangular matrix with nonzero diagonal, since the last entry of $C$ is nonzero in each condition. Thus we can solve for the initial state difference. Choose a short deadline $h$ uniformly in [.2,.3] and a long deadline $T$ uniformly in [.56,.64]. The two crossing times are $c$ uniform in [.392,.485] for Reversing and [.91,1.3] for Stable. For each crossing set

$$
 (d_0,d_1,d_2)=\frac{(0,-kc/2,1)}{c-h}.
$$

Up to a common scale and random sign, the output difference is proportional to $e^{-kt}t(t-c)/(c-h)$. At the start it is zero. At $h$ it is independent of $c$. At $T$ it has opposite signs in the two cases. Both pairs also share the same mean state and therefore the same individual readings at $h$. This argument relies on linearity for the common command.

Generate eight times uniformly in [.175,.325]. The linear map from commands to terminal state has eight columns, calculated using each unit impulse. For each required state perturbation take the minimum-norm command perturbation from the pseudoinverse. Use either all eight inputs (tail 0, primary) or the first seven (tail 1), leaving the last unchanged. Verify the achieved state. Multiply both perturbations by a common factor so the largest absolute perturbation is .84. Center each command uniformly in the remaining symmetric feasible interval, using the larger required perturbation across the two cases. Apply opposite perturbations around the same center, in the common random orientation. The actual state difference is twice the scaled perturbation. Use a new uniform future command on [−1,1]. Share the initial sensor reading exactly after checking numerical agreement. The candidate histories have training-range commands and times. Their deliberate correlations change the history distribution. This test cannot by itself establish the frequency of reversals in routine use.

Design checks used 4,000 rate draws under stream 3253584 and separate seed 910324. The primary median long differences ranged from .011 to .050 across channels and pair types. Sharing the final command reduced these, sometimes below .003. A two-command common ending led to smaller effects still and is omitted. The generator checks the analytic differences. Independent tests reconstruct both outcomes by superposition of step responses.

## Prediction and tests

Supply the eight true end readings in both cases. Make a one-step forecast at $h$, another at $T$, then forecast $T$ with two equal updates. In the last case insert only the model's own predicted intermediate reading, keep the command constant and give each half its actual duration. Do not fit or adapt the networks. Score the same [linear and quadratic filters](../scripts/response_filters.py) as the scheduling controls. Fit on all 24,576 original training examples per task and draw and check each training bank digest against its frozen neural records. Both filters must be invariant to subdivision up to $10^{-10}$. No ranking labels enter training.

Count a wrong sign as 1, tie as 1/2, correct as 0. Report mean error on reversing cases, stable cases and their balanced average. Also report the probability of at least one mistake across a problem's two pairs, using independent fair coins for ties. Regret is the missed difference in sensor units. Report forecast RMSE, root mean squared error of the difference divided by the root mean squared true difference, and mean absolute true difference. The difference ratio is 1 for a predictor that always ties. Compute statistics over 32 per-draw means. Dependence within draws does not add independent units.

* For all ten methods and all three grids, compare the four error proportions to .5 and the difference ratio to 1. For the two subgroup error rates and probability of any mistake, .5 serves as a competence threshold only.
* For all ten methods compare one long update with two halves on all seven losses. For the 45 unordered pairs of methods compare all seven losses on short, long, long minus short and equal halves. The single correction family has $6(10\cdot3\cdot5+10\cdot7+45\cdot4\cdot7)=8880$ tests.
* Require every involved neural model to clear its original ordinary check in all 32 draws. Fitted numerical references enter every comparison. Use the two-sided exact sign test omitting ties, Holm correction at .05, strict majority of the 32 consistent with the signed mean and unadjusted paired 95% Student interval on the same side. Require at least .05 absolute change on probabilities, .1 on the difference ratio, .0005 on regret or .001 on RMSE. On non-probability measurements also require 10% of the absolute worse mean.
* **Primary capability.** On Third with no shared ending, can the timed feedback model or two-stage in both blocks correctly rank the two alternatives at short and long deadlines? For a given method, require a short balanced error passing against .5 and all four long error proportions passing against .5. Apply the same criterion to every other method and the other two channels. To claim an extrapolation advantage over SwiGLU also require smaller long balanced error and a smaller increase from short. To claim reliance on the specific cell require the same results against timed GRU and timed affine. Compare single calls and equal halves separately. The matched query does not identify unrelated information a learned model could exploit in these histories.

## Records

Run one ML2 CPU thread at low priority with CUDA hidden for at most 30 minutes per pass per cohort, two passes. Keep all inputs, predictions including intermediate readings, scores, hashes and timings. Limit scratch to 2 GiB and archives to 1 GiB. Use one local CPU thread for controls, 15 minutes per pass and 2 GiB. Verify both passes exactly. Keep both matched-deadline cohorts blind until both source cohorts, both probes and controls are verified. Rebuild tables using the compact exports.

~~~sh
python -m scripts.deadlines_transfer sweeps/chain_a sweeps/deadlines_a --record
python -m scripts.deadlines_transfer sweeps/chain_a sweeps/deadlines_a
python -m scripts.deadlines_transfer sweeps/chain_b sweeps/deadlines_b --record
python -m scripts.deadlines_transfer sweeps/chain_b sweeps/deadlines_b
python -m scripts.deadlines_controls --record
python -m scripts.deadlines_controls
python -m scripts.deadlines_contrasts
~~~
