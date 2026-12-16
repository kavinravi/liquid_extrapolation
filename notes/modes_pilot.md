# Can three holds teach a model to schedule 32?

16 December 2026 UTC · [Calibration theorem](return_basis.md) · [Decision and minimax value](return_orders.md) · [Configuration](../configs/modes_pilot.json) · [Data and models](../switchpaths/__init__.py) · [CPU checks](../tests/test_switchpaths.py)

This is an exploratory experiment on the two simulated instruments from the theorem. We know the example, optimal policy and error bounds. We will supply no long labels or component parameters to any trained predictor. Each model first forecasts two labeled instruments. We then use those forecasts in a common planning procedure. There are two questions.

1. Can we forecast a long held step on both instruments despite many more changes of mode than occur during training?
2. Can the same fitted weights select an order with **less than .0070997 worst regret**, over every mixture and permitted reading error? This is below the minimax loss with any number of one-switch calibration experiments, even allowing a controller to know both instruments exactly. It is above the optimal attainable value of about .003996 with two switches.

## Fixed training and queries

Each episode starts from rest and uses level +1 throughout. The observations are both reference readings after each of three intervals. The three durations are sampled independently from .025 through .325 at spacing .05. Thus individual test durations of .05 lie inside the range and between training values. Training traces never exceed .975 total time.

* **Once** draws uniformly from the six mode words with at most one switch. At every position on all training paths, the two readings coincide. Remove their floating-point difference below $10^{-14}$.
* **Return** draws uniformly from all eight words. The reference data are clean.
* **Noisy** repeats Return with the same training inputs. Draw independent errors uniformly from [−.005,.005] for each instrument, complete word, time triple and position. Preserve these same six errors every time that test recurs during optimization. This condition has at most 2,744 distinct training experiments.

Regress the mean of the two readings and 24 times their difference, so a small contrast affects the loss. Score the original readings after reversing this transformation. The per-example MSE in the harness uses the scaled training coordinates. The aggregate metrics are in sensor units. Keep all predictions and weights.

Evaluate on a clean sample from the input design, all eight modes with off-grid durations, and 256 balanced orders at lengths 16 and 32 with duration .05 throughout. The 16-step result checks new switching at familiar total time. Length 32 combines the pattern change with time 1.6. Record both fully alternating sequences separately. Record the responses to 010 and 101 at .325 each. For the 289 table entries in the planning procedure, present $0^i 1^j 0^{32-i-j}$ using either 32 intervals or three merged durations (possibly zero). These two representations have identical physical endpoints. Use case seed 157001 for every fit.

Compare trajectory RMSE, final RMSE, contrast RMSE at the final step and largest pointwise error. The main forecast comparison is the trajectory RMSE on balanced length 32. The ID gate uses half the error of predicting zero. It applies before interpreting the decision results.

## Architecture and budgets

Twenty models reuse the [short-trace forecasters](probe_pilot.md) with a two-channel output. With a steady-state constraint, the mean converges to one and the contrast to zero. We include the ordinary, GRU, affine and state-dependent variants, standalone cells, the power GRU, two-stage model and the variants that incorporate durations in attention.

Four more models use that same interval Transformer with SwiGLU, Affine, Warp or Lag in the feedforward positions. Their **return head** averages features over both labelings of the operating mode. It uses a linear projection for the mean and gates 48 recurrent features for the contrast. This requires two encoder evaluations. The contrast vanishes before any return and reverses sign under a label swap. This head assumes more structure than the unmodified networks.

Five physical controls represent the mean with a convex average of 48 positive learned paths, averaged over both labelings. Direct uses first-order paths. Shared and Free interpolate the direct and delayed readings and respectively share the second rate across modes or allow it to vary. All three take the contrast from the same model. Factor uses an independent linear readout of the 48 return features for the contrast and the Shared calculation for the mean. Fixed freezes the initial rates and direct fractions in Factor and trains just the combination weights. No method receives an oracle for the number or parameters of components. An exact model of the true pair remains an upper reference for what the planning procedure can achieve.

Train each of 29 methods for 2,048 AdamW updates with batch size 32 and peak learning rate .003 at nominal width 48. Use the first eight consecutive seeds from 157100 yielding equal numbers of task-seed blocks per worker. This gives 696 fits across the three training conditions. Save all attempts including failures, the order of inputs, predictions, per-token training losses, gradient norms, timings, per-board samples, model weights, and verification results. Use the four available school RTX PRO 6000 GPUs, at most 150 minutes per worker plus 55 minutes for verification. Allow 35 GiB of scratch and 18 GiB compressed. Stop launching on contention.

### How the return features work

Let $h_{ab}(x)=\exp(-ax)-\exp(-bx)$. For each feature learn three positive rate pairs $a,b,c$ and write $h_a$ for the difference using the pair $a$. Define
$$
H(x,y)=\frac{h_a(x)h_b(y)+h_b(x)h_a(y)}{2}, \qquad G(x,y,z)=H(x,y)h_c(z).
$$
On 010 with durations $x,y,z$, the contrast of our example is exactly a scalar multiple of one such feature when the rates are chosen correctly. The learner sees no rates. This is a tailored control, motivated by the known factorization.

Use the [return identity](return_basis.md#direct-formula-for-a-two-stage-forecast) to extend $G$ to arbitrary histories. Maintain cumulative mode times $x,y$ and two states initially zero. For each rate $v$ in $c$, decay its state by $\exp(-v t)$ over a hold of length $t$. On a zero add
$$
 \exp(-v t) H(x,y)-H(x+t,y)
$$
using counts before the hold. Then increment the appropriate count. Take the difference of the two states. Each term exactly implements the correction from sorting a zero into the prefix and allowing the remaining time to elapse. The symmetric $H$ vanishes on either axis. The sums on complementary mode paths add to zero by telescoping. A learned linear readout of these features preserves both the completion identity and splitting a hold. A context-dependent readout retains the antisymmetry and the zero before a return. Exact completion with such a readout need not hold.

## The planning rule

Use the fine table with forecast probe readings as the primary decision. Keep the coarse table as a test of changing input duration. Use these same two tables with the actual clean calibration endpoints as an additional diagnostic. That gives the planner **extra information** even for Once and Noisy. Use both labelings of the probe to estimate each reference endpoint. The true unknown instrument still supplies just its final 010 reading with an arbitrary error in [−.005,.005]. The exact bounds from the decision study apply to this observation.

1. Round all model endpoints to units of $10^{-7}$. Compute the reward for any balanced path by the [17 by 17 dynamic program](return_orders.md#comparing-all-orders-with-a-small-table) on each predicted table. Average it with the prediction from the other table on the complementary path, enforcing the known label symmetry. Do the analogous average for the 010 and 101 probe endpoints.
2. For mixture weights 0 through 1 at spacing .01 obtain a candidate optimal path in the predicted system, breaking ties in favor of appending a zero. Include their complements and both alternating paths. Use no long labels in selecting an order.
3. Use the predicted 010 readings to estimate the mixing weight by linear interpolation, clip to [0,1] and round to the nearest .02. For that report bin, widen the range of estimated weights by .005 divided by the absolute predicted gap on each side. Include extrapolated estimates beyond the end bins before clipping the range. If the gap vanishes use the full range. At each of the two extremes of this interval compute the predicted regret of each candidate against the best candidate. Choose the candidate with smallest maximum predicted regret, breaking ties lexicographically. We use deterministic schedules. The benchmark limit allows randomization.
4. Evaluate this complete policy against the **actual** family and all 601,080,390 balanced schedules. For each bin enclose the range of true mixtures that can produce it. Bound worst regret by evaluating the two outside endpoints with integer interval bounds on the true rewards. Convexity ensures that intermediate weights cannot give higher regret. Use inward bounds to find attainable counterexamples. Allow either decision at ties for upper bounds, use strict interior points or fully attainable extremes for lower bounds. Record the rules so they can be checked independently of training.

Compare against the same finite planning rule supplied with the exact sensor responses. Report the number of ID-qualified models below the bound, unresolved decisions and refutations. Keep all scoring rows, including any failures to qualify. Comparing an admissible calibration with a restriction that hides the mixture tests whether the trained decision uses information. A pass by Once would still use the two-switch observation at decision time. Once constrains training only.

These are repeated fits on a single constructed example with a specified contrast factorization. A result on this pair establishes no architectural advantage on other sensors. The whole panel is exploratory. Test a candidate advantage on fresh rates, sensors and seeds before claiming that it generalizes.
