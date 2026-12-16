# What happens when the request falls between two possible outcomes?

16 December 2026 UTC · [Primary choices](schedule_confirmation.md) · [Verified endpoints](../scripts/request_endpoints.py) · [Scoring](../scripts/request_scores.py) · [Analysis](../scripts/request_contrasts.py)

In the primary test the requested scalar equals one of the six attainable final readings. Real requests need not be exactly attainable. Use the same locked models and the same 32 draws, including any failures. Test two continuous distributions **before inspecting the performance of either cohort**. These are additional diagnostics on the original systems. There is no new training.

## Regret over a continuum of requests

For six candidate orders let the actual readings be $y_i$ and the open-loop predictions $p_i$. For a request $g$ choose the order $i$ minimizing $|p_i-g|$, breaking ties by the original order in the experiment. Define regret as

$$
\bigl(|y_i-g|-\min_j |y_j-g|\bigr)/(\max y-\min y).
$$

A perfect forecaster has zero regret even if no order exactly reaches the requested outcome. The span is positive in the original test. Normalize **after** selecting the order. The model sees the request and its own forecasts. It never sees any true outcomes.

* **Within range** averages over a uniform request from the smallest to largest true reading on this case. This conditions the evaluation distribution on the actual possibilities. It does not provide a range to the model.
* **Fixed** averages over the interval [−.3,.3] for every case. These endpoints are the limits of the distribution of the centers of command triples. Requests outside the actual range count as well.

Integrate exactly up to floating point arithmetic. Sort predicted readings. Their midpoints partition the line into regions where one order is chosen. For a repeated value assign all of its regions to the first original order with that value. Clip each interval to the request range. The integral of $|g-y|$ from $a$ to $b$ is $((b-y)|b-y|-(a-y)|a-y|)/2$. Apply this once with predictions and once with true readings to compute the cost in excess of the attainable minimum. Divide by request width and attainable span. Check numerically against dense integration on separate cases and against the original six-goal results on every trial.

## Two sources of error

Measure disagreement on the ranking of the 15 unordered pairs of actions, giving a tie in either table half weight. This ignores any common offset or monotone distortion of the predicted responses. Also repeat the within-range calculation after giving each forecast table its own **true mean** by adding $\bar y-\bar p$ to all predictions. This intervention leaks the answer to one part of the problem and cannot be used by a planner. If a gain disappears, an advantage at forecasting the common level could explain the choices. If it survives, predicting differences matters as well. Measure the scaled RMSE of the six predictions, their mean error and the residuals after centering. The corresponding squared errors add exactly.

Use all ten observation designs. Include ordinary SwiGLU, GRU, power GRU, affine, liquid with and without the clock, low-rank feedback and two-stage recurrence in both blocks. Include both filter controls fitted from the same training examples. Repeat each scalar filter result in the corresponding visible view as in the primary analysis. The opportunity to ignore the extra reading does not imply that the filter has exploited it.

## Decision rule

Compare both liquid and two-stage against each of SwiGLU, GRU, power GRU, affine, filters and quadratic filters. Also compare liquid with clock disabled, low-rank and two-stage. These 15 pairs on ten tasks have eight measures. For each continuous request distribution use ordinary intervals, Longer and Longer minus ordinary. Also compare Longer disagreement and Longer within-range regret with the true mean supplied. For the two grafts on all ten tasks add within-model comparisons of Longer within-range regret before and after supplying the true mean. Use one family of **1,220** tests.

Follow the primary eligibility and sign criteria over 32 paired training draws. Require all ID gates to pass, two-sided exact sign tests with Holm correction at .05, a strict majority of draws, two-sided 95% paired mean interval and mean in the same direction, and a magnitude of at least 10% of the absolute worse mean plus a minimum of .005 for normalized regret or .02 for rank disagreement. For an extrapolation benefit require both Longer and the change from ordinary intervals. For a benefit independent of these two choices of request distribution, require it on each.

## Records and worked examples

For each cohort read the archived endpoint arrays and check their trial, data and file hashes. Repeat the extraction once on ML2 using a single CPU thread, with a limit of twenty minutes per pass. Keep inputs and complete predictions in the original archives. Transfer only the terminal scalars, identifiers and hashes. Reproduce each of the original six-goal summaries from the extracted values. Regenerate filter predictions and targets or read the saved filter arrays. Use the first case of **every** draw for examples, regardless of outcome. The compact score tables cover every case. Cases and goals within a draw do not add independent training draws.
