# Can a noisy training experiment extend the forecasting horizon?

15 December 2026. [Adaptive design bound](mixing_design.md) · [Error kernel](mixing_risk.md) · [Training](../scripts/mixing_design.py) · [Numerical evaluation](../scripts/mixing_errors.py) · [Experiment](../scripts/mixing_active.py)

## Conditions

Use Strong controls and new uniform phases. Start at zero in training. The budgets are 4,096 and 32,768 labels, each with independent noise of standard deviation .2. Use one shared Gaussian vector per draw, pairing observed noise by label index across policies. Use a prefix for the smaller budget. For maximum lengths $L=4,8,12,16$, compare four ways of setting the commands, keeping counts of **both** observations and tokens equal within each comparison.

Use the first $N/16$ labels for the eight coarse sine and cosine experiments from the [proof](mixing_design.md#choosing-the-next-center). Use the next $7N/16$ for lengths $1,\ldots,L-1$ equally up to rounding down per scalar query, and the remainder for the last length. For each channel at each length alternate moved axes, starting in either direction. Use amplitude 3, ask for the sine of the last moved coordinate and multiply by $\sqrt2$. Each choice of four phase centers gives four scalar experiments, one per direction per channel. Multiply the sine control by the cosine of the center and subtract the cosine control weighted by the sine of the center. This makes the relevant displacement $3\sin(x_i+\theta_{ic}-\text{center}_{ic})$.

* **Fixed** uses zero for all centers.
* **Spread** assigns new independent uniform centers to each set of four experiments, all drawn without using answers.
* **Once** uses the initial coarse estimate throughout.
* **Adaptive** uses the most recent estimate.

The first two are nonadaptive. The last two use the data to design later controls. Also include **Single**, spending the whole budget on the eight initial experiments. It uses fewer command tokens.

Within each stage fit all the new observations, with a quadratic penalty from the previous stage centered at its estimated phases. Its matrix is the accumulated approximate Hessian of half the squared error. Use up to five Gauss–Newton steps with backtracking. The covariance estimate is the inverse of the final matrix times the noise variance. Identical experiments can be replaced by their sample mean and repeat weight. Save all centers, measurements, parameter estimates and numerical proposals. The procedure uses the training responses, never the exact phases. Double precision here can matter at the longer lengths. These practical fits differ from the constrained inversion in the proof.

## How we apply exactly the same test inputs

Draw 1,024 independent test words per system through 192 commands, shared across all training policies and lengths. Evaluate at 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176 and 192. Integrate out the terminal coordinate and angle. Use the same Point, Gate and Soft responses as the [earlier experiment](mixing_identification.md). The error calculation only changes how we generate test inputs and compute the squared loss.

Draw a control pair $(W,Z)$ as displacement and derivative in the **true** frame. For the current held angle $a=x_i+\theta_{ic}$ the actual commands are
$$
 u=W\sin a+Z\cos a,\qquad v=W\cos a-Z\sin a .
$$
They have the original distribution independently of the past. All methods see exactly the same commands under this coupling. The initial angles no longer enter the loss, so we can integrate those out too. Write $d=\widehat x-x$, $\delta=\widehat\theta-\theta$ and $r=d_i+\delta_{ic}$. With the same $W,Z$ for every prediction,
$$
 d_j\gets d_j-2W\sin^2(r/2)+Z\sin r,\qquad
 \widehat Z=Z\cos r-W\sin r.
$$
Here $\widehat Z$ is the derivative computed at the predicted angle. It gives precisely the derivative for the confidence estimators without passing in the true state. A forecast at coordinate $I$ with multiplier $b_I$ has exact mean squared error over the final phase
$$
 (1-b_I)^2+4b_I\sin^2(d_I/2).
$$
Average these two values over $I$. This avoids subtracting nearly equal absolute angles at the beginning of the test path. A unit test compares the expressions with forecasts on reconstructed commands, a separate derivative calculation and explicit averaging over a quadrature rule. The full representation is used for evaluating risk only. It is unavailable to the predictors.

Compute all paths in extended precision and compare every answer with double precision. Retain both and report the discrepancy including the tails. A long trajectory beyond the forecasting horizon can have a large numerical discrepancy in the unweighted point prediction. Interpret only population summaries stable to the precision check.

## Pilot

Draw 59291. The separate timing draw 59285 showed phase errors around $2.0\times10^{-9}$ (Adaptive) and $5.5\times10^{-7}$ (Spread) at the larger budget and length 12. Its 192-command double and extended estimates differed by .003 on average for an unweighted Fixed forecast at length cap two. Soft appeared less sensitive in that example. No significance tests for the pilot. One low-priority CPU worker up to 5 minutes for all 34 estimates, 1,530 scores and full replay. Allow .2 GiB privately. No GPU or original holdout.
