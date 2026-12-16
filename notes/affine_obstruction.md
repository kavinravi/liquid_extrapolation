# Why changing the encoder cannot solve the four-command test alone

16 December 2026 UTC · [Problem](transient_bound.md) · [Integer verifier](../scripts/affine_obstruction.py) · [Bounds](../results/sweeps/affine_obstruction.json) · [Independent checks](../tests/test_affine_obstruction.py)

Use any fixed program of up to four commands, from rest. Each command has magnitude at most 1, duration at most .325 and either mode. Take one reading at its endpoint with unknown additive error of magnitude at most .005. The question is the noiseless response at time 2.4 to a fresh unit step from rest in a known mode. Use the [specified sensor class](gain_probe.md#device-class-and-test) of positive averages of direct or two-stage devices, or half differences of such averages.

**Every affine function of the noisy readings has worst-case absolute error above .05859.** Both intercept and slope can depend arbitrarily on the commands and the query, including via a learned model. A [single threshold decision and a linear combination](transient_bound.md#upper-bound) achieve worst error below .047952. Thus a guarantee below .05 requires some nonlinearity in the use of the readings for a fixed experiment. The argument leaves adaptive command selection open. The [separate result for three commands](transient_bound.md#lower-bounds-even-when-the-gain-is-known) covers adaptive strategies and arbitrary estimators.

## Three admissible instruments suffice

Give each component the same rates in both modes. The entries below are (weight, first rate, second rate), with 0 denoting a direct device in the last position.

| Instrument | Components |
|---|---|
| P | (.00091, 6, 0), (.81296, .4, 1), (.18613, 3.2, 3.2) |
| Q | (.87773, 1.6, 1.6), (.12227, 6, 3.6) |
| V | Half the difference Q minus P |

For any program write $p,q,v$ for their noiseless reading vectors. Compare P with a weighted average of the other two responses. We never need this average to be an admissible instrument. For unit steps take
$$
D(t)=F_P(t)-.31 F_Q(t)-.69 F_V(t)=(269 F_P(t)-131 F_Q(t))/200 .
$$
The sum of the absolute coefficients of the two positive responses is two, so $|D''|\le72$. The same [variation argument](transient_bound.md#lower-bounds-even-when-the-gain-is-known) covers every command level and duration. For clarity, at a given endpoint write the difference as a sum of command levels times increments of $D$ on the successive time intervals counted backwards. Replace $D$ by its linear interpolant at intervals $.325/256$ up to time 1.3. The sum of absolute increments is then bounded by the total variation of this interpolant. The initial value is exact and there are at most seven other evaluations counted with multiplicity. The verifier gives
$$
\|p-.31q-.69v\|_\infty\le .009833593009 + .000101537705 = .009935130714.
$$

Set $e=(p-.31q-.69v)/2$. Each coordinate has magnitude below .005. Now all three instruments can report noisy readings satisfying the **exact** relation
$$
p-e=.31(q+e)+.69(v+e).
$$
Every affine predictor must preserve this relation. But the targets violate it by $D(2.4)$, between .117189984023 and .117189985620. If all three errors had magnitude at most $r$, their corresponding difference would have magnitude at most $(1+.31+.69)r=2r$. Hence $r\ge .0585949920115$.

For a rule $b+w^\top y+\delta s$, where $s$ is the correct gain bit, the forecasts now differ by $.69\delta$ on this test. Achieving error below .05 requires $|D(2.4)-.69\delta|<.10$. Thus even an oracle bit needs an offset between .024913020323 and .314768095102. This condition is necessary and does not certify an arbitrary choice inside that interval. The constructive rule uses .22782.

The mixtures came from optimizing a future discrepancy under a constraint on the sampled variation. The certificate uses only the stated rational constants with [outward rounding](gain_probe.md#verification-and-discovery). The tests independently use matrix exponentials and the original simulator on all 16 sign corners at full duration and 16,384 further programs.

## Connection to the Transformer experiments

In [the ridge model](../basisfit/__init__.py), let $A$ be features of the calibration commands with $d$ columns and $B$ the features of the query. The prediction in exact arithmetic is
$$
B A^\top (A A^\top / d + .001 I)^{-1} y / d.
$$
With commands fixed the matrix multiplying $y$ is fixed. Recurrent dynamics and attention can change this matrix without breaking the argument. A constant intercept also leaves the obstruction intact. An encoder given the readings, a nonlinear calibration rule or a feedback experiment can fall outside this class.

Under the [frozen protocol](four_forecasts.md), all 1,280 original fits missed the threshold with both presentations of the question. Even the best worst-mode lower bounds were .33341 with one token and .13408 with eight. Each model was trained with twelve readings and evaluated here with four. This finding concerns this specific change in calibration and the worst case across the mathematical family. It does not imply failure in mean error on the original tasks.

The [results for every fit](../results/sweeps/four_originals/paired.csv) come from [extracting](../scripts/four_extract.py) five forecasts, then [checking](../scripts/four_bounds.py) the resulting functions rounded to five decimals. Across 5,120 mode and presentation combinations the rounding changed forecasts by at most .000020. This bound concerns coefficient rounding for the extracted functions. The affine theorem applies to the mathematical readout, without any assumption about optimizing the backbone or training time.

Rebuild with `python -m scripts.affine_obstruction` and `python -m scripts.four_bounds originals`. Both run on CPU from the compact repository, using the saved responses for the second check.
