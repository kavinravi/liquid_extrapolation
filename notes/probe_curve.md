# Learning a whole forecast curve from short examples

16 December 2026 UTC · [Short examples](../results/sweeps/probe_curve/references.csv) · [Fitting](../scripts/probe_curve.py) · [Model](../results/sweeps/probe_curve/model.json) · [Verifier](../scripts/check_curve.py) · [Interval bounds](../results/sweeps/probe_curve/bounds.csv) · [Tests](../tests/test_probe_curve.py)

Give a learner **three clean measurements per reference sensor**, ending at time .975. The learner chooses four commands and a rule for forecasting. Try it on a new instrument, which can be any mixture or half difference of mixtures in [this family](gain_probe.md#device-class-and-test). Its four readings can each be off by .005. After a restart from rest, predict its noiseless response to a unit step **at every time from 0 through 2.4**.

The fitted rule has worst-case absolute error below **.048725** over the whole curve. This requires four commands. Even if three commands can adapt to observations they cannot guarantee .05 error at 2.4 [alone](transient_bound.md). For four fixed commands, no affine function of the four readings can achieve this accuracy either, [regardless of encoder](affine_obstruction.md).

![Three short samples per sensor, followed by error bounds for all query times](../results/sweeps/probe_curve.png)

## What the learner sees

We chose a reference population covering the rate range. Take 15 equally spaced first rates from .4 through 6, crossed with direct sensing or nine equally spaced second rates from 1 through 3.6. Each of the resulting 150 sensors is elementary. The learner takes only the three readings after a unit step at .325, .650 and .975. The initial reading is zero by assumption. The learner knows the elementary form up to order two and the eventual gain of one, the measurement budget and noise tolerance, the target times and the two possible kinds of wiring. The input to fitting contains no rate, sensor type, later observation or mixture example.

These clean, deliberately chosen references make a strong assumption. The device being tested can be an arbitrary convex average, including new rates, or half the difference of two such averages. Its measurements have bounded noise. The deployment guarantee covers this population and the particular fitted rule. It says nothing about the chance of obtaining that rule with another set of references.

## Continue each reference

Let $d=.325$ and $g_k=1-F(kd)$ where $F$ is a step response. Set $g_0=1$ and denote the next three values by $a,b,c$. A direct response gives a geometric sequence. A cascade gives a sum of two geometric sequences. If the rates coincide, it has the form $(1+Ak)r^k$. Each satisfies a second-order recurrence. This use of a constant-coefficient recurrence to continue sampled exponentials is classical. See [Potts and Tasche on Prony's method](https://www.sciencedirect.com/science/article/pii/S0165168409004757).

When $b\ne a^2$ the two equations $b=sa-p$ and $c=sb-pa$ give
$$s=(c-ab)/(b-a^2),\qquad p=sa-b.$$
For distinct roots $l,h$ of $r^2-sr+p=0$, use
$$g(x)=l^x+(a-l)(h^x-l^x)/(h-l),\qquad x=t/d.$$
At a double root replace the divided difference by $x l^{x-1}$. For a direct response take $g(x)=a^x$. These formulas follow by matching $g_0$ and $g_1$ and using the real positive decay bases. We use a numerical tolerance for near equality. The checks compare all 150 continuations at 97 times against direct integration of the known system. The maximum discrepancy was below $10^{-10}$. The later proof works from the emitted coefficients even if continuation or optimization is inaccurate.

## Learn the measurements and readout

1. From each continued response form four successive step increments, each .325 long. The final reading to four commands is the dot product of these increments with the commands in reverse order. Over the reference bank write $L$ and $H$ for the smallest and largest final reading. The largest possible half difference is $(H-L)/2$. Maximize $3L-H$ by linear programming subject to command magnitudes at most one. Equivalently maximize twice the separation between the two classes. Round the levels to thousandths and recompute $L,H$. The threshold is the midpoint $(L+H)/4$ rounded to five decimals.
2. For the resulting program compute the four noiseless readings $v_i$ for each reference. At each of 65 times $t$ fit an offset $b$ and linear weights $w$ by minimizing
$$
\max_i |b+w^\top v_i-\hat F_i(t)|+.005\|w\|_1.
$$
Here $\hat F_i$ comes from the three earlier values. The second term allows for worst-case reading errors. Round the coefficients to five decimals. Interpolate linearly in time. These are 65 small optimization problems sharing the same four measurements.
3. Apply **1, 1, −.694, .365** for .325 each in the intended query mode. On the four noisy readings set $s=1$ if $y_4>.08790$ and zero otherwise. Use $b(t)s+w(t)^\top y$. The bit makes the constant cancel on a half difference. At 2.4 the rule is $.22744s+.64648y_2+.41131y_3+1.45353y_4$. Earlier times can also use the first measurement.

## Verify the entire curve

Use the [integer enclosures for step responses](gain_probe.md#verification-and-discovery) at all 37,092 rate grid vertices. Bound each pure second derivative with respect to a rate by $t^2$ for a step at $t$, as in the [single-time proof](transient_bound.md#upper-bound). For a sum $\sum_j c_j F(t_j)$ this costs at most $2(.02)^2 \sum_j |c_j|t_j^2/8$ in two-coordinate interpolation error. Signed integer products are checked against overflow. The scale for all bounds in the [certificate](../results/sweeps/probe_curve/certificate.json) is $10^{16}$.

Across the continuous range of rates the final positive reading lies in $[.10298402,.24940195]$. Thus even after accounting for .005 error, the closest either wiring can come to the decision boundary is greater than .00969. A convex average preserves the bounds for a positive sensor. For a half difference, the offset cancels and the noiseless residual is half the difference of two positive residuals. At each knot add $.005\|w\|_1$ once for the actual combined reading errors. At 2.4 the total is at most .048227.

The same four observations are used for every time. Given these observations the fitted curve is linear on each interval between knots. The true step response has second derivative in time bounded in magnitude by 36, also for mixtures and half differences. On an interval of width $h$ the error is therefore at most the larger of the two endpoint bounds plus $36h^2/8$. The largest bound is .048724421 rounded up, on $[2.275,2.30]$. The sharp changes in the plotted bound reflect changes in knot spacing. The guarantee applies to the stated rounded coefficients in real arithmetic.

## Beyond one step

After calibration and a reset, use the same mode for a new piecewise-constant command. Write $\Delta u_j$ for the changes at times $t_j$, including the change from zero at the start. Superposition gives the forecast
$$
\sum_{t_j\le t} \Delta u_j\,\hat F(t-t_j).
$$
For any number of changes up to time 2.4 the absolute error is bounded by $.048725\sum_j|\Delta u_j|$. Therefore **all paths of total variation at most one** meet the same criterion. This includes any monotone ramp of holds from zero to one. For a full step up and down the variation is two. This argument gives twice the error allowance in that case. It does not cover arbitrary mode switches. The numerical checks independently simulate 256 unfamiliar mixtures with signed paths of 22 holds and noise at its allowed extremes.

## Scope and reproduction

This is a constructed, physics-informed benchmark using a recurrence and linear programming. The reference grid, time grid and noise model were chosen while exploring the synthetic family. This is a certificate for the resulting rule, independent of whether its discovery was exploratory. It provides no evidence of a unique neural advantage or that short, noisy reference traces would support the same fitting procedure. The denominators in exponential reconstruction can be sensitive to noise.

Run `python -m scripts.probe_curve`, then `python -m scripts.check_curve` and `python -m pytest -q tests/test_probe_curve.py` on CPU. The `response` function in the fitting script uses just the saved model, four readings, the new path and the desired times.
