# Four short commands are necessary and sufficient for error below .05

16 December 2026 UTC · [Device class and gain test](gain_probe.md) · [Verifier](../scripts/transient_bound.py) · [State transition checks](../tests/test_transient_bound.py) · [Numbers](../results/sweeps/transient_bound.json)

Can a short experiment predict a **transient**, while different sensors still react at different speeds? For the family below, four probes suffice to forecast a response after 2.4 time units within .05. No strategy with three probes can guarantee this accuracy, even if told that the channel is a positive average. Four probes still leave an unavoidable error above .0301.

## Setting

Use the [same family](gain_probe.md#device-class-and-test) of one-stage filters and two-stage cascades. A positive channel is any fixed convex combination. An unknown channel can also be half the difference of two positive channels. Each command has magnitude at most one and lasts at most .325. Each reading at the end of a command has additive error at most .005. Begin at rest. The future question, given in advance, concerns a fresh start from rest and a fixed command of +1 for 2.4 time units in a known mode. Predict its **noiseless** endpoint. The threshold concerns worst-case absolute error over this class. The command and time units are normalized.

| Probes | Information supplied | Bound | Reason |
|---:|---|---:|---|
| 3 | Wiring unknown | Error above .11853 | Two possible wirings can give the same readings |
| 3 | Positive average known | Error above .05168 | Two positive averages can give the same readings |
| 4 | Positive average known | Error above .03013 | A second pair stays indistinguishable longer |
| 4 | Wiring unknown | Error at most .047952 | Fixed commands and an affine forecast per wiring |

The lower bounds hold for adaptive experiments. The four-command upper bound uses only three readings, at endpoints two, three and four. A command is an interval of exposure. The optimality statement counts commands, not measurements or total time. The bounds leave a gap on the optimal error using four commands.

## Upper bound

Use the mode of the question throughout. Apply $u=(1,1,-.69,.365)$ for .325 each. If the fourth noisy reading exceeds .09, set $s=1$. Otherwise set $s=0$. By the previous [gain certificate](gain_probe.md#why-four-work), this classifies the gain without error, even when the last reading is noisy. With readings $y_i$, predict
$$
.22782s + .64250 y_2 + .40846 y_3 + 1.45541 y_4.
$$

The coefficients were found by linear programming on a finite grid of elementary devices. The proof below checks the indicated decimals directly. There is no fitting or numerical optimization inside the certificate.

For a positive elementary device write $F(t)$ for its unit step response at time $t$. Summing the changes of input, the noiseless prediction minus the target is
$$
E=.22782+.84516015F(.325)-1.81714290F(.65)+.40846F(.975)+1.45541F(1.30)-F(2.4).
$$
All coefficients are rational. On 37,092 grid vertices the maximum absolute residual is at most .034473222 by [outward rounding](gain_probe.md#verification-and-discovery). Both rates use spacing .02 across their full intervals. For one-stage devices only the first rate varies.

To cover the interior, condition the cascade waiting-time representation on the waiting time in one stage. Its response as a function of the other rate $a$ is the expectation of $1-e^{-a(t-T)_+}$ for that waiting time $T$. The magnitude of the second derivative in $a$ is at most $t^2$. The same estimate holds for either coordinate and for a direct filter. Thus each pure second derivative of $E$ is bounded by the sum of absolute coefficients times squared times, less than 9.465. Linear interpolation across a coordinate of width $h$ incurs at most $9.465 h^2/8$. Applying this twice uses only nonnegative weights summing to one and costs at most .0009465. No mixed derivative estimate is needed.

A convex combination retains this bound. For a half difference the constant term vanishes and the residual is half the difference of two residuals. Noise in the readings adds at most $.005(.64250+.40846+1.45541)=.01253185$. Adding the three bounds gives less than **.047952**. Using the same noisy reading to infer $s$ and to forecast causes no extra error because the gain decision is uniformly correct.

## Lower bounds even when the gain is known

The pairs below have gain one, with identical rates in both modes. The numbers in parentheses are (mixture weight, first rate, second rate). A zero for the last entry denotes a direct filter.

| Commands | Device | Components |
|---:|---|---|
| 3 | P | (.89774, 1, 1), (.10226, 4.2, 3.6) |
| 3 | Q | (.00343, 5, 0), (.64130, .4, 1), (.09092, 2.2, 2.2), (.26435, 2.4, 2.2) |
| 4 | P | (.00036, 6, 0), (.77913, 1, 1), (.22051, 3.8, 3.6) |
| 4 | Q | (.48599, .4, 1), (.42123, 2, 2), (.09278, 6, 3.6) |

These candidates came from maximizing the target gap under a sampled variation constraint. Let $D=F_P-F_Q$. At any endpoint after $n$ allowed holds, the output gap is bounded by the sum of absolute increments of $D$ over the cumulative times in reverse order. Use the linear interpolant on a grid of spacing $.325/512$. Its total variation equals the sum of the absolute increments over the grid. This covers every partition of the exposure interval simultaneously. The first point is exact. By [the curvature estimate](gain_probe.md#covering-every-duration), replacing the interpolant by $D$ costs at most $(2n-1)72(.325/512)^2/8$. The [integer check](../results/sweeps/transient_bound.json) bounds the resulting gap by .009955 for three holds and .009954 for four.

Each device can therefore report the midpoint at every sampled endpoint. The entire sequence of readings can agree, even when the next experiment depends on earlier observations. At the future query the target gap exceeds .10336 and .06026 respectively. Any common prediction must miss at least one by half this gap. The same argument by averaging bounds the worst expected absolute error of randomized strategies. For three holds and unknown wiring the [earlier pair](gain_probe.md#why-three-fail) gives the larger .11853 lower bound.

This establishes a testable accuracy threshold for a mathematical sensor class. No neural predictor is assumed here. The bound on short readings differs from the unbounded Gaussian errors in the earlier model studies. It gives no guarantee on a real instrument without those assumptions.

Rebuild with `CUDA_VISIBLE_DEVICES='' python -m scripts.transient_bound`. Independent checks use the time-stepping simulator on 146,982 rate grid points and 8,192 random command sequences for each lower-bound pair.
