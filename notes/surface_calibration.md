# Can a fitted sensor be repaired without retraining its features?

15 December 2026 UTC. A diagnostic defined during the [random-sensor replication](surface_replication.md), after seeing the [earlier signed systems](sweeps.md#a-different-reference-duration-in-exactly-the-same-model) and the single pilot sensor. Some fit logs are visible. This follow-up shares training data with the replication. It uses fresh test inputs, has separate comparisons and does not affect the 128 original tests.

## Fits

Reconstruct all 17 scalar neural arms per sensor including the five antisymmetric MLPs. Give each its fitted response $q$ in units of its estimated evidence at the lower spacing divided by $\sqrt{h_0}$. This includes all coefficient scaling and the conversion from the fitted reference duration. For the two training durations $h_j$ form $v=\sqrt{h_j}q(X)$ and $Y=S\theta$. The old multiplier pair in this convention is $(1,2^{\widehat p-.5})$. Use the **same** 393,216 training labels, regenerating and checking the bank against its original hash. Each observed label is available, along with the corresponding polarity and coordinates. The diagnostic is an additional training pass. It uses an observation likelihood and the known Markov structure.

For each duration maximize
$$
 \ell_j(a)=\sum_{i\in j}-\log\left(1+e^{-2Y_i a v_i}\right)
$$
over $e^{-1}\le a\le e$. This is concave. Use the same endpoint and root solution as in the [clock experiment](clock_experiment.md#prediction). Constrain $2^{-1/4}\le a_1/a_0\le2^{1/4}$ to keep the new power in $[.25,.75]$. If the independent optima violate either inequality, optimize on that active edge by the same scalar root solve within the surviving interval. This is globally sufficient by concavity. Define
$$
 b=\log a_0,\quad p'=.5+\log(a_1/a_0)/\log 2 .
$$
Here are seven versions of each fit.

| Name | Response at $h_0$ in sensor units | Power | Rate |
| --- | --- | --- | --- |
| Original | $q$ | fitted | fitted |
| Power | $q$ | $p'$ | fitted |
| Amplitude | $e^b q$ | fitted | fitted |
| Rate | $q$ | fitted | estimated from flips |
| Both | $e^b q$ | $p'$ | fitted |
| All | $e^b q$ | $p'$ | estimated from flips |
| Given power | $q$ | true | fitted |

In all cases retain the learned or fixed feedback strength. The flip estimate uses the same lower-duration labels as [Joint](signed_reference.md). The first six versions need no data from the new duration and no true parameters. For the fixed-power arms, changing the exponent **releases the original constraint**. For the others, the global gain can be absorbed by a scalar multiplication of the output weights of either sensor. Given power is a diagnostic with extra information. Include Joint, likelihood at fixed power .5, and the true and zero outputs. Verify the supplied neural exports reproduce the original double precision functions before using the interventions.

## Tests

Use the 96 complete training banks, or withhold aggregate conclusions if any are absent. Seed 35999 is reserved for developing the code. For each system and $n=16,256,4096,16384$, generate 64 new independent histories at uniform duration $1/n$ with NumPy default_rng([39107, sensor seed, n]). Draw four arrays in order for flips, two sensor coordinates and polarity. Use the unrounded binary64 law. All arms use the same records. Report distance to the exact terminal posterior and sign loss, changing just the indicated parameters. Test each prediction after the measurement. The intervention never uses a new test label, evaluation target or score for training. For sensor fits measure shape error, norm, rate error, exponent and time spent on calibration.

Use mean squared error over histories then over systems. Form paired marginal 95% Student intervals on the 96-system blocks for each intervention versus Original, each All versus Joint, for the comparisons below under Original and All, and for Joint versus its fixed counterpart. Include all first fits, even a failed ID gate. Any incomplete trial precludes an aggregate claim.

* Pivot against both endpoints, Two thirds, RMS, Fast Pivot, linear memory at the midpoint, learned strength at the midpoint, MLP Pivot and Fixed.
* MLP Pivot against MLP, MLP RMS, MLP Linear and MLP Fixed.
* RMS against its faster, linear and learned-strength variants.

These are development estimates, with no testing or selection by significance. Reusing training data is intentional. The comparison with the original fit charges additional compute to the calibrated versions. It cannot establish superiority over additional training with a different schedule. Record per-example input and output arrays, every fitted gain, sufficient derivative checks, system descriptors, all terminal targets and predictions and hashes. Keep the model exports and training banks unchanged. Use a single low-priority CPU worker with GPUs disabled, at most 90 minutes and 22 GiB for raw outputs. Verify on the outside pilot first.
