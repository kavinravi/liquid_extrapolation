# Choosing an order for three commands

16 December 2026 UTC. [Systems](plant_pilot.md) · [Implementation](../scheduling/__init__.py) · [Unit tests](../tests/test_scheduling.py)

## Motivation

A smaller root mean square error can leave every decision unchanged. Use the same forecaster to select a short sequence of commands for a requested final observation. The system is simulated so we can check all choices. This is a one-shot planning test with a fixed candidate set. There is neither reinforcement learning nor policy training. All three actuator levels and the total time are fixed. Only order can help.

A model is trained on random short commands, with one-step state labels. It is never trained on an order label, search reward, longer hold or future desired value. Each test starts at rest, with a fresh known history of eight ordinary commands. Forecast that history autonomously from the initial observation. The desired reading at the end of the next three holds may depend on what is still hidden after the prefix.

## Intervention

Draw a center uniformly in $[-.3,.3]$ and a half spread uniformly in $[.45,.7]$. The three choices of level are center minus spread, center and center plus spread. Evaluate all six permutations in lexicographic order. Use one shared duration for all three commands, and one fixed binary mode per problem for Exchange. No command or schedule ID enters the model. The system simulator determines the true final first reading for each order. Separately request each of those six values once, so all targets are attainable and no order is favored. A constant preference for one order succeeds exactly one sixth of the time on the order label. Report the rate of any coincident readings.

For each target $g$ a planner chooses the forecast nearest $g$ in absolute error, breaking exact ties by order. It has no access to the six true readings as a set. Evaluate its choice against the simulator. Use the following outcomes.

* **Missed** is the fraction of wrong orders. A low number is good.
* **Regret** is the absolute sensor error divided by the range of the six true readings. This equals the normalized excess error since the oracle error is zero. The range only enters scoring.
* **Outside** is the fraction achieving a reading more than 5% of the range away from the target. Show mean absolute sensor error and mean attainable range as well.

Within a problem the six targets are dependent. All problems for one fitted system contribute a single seed score. Subject to numerical rounding of at most half a unit in $2^{20}$, use one draw of the duration quantile to set the three holds in [.22,.28] for ID and [.56,.64] for Longer. All commands in a problem use the same duration. Equal and Uneven split the last three longer intervals as in the [controlled experiment](plant_pilot.md), keeping the prefix intact. The order of the unequal parts is sampled independently by position and shared across the six alternatives. Verify that the split simulations at the shared endpoints agree. Reuse the original reference labels at those points, so competing methods face bit-identical targets. No measurement follows the first one.

## Limits

This tests whether a forward model supports a narrow decision on a simulator with perfectly known inputs. Even a substantial increase in exact matches may matter little if the remaining orders give nearly identical readings. Check regret and the tolerance test. Compare with a simple system identification method using the same command histories. A Transformer improvement that loses to such a predictor has a narrower scope. Ordering results on the simulator do not demonstrate real-world control.

## Linear and quadratic response filters

As [classical controls](../scripts/response_filters.py), for each command coordinate $v$ and each of eight log-spaced rates $\lambda$ from .25 to 8, update a scalar memory from zero using
$$
h\gets e^{-\lambda t}h+(1-e^{-\lambda t})v.
$$
For Exchange include the inputs $u$, $m$ and $um$. All other systems receive $u$ alone. The linear readout includes an intercept. The quadratic readout adds all 36 products, with repetition, of the eight filtered $u$ values. These give 9 or 25 learned coefficients in the linear version and 45 or 61 in the quadratic one. Fit each by minimizing mean squared training error plus $10^{-9}$ times the sum of squared coefficients, including the intercept. The only output fit is the first sensor. Visible twins have identical commands and first sensor, so reuse the hidden version. Use all the same training examples, without using previous sensor measurements or a model of the true equations.

These filters compose exactly under subdivisions of a constant command in exact arithmetic. This is a strong prior for the query-grid tests, regardless of absolute forecast accuracy. We check composition, causality, lack of measurement leakage, and agreement with augmented least squares [independently](../tests/test_response_filters.py). Save every coefficient, every forecast including training, and the common fitting time in a private directory. A fresh CPU fit with the original single-thread environment must regenerate the compact file byte for byte.
