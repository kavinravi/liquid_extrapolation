# Fitting a simulator to twelve readings

16 December 2026 UTC. [Paired calibration protocol](context_pilot.md) · [Control implementation](../scripts/context_controls.py)

These controls use only the initial calibration readings and command schedules. Each estimates a single device independently. There is no access to the other member of its pair. No fitted neural networks, evaluation targets, calibration orientations or simulator coefficients are passed to either estimator. Both receive physical modeling assumptions. Both keep the estimated system fixed throughout the subsequent path.

## One set of candidate systems for every family

A sensor may read the actuator directly or through a second linear lag. A binary mode chooses between two positive actuator rates. Allow each of the two rates to be any one of six logarithmically spaced values from .4 to 6, independently of the other rate. This includes equal rates. Use four possible sensor rates 1, 1.6, 2.4 and 3.6, plus the direct reading. Test the same 180 candidates on every system including Exchange and Valve. The method has no access to the identity of the family. It assumes a common equilibrium at the current command. Choose the lowest sum of squared errors over the twelve calibration readings. Break ties in order of increasing rate in mode zero, then mode one, then sensor rate with direct listed first. Use that simulated system for all subsequent predictions.

## A reference with knowledge of the family

For the second reference give the exact family, mode multipliers, rate ranges and noise scale. Divide each rate range into seven equal subintervals and use their centers. Test each pair of centers for both possible orientations. Give the 98 entries equal prior weight. The calibration likelihood is proportional to the exponential of negative summed squared error divided by twice the noise variance. Forecast by averaging query paths under these posterior weights. This is exact for the discrete prior. It approximates the continuous simulator prior and supplies an informed reference, without being a bound on the attainable risk in the real experiment. In Direct the sensor pole is redundant and the weights for its duplicate predictions sum to the marginal weight.

Use the same calibrated weights for every evaluation grid and check the equality of forecasts at shared endpoints. Retain each fit, all residuals, all weights, every forecast and the elapsed time. Independently recompute, checking all numeric arrays and aggregate results by hash. Limit the pilot and its verification together to 15 minutes and 1 GiB on a single low-priority CPU thread. No GPU.
