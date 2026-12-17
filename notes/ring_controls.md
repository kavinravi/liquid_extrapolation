# Physical reference models for the ring pilot

16 December 2026 UTC · [Pilot protocol](ring_pilot.md) · [Regressions](../scripts/ring_controls.py) · [Causality check](../tests/test_ring_controls.py)

Use the 42 training measurements from the pilot, with all 256 starting offsets. Fit on every point of the second 32-point cycle. This gives 344,064 rows for each regression. The 10,752 original sampled observations recur across offsets. Initialization can change the history features even when the observation recurs. No evaluation information is used to choose regularization or hyperparameters.

* **Static** uses odd powers 1 through 17 of flux normalized by 1.4 T.
* **Slope** adds direction of motion, signed square root of speed and signed speed in units of 500 T/s, each also multiplied by the square and fourth power of flux.
* The [MagNet controls](../scripts/flux_controls.py) act on one tenth the supplied flux and 50,000 times the interval in seconds. **Stop** adds twelve clipped displacements with radii spanning .005 to 1.6 T to Slope, as well as their products with squared flux. **Dahl** instead relaxes each displacement exponentially towards the direction of travel with the corresponding characteristic distance. **Lag** filters the signed speed on eight time scales from 20 to 2,560 µs.
* **Bank** includes all three sets. The scaled ridge penalty on each coefficient is .001 times its feature's uncentered squared norm. No intercept. The features change sign under an inversion of the drive.
* **Boost** uses all Bank coordinates plus the last change in flux and interval in a histogram gradient boosted regressor. Take every eighth row of the scored period, or 43,008 training examples. With scikit-learn 1.7.1 use 150 trees, .06 learning rate, 15 leaves, minimum 40 per leaf, unit L2 penalty, no early stop and seed 159003.

Give these controls the whole causal drive, including timing. Supplying the preceding cycle is intentional in this periodic task. Resetting at each evaluation point would destroy the state that we want to compare. Score exactly the same second-cycle field vectors as for the learned encoders. Preserve every prediction, index, regressor weight, boosting training loss and combined CPU timing locally. To verify the tree predictions repeat the deterministic fit with one BLAS and OpenMP thread. Compact tables preserve errors per recording and condition.
