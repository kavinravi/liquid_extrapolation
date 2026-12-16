# Learning the observation, the duration rule and changing scales

15 December 2026 UTC. Prespecified development panel during the [signed architecture sweep](signed_replication.md), after the [estimated clock controls](signed_reference.md) and [previous simulation with the known law](revision_test.md). The validation experiment has its own independent records. We will test the [combined problem](learning_changes.md) at the terminal query when a filter must learn the clock and the observation and then accommodate changing calibration without labels.

## New data

Pair the 16 training seeds in order with public simulation seeds 35001 through 35016. Use $n=256,4096,16384$ readings over one physical time unit. Generate 32 histories per seed at each length. As in the earlier simulation, use common ideal inputs for all six laws. With NumPy default_rng([35000, simulation seed, n]), draw flip uniforms of shape (32, n), then three such uniform arrays for $U,V$ and the polarity. Generate exactly as in [the signed pilot](signed_pilot.md), in binary64. The latent sign and key can change across laws. The law and parameters are unavailable for calibration.

Each channel now has its **own** hidden change times. Independently per channel and history use $J=1,4,16,n/4$ periods. Draw one array of independent uniform cut priorities and three independent standard normal arrays in history, channel and time order. Place the cuts immediately before the $J-1$ lowest priority positions, excluding the first. Use the same priorities across period counts. From each period's first three normal draws $A,B,C$ the sensor reports
$$
 x\mapsto\tanh\!\left[(1+.3\tanh A)\operatorname{atanh}(x)+1.5\tanh B+
 .4\tanh(C)\sin(\pi x)/\pi\right].
$$
The derivative of the expression inside the outer function exceeds .3. Each channel is therefore monotone within a period. The union of the cut locations gives at most $2J-1$ joint periods. Calibration uses no signs, keys, laws or durations. Compare the raw changed coordinates, one pooled ranking, the full streaming Likelihood tree, the nine-way selector on alternating pairs, its refit heuristic and ranks revisited at given change times on each channel. Use midpoints for the pooled and given-time ranks. Use the same algorithms and constants as in [the previous test](revision_test.md). Record every random draw, cut, choice, candidate coordinate vector, comparison loss, reconstructed coordinate, key and sign. Check within-period ranks against those of the untransformed readings. Verify a small case against a direct calculation. The first stage prepares coordinates only.

## Terminal comparisons

Use the same readout, durations and weights for every coordinate intervention. Include the canonical record with no changes once for each combination of length, model, seed and task. Keep the canonical true posterior as target in every comparison.

* Compare the exact law as a diagnostic, the six sign-only statistical procedures in [the reference panel](signed_reference.md), and all 16 scalar arms of the [neural panel](signed_replication.md). Report the constant zero answer too. Include each first fit. Apply the general scalar recurrence in binary64. The late attention models do not have a fixed scalar observation and rate pair.
* Measure mean squared error against the true posterior, sign loss and change in the terminal output relative to the model's own untransformed answer. A small change can occur in a poor predictor. Retain terminal predictions for each history.
* For every task, length, period count and model, give descriptive paired intervals for the nine-way selector versus every other coordinate treatment and its original-scale data. For each coordinate treatment compare each model to Joint, with the same preprocessing on both, and Pivot to the standard scalar, Fast Pivot, fixed power, Pivot Linear and Pivot with learned strength. Contrast the actual and known response without changing preprocessing. Use marginal 95% Student intervals over 16 seeds. These tests estimate finite effects in this generated class. They do not test asymptotic optimality.

The two phases can run separately. Use a single low-priority CPU thread with GPUs disabled for up to 60 minutes for the coordinates and up to 85 minutes for the model evaluation. Allow 30 GiB of local artifacts for the first and 4 GiB for the second. Record full hashes and verify input identities before deployment. Code checks may use a simulation seed outside the designated range.
