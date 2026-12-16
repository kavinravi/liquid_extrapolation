# Controller dependence and extrapolation beyond training

15 December 2026. On the [controller pilot](planar_context.md) replacing the history of commands by repetitions, just inside the controller, barely changed its Switch RMSE. Replacing the entire correction by a constant hurt, far less on Unit than on Oblique. Dropping the correction altogether sometimes helped on Long and Chain.

## Comparisons

Repeat the four interventions unchanged on all saved Context models from [32 fresh draws](planar_replication.md). For each of the four architectures and each of the eleven panels of that study compare Full with Held, Mean and Off. Generate one paired draw per seed, using panel RMSE and all the same gates. Report the primary Switch comparison, excess over ID, and separate comparisons for Long, Chain and the change under subdivision. The latter measures RMS instability of the observation, regardless of its accuracy. ID qualification applies to every comparison. Use a single Holm correction for the $4\times11\times3\times5=660$ two-sided sign tests. Use the exact sign, first-attempt, interval, magnitude and relative criteria of the paired reference. For excess over ID use only the absolute magnitude, as before. Report whether it agrees in direction with Switch. No separate margin gate for the additional comparisons. No conclusion of equivalence from a missing effect.

A new hypothesis based on inspecting the pilot is that a shared translation of the sensor coordinates can compensate for a velocity discrepancy around a fixed time. Treat tests involving true sensor coefficients as separate diagnostics. No simulator-derived quantities enter these interventions.

## Accounting

Use two low-priority single-threaded CPU workers. Allow 25 minutes per worker including replay, 2 GiB of storage. Save full corrections, counterfactual corrections, training inputs by key, all predictions and hashes. No GPU.
