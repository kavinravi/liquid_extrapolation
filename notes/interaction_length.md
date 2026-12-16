# Deploying a fitted measurement after many more observations

15 December 2026 UTC. Fixed during the [interaction replication](interaction_replication.md) before inspecting its evaluation scores. The motivating results are the one-seed [pilot](interaction_pilot.md) and the [known interaction test](rank_test.md). All measurements here are follow-up diagnostics. They use independent test histories with the same 16 model seeds. Do not use them to change a checkpoint.

## Test

Rebuild all six learned scalar tables on each system from the stored binary32 parameters. Keep the fitted rates, gains and observation maps. Use binary64 for the test. Check against a full forward pass on short records and verify the fitted moments. Compare Series 3, 8 and 16 with Full 8, Cosine and Linear 8. Include the known observation with the exact nonlinear filter in every condition. The late Transformer has a time-varying context, which the table computation does not implement.

Use $n=16,256,4096,65536$ at spacing $1/n$ with 32 histories per model seed. Use NumPy default_rng([31201, model seed, system index, n]) with the order Twist, Even, Single and Poly. In time-major order draw one uniform array for sensor identity, one for the latent path, then three for the first reading, unsigned second reading and its sign as in the pilot. Use this last scheme also on Poly since it is odd in the second argument. Use a further pair of normal draws per history and time, with the shift at the beginning of each segment. Retain every draw, key, sign, reading, terminal prediction and the ranks used. The inputs for any paired comparison are identical unless we explicitly intervene on the keys.

Use the original equal key probabilities for all systems. On Single repeat with probabilities $(16,21,20,7)/64$ in the same order. The original true gains have mean $3/8$ and mean square $41/16$. The alternative mix has zero mean and the **same** mean square. Use common uniform draws to change the key and regenerate the corresponding reading. This intervention requires control of which sensor is used. It leaves fitted parameters alone. All the information on Single is in the second channel alone. Ranking that channel can discard evidence for the sign. A nonzero mean gain should expose that problem even at very large $n$. Inspect the true filter and Full 8 separately.

## Deployments and endpoints

For each batch use canonical readings and, separately, rank midpoints after both monotone transformations of the [pilot](interaction_pilot.md#deployment-tests) in $J=1,4,16$ equal segments. This is a terminal query with known boundaries. Check that segment rankings are exactly invariant to the shifts. Width one is allowed. Use uncorrected midpoints as in the pilot, including when a fitted function need not integrate to zero on a finite grid. Compare the following.

* Terminal RMSE to the canonical posterior, loss for predicting the final sign, loss of the uninformed predictor, and power of the output. Retain the original per-model qualification flag.
* Squared change in output when ranking the channels of the **same fitted map**. This can be small even for a very poor filter. Report the absolute errors separately.
* Within each law, key mix, length and rank condition, give paired seed intervals for change in RMSE versus the corresponding original-input model, and against Series 8 under the same preprocessing. Also compare the two key mixes on Single for every model and condition. Use marginal 95% Student intervals, no significance-based selections or adjustment. Include all first attempts.

Allow one low-priority CPU thread for at most 90 minutes with GPUs disabled and at most 25 GiB of private records. Save the canonical data, shifts and segment ranks sufficient to reconstruct the transformed arrays, the predictions for every arm and the code and upstream hashes. Use no additional training.
