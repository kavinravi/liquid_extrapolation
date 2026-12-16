# Can the short-sequence validation set pick the observation map?

15 December 2026 UTC. Defined during [the four-system study](harmonic_replication.md), after the first 21 fits logged, before viewing its scores. [Earlier Gaussian results](feature_length.md) motivated this analysis. The key comparison here uses only data available at training length to choose a model, then deploys it at finer resolution without extra training. All candidates know which of two pure-noise laws applies. The validation set contains **posterior means**, a stronger signal than the sampled signs used for training. This tests selection given that extra information.

## Choices fixed in advance

Use ten scalar tables per law and training seed. Include Raw and Stein at both initial scales, the two corresponding free-intercept Stein models, Cosine with learned or fixed frequencies, Cosine with free intercept and Cosine with a linear recurrence. Reject a missing model or a trial other than the first. Check predictions against the full network on the short grid. Compare all ten unchanged. In addition, for both Raws remove the quadrature mean and for all three explicit free intercepts subtract exactly that parameter from the score. The fitted map can differ from its constrained counterpart. Keep the original gains, rates and all other weights. The post-training intervention uses no forecast data.

For each law and seed construct four deployment choices before generating new sequences.

1. **All.** Minimize the recorded ID terminal RMSE among all ten models as originally trained.
2. **Constrained.** Restrict the same selection to the five constrained models, including fixed features and the linear recurrence.
3. **Correct selected.** Use the first choice and remove its intercept if applicable. Keep the same model choice.
4. **Correct then select.** Compare the constrained models with the five corrected ones using their recorded ID terminal RMSE after correction. The validation scores used here are the primary device scores for unchanged models and the CPU recomputations for the corrections, with quadrature for the intercept of each. Report numerical discrepancies for the unmodified CPU forward pass and between the quadrature mean and the explicit intercept.

Include ID failures in all four choices. Break ties with the configuration order. Record the selections, ID score and qualification, with the last two fields referring to the original fit where applicable. A seed with a failed check on the training distribution still contributes to the averages.

## Independent evaluation

Use NumPy default_rng with [29347, training seed, law index in the new configuration, length]. For $n=16,256,4096,65536$ draw 32 paths of length $n$ at step $1/n$, with the same sign rate and four equiprobable keys as in training. Draw keys, sign uniforms, then noise arrays in this order. Use three uniform arrays on the square, two normal arrays on Gaussian problems and an additional uniform array for Local. Use the conditional law from training, including the finite-duration correction for the Radial posterior. Save exogenous draws, signs, inputs, all ten score traces, offsets, terminal predictions, and the true posterior and sign. Use double precision and the trained binary32 parameters. Inputs and cases differ across lengths. Pair models on the same histories. Keep the individual 10 fits and 5 interventions visible regardless of the selection results.

Report RMSE to the terminal posterior, sign MSE, power and correlation with the sign. Use paired differences of RMSE by training seed with marginal 95% Student intervals, descriptive throughout. Compare each of the last three selection methods with the first, the fourth with the second, each corrected model with its parent, each constrained nonlinear model with its free counterpart, learned versus fixed frequencies, and Cosine against large Stein and linear Cosine. No selection using Weak or the new long tests. Use one low-priority CPU worker with GPUs hidden, up to 80 minutes and 28 GiB for the raw files.
