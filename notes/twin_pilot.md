# Does rewarding the difference teach a model to read a calibration?

16 December 2026 UTC · [Calibration task](context_pilot.md) · [Loss](../twins/__init__.py) · [Checks](../tests/test_twins.py) · [Comparison](../scripts/twin_summary.py)

The small causal Transformer can forecast an average response yet miss nearly the entire difference between two devices. When the actuator is hidden, none of the 168 ordinary fits with access to measurements passed both the ID qualification and the longer-interval information limit in the initial pilot. Explicit fitting of forecast features worked well. Is there a way to train the **same direct predictor** to make use of calibration, without a solver, a new head or an additional measurement?

This is a separate development test on the original four pilot draws and seven model choices from the [training study](course_pilot.md). We have seen the original, basis and time-aware attention pilot results. We have not seen longer-training, course or new combined-response scores. Related approaches already use [paired counterfactual examples](https://arxiv.org/abs/2004.09034), [contrastive learning on counterfactuals](https://aclanthology.org/2024.acl-long.646/) and [derivative supervision](https://arxiv.org/abs/1706.04859). The direct simulator also has [precedents](context_prior.md). Here only the ordinary prediction errors of matched trajectories enter the objective.

## Intervention

Construct twin episodes in training just as at evaluation. Same rates, calibration commands, noise, query commands and durations, but opposite meanings of the mode. Each trajectory has twelve noisy calibration readings, twelve ordinary query commands from rest and twelve ordinary noiseless targets. Use 32,768 independent pairs per fit in the same order for all variants. Each minibatch contains 16 complete pairs. Call the ordinary paired generator with seed 20,000,000 plus the fitting seed. Generate every evaluation bank separately with the original evaluation seed. No episode has access to its partner inside the model. Training pairs identify which two calibration histories to contrast and are additional structure supplied by the simulator. The original independent training set contains twice as many distinct command sequences.

Write $e_i$ for the signed prediction error on a single output. For weight $w\ge 1$, replace its squared loss by

$$
  \ell_i=\frac{2}{1+w}\left[e_i^2+(w-1)\left(\frac{e_i-e_j}{2}\right)^2\right].
$$

Here $j$ denotes its partner. Average all the terms as usual. On each pair the mean loss is
$$
 \frac{2}{1+w}\left[\left(\frac{e_i+e_j}{2}\right)^2+w\left(\frac{e_i-e_j}{2}\right)^2\right].
$$
In other words the objective puts $w$ times as much weight on the contrast as on the shared trajectory. Its quadratic form has the same trace as ordinary squared error. When errors are independent, centered and equally variable its expected scale is unchanged. This need not hold on actual matched examples. Software checks compare both values and derivatives to the expression in means and differences. Store every per-token term. At evaluation no loss interaction remains.

Use weights 1, 4, 16 and 64. For one control at weight 64 rotate the second elements by one complete pair within the batch when choosing partners for the loss. Preserve all inputs, forward passes and target associations. This is still the same training set as every matched-weight variant. It tests whether arbitrary differences are enough. Ordinary training on the same pairs uses the original token loss exactly. Compare with the existing independently trained controls, keeping the change in diversity explicit.

## Pilot decision

For each of Direct, Lag, Exchange and Valve, compare the original width-48 two-block models with ordinary SwiGLU, GRU, power GRU, affine, feedback, fixed-clock feedback or two stages in both blocks. Use the same seeds 75087–75090, settings, 2,048 AdamW steps, batch 32 and 512-case evaluations as in the [original](context_pilot.md). Check exact equality of the held-out examples and targets across this test and the initial direct pilot by rebuilding their input banks. The two-step, uneven subdivision and swap checks are unchanged.

A candidate must qualify on ordinary validation and beat the blind RMS limit on the longer interval in all four fits. It must improve the error on the half difference in all four draws relative to both equal weighting and the rotated-pair control and preserve a positive swap cost. Identify conditions under which this happens on all three delayed systems. Report the entire grid including harm to Direct, total error and costs. The proposed mechanism predicts a reduction in error on the difference component, possibly with an increase in error on the common part. Lower difference error by itself is insufficient. Compare the successful candidates with the explicit identification models, the longer training and earlier interventions on the same cases. Results on four selected draws can only motivate a new test with fresh devices and seeds.

Use 560 fits on available ML2 RTX PRO 6000 boards, at most 85 minutes per worker plus 20 minutes for exact replay. Cap active scratch at 45 GiB and retained compressed data at 30 GiB. Stop on contention. Keep configuration, source digests, data, training traces, weights, predictions, timing, hardware logs, failed attempts and replay reports.
