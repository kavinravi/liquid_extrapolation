# Can a training intervention make a Transformer use a delayed signal?

16 December 2026 UTC. [First calibration test](context_pilot.md) · [Training changes](../curricula/__init__.py) · [Checks](../tests/test_curricula.py) · [Schedule comparisons](../configs/course_pilot.json) · [Longer training](../configs/context_long.json)

## Why try a different training distribution?

All 56 unblinded neural fits at Direct passed the ordinary gate and beat the ignorance floor at Longer. None of 168 unblinded fits for the three delayed systems did either. The delayed models were almost insensitive to giving them readings from the opposite device. Explicit identification did well on the very same calibration records. Can the same two-block model acquire this capability without changing its architecture, receiving new measurements or computing an explicit fit?

For each delayed device $\dot y=b(z-y)$, so an ideal noiseless continuous measurement would give $z=y+\dot y/b$. We have discrete end readings and no access to $b$ or $z$. Try a **temporary change of representation** during training. For a path $r$ beginning at rest, write

$$
T_\alpha(r)_t=r_t+\alpha\,(0.5)\frac{r_t-r_{t-1}}{\Delta t_t},\qquad r_0=0.
$$

This operation is causal and invertible for every permitted interval and $0\le\alpha\le 1$. Its action on the extra noise in calibration is part of the intervention. A finite difference can be a poor estimate of the instantaneous derivative. The fixed half-time is a modeling choice suggested by the simulator family. This is an offline transformation of training data. **No such change is applied during evaluation.** All evaluations, including the query subdivisions, are exactly the original paired episodes.

## Comparisons on the original four seeds

Train for 2,048 updates of 32 episodes each. At zero-based step $i$, use $\alpha_i=\mathrm{clip}((1535.5-i)/512,0,1)$. The first half has full strength. It then tapers for a quarter. The last 512 updates are ordinary training with the very same examples in the same order in every arm, including the shuffled controls.

* **Lead** applies $T_\alpha$ to the calibration readings and the query targets. The two paths start independently from rest. **Inputs** and **Targets** apply it to one of the two paths alone. The model never sees query measurements.
* **Gain** scales both paths by $1+0.5\alpha$ with no finite differences. On a separate training-bank check of 8,192 systems at seed 75087 the standard deviation ratios for full Lead were 1.50–1.52 for both paths in all three delayed laws. This is only an approximate magnitude control. At Direct those ratios were 2.46–2.47.
* **Shuffle** permutes the first 1,536 batches of Lead as intact units using a fixed permutation from the seed. This tests the role of their order, including changes in the optimizer's learning rate. The last quarter is identical.
* **Source** interpolates with a **different simulated system** providing a stronger early signal. For both calibration and target, use $(1-\alpha)r+\alpha r_\mathrm{Direct}$. Generate Direct using the original input controls, times, rates, orientation and noise. In Lag it corresponds to the actuator. In Valve and Exchange it is a simpler proxy. This control requires additional simulator output. **Abrupt** switches from Direct to plain training at step 1,280, matching the sum of weights on Direct. **Random** shuffles the same batches as Source using the Shuffle rule.

Use the three delayed laws for all controls. Use the first five also on Direct, where there is no intended benefit and the last three would duplicate the original. In a separate **Long** control, train on unmodified tasks at four times the original updates (8,192) with four times as many fresh systems, same 128 warmup steps and the same peak learning rate .003. Enlarging the generated bank changes the training examples. Long provides a compute comparison, whereas Lead and Shuffle provide a matched example comparison. It does not establish a limit on training longer.

Use the existing matched initialization and eval seeds 75087–75090, width 48, and seven direct-prompt architectures. Compare the original SwiGLU, GRU, power GRU, affine, liquid, fixed-clock liquid and two-stage hybrid in both blocks. For each condition report ordinary qualification, the cost of swapping histories, errors at all grids and crossings of the paired-device floor at Longer. For each device family, the question is whether the **same architecture** now qualifies and beats the Longer floor in all four fits. Compare the magnitudes with the [physical references](context_controls.md) and [learned basis experiment](context_basis.md). Check for harm at Direct. The test reuses pilot seeds, including their initial failures. Use it for mechanism discovery only. A discovery needs prospective replication under its own rule. Do not change the precommitted [combined-device study](blend_forecasts.md) in response to these results.

## Budget and records

The prefix course912 uses the first integer from zero to split the 116 task and seed pairs evenly over four workers. Run 812 fits up to 110 minutes per worker and 30 minutes verification. Allow 112 Long fits up to 85 minutes and 15 minutes verification. Use only the four available ML2 RTX PRO 6000s. Stop on contention. Keep 35 GiB of scratch and 25 GiB of compressed archives for these two studies. Preserve the exact training banks, traces, time, forecasts, checkpoints, attempts and failures. Require exact replay.
