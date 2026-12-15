# Learning a filter from noisy one-bit labels

15 December 2026 UTC. The [linear measurement comparison](evidence.md) is about a known probability law. Do supervised recurrent Transformer sublayers also learn to accumulate weak evidence, and what changes when a designer builds part of the update into the model?

## Training experiment

The target is a hidden sign. Start with an independent fair sign for each sequence. Each input gives a uniformly random one-hot sensor identifier $j\in\{1,2,3,4\}$, a real-valued sensor measurement $X$, its rescaled value $s=\sqrt h X$ and a duration $h$ in that order. In each step the sign flips independently with probability $(1-\exp(-\kappa h))/2$, then $X=g_j\sqrt h\,\theta+Z$ with independent standard Gaussian $Z$. The sensor choice is independent of the sign, timing and other sensors. Use binary32 durations and measurements and compute the rescaled reading from these rounded numbers. No encoded label, hidden sign, prior observation or sensor parameter is provided as input. In particular there is no feedback of the previous ground truth.

| System | $\kappa$ | Gains by sensor |
| --- | ---: | --- |
| Still | 0 | 1.7, 1.7, 1.7, 1.7 |
| Drift | 2.8 | 1.7, 1.7, 1.7, 1.7 |
| Array | 2.8 | 2.4, −1.2, 1.5, −1.8 |

Fit separately on each system. Training labels are the actual signs at each token. The optimizer sees only those noisy targets, never posterior labels. For evaluation compute the conditional means from the rounded inputs using the real Gaussian formula, ignoring quantization below the sensor resolution. These means give the ground truth for the squared distance of model predictions to the optimal filter. In the ideal real model this squared distance is exactly the excess squared loss in predicting the sign. Use the common harness ratio gate on **full ID posterior** RMSE. Include the final RMSE and actual sign loss as well. Keep the latent evaluation signs and the Gaussian noise separately.

Use 16 training tokens with independent durations uniform in [.04,.085]. ID is independent with the same law. The main test **Weak** has 256 tokens of length $1/256$ in physical time. **Mild** uses 64 steps of $1/64$. Each exposes a total duration of one at the same information scale. **Uneven** rescales 256 independent draws with log duration uniform from −2 to 2 to sum to one before rounding. **Long** uses 128 training-range steps. **Coarse** uses 16 steps of .25. **Mirror** negates both measurement columns in Weak. The exact posterior negates at every token. All lengths and durations are given in ordinary physical units, with the standard token embedding scaling by .24 inside the common trunk.

## Controls

Use the [width-32 pilot](../configs/evidence_pilot.json). Each fit uses 768 updates of 32 sequences. Score 128 new histories per split. The same evaluation and training inputs are shared across models for each system. There is one pilot seed and no statistical decision. Give one low-priority single-thread CPU worker with CUDA hidden at most 45 minutes of fitting, 20 minutes of preflight and evaluation and 3 GiB of private records.

**Direct replacement.** Keep the token Transformer and readout fixed. Change the final sublayer. Conventional controls are SwiGLU, GRU, CfC, input-conditioned exponential relaxation, feedback exponential relaxation, and matrix memory with the delta rule. Include a second SwiGLU with flat causal attention bias. For the three new replacements let a common two-layer network on normalized context produce a rate input and a signed value for each of 32 coordinates. Use $a_i=\exp(-h_i\,\mathrm{softplus}(r_i))$, $\ell_i=\sqrt{h_i}\,v_i$, $u_i=\tanh\ell_i$. Start each recurrence at zero.

* Feedback computes $(a_i H_{i-1}+u_i)/(1+a_i H_{i-1}u_i)$. This is the [bounded flow](evidence.md#a-scalar-filter-and-an-exact-parallel-control).
* Bounded affine computes $(1-|u_i|)a_i H_{i-1}+u_i$. With zero history these two calculations agree. The latter relaxes toward the sign with a history-independent gate.
* Linear computes $H_i=a_i H_{i-1}+\ell_i$ and returns $\tanh H_i$ at each step. Its internal state has no imposed amplitude bound. At zero decay the returned value is exactly the feedback solution in real arithmetic.

**Supplied structure.** The next models know that evidence is linear in the rescaled reading. Predict a sensor gain and nonnegative decay, then use one scalar of feedback, bounded affine relaxation, linear relaxation with a final hyperbolic tangent, or a running sum with a final hyperbolic tangent. Give both a learned four-entry table and a Transformer with a SwiGLU sublayer each propagation rule. Include Transformer GRU, exponential feedback and CfC for the feedback head. The Transformer controller reads the sensor identity and time. The table reads the sensor identity. Neither receives the numerical sensor value except for multiplication by the predicted gain immediately before propagation. The scalar update provides a substantial inductive advantage. Give it no standing as a direct sublayer test.
