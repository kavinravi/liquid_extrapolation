# Noisy actuation during calibration

15 December 2026. [Bound](mixing_jitter.md) · [Experiment](../scripts/mixing_jitter.py) · [Scoring protocol](mixing_active.md)

## A different intervention

For each training command rotate the applied displacement to use held angle $x_i+\theta_{ic}+\epsilon$ where $\epsilon$ is an independent centered Gaussian of standard deviation $\tau=10^{-p}$ radians. Use $p=2,4,6,8$. The learner knows the scale, if it chooses to use it. The realization goes only to the apparatus. Test commands are exact as before. Unlike deliberate rounding, an error can enter the state without appearing in the requested command list.

Use 32,768 training labels with independent sensor error of standard deviation .2, paired by label index across all policies. Share the same actuator standard normal sample by label index and time within the word, rescaling by $\tau$. Include these errors in the initial calibration. The labels are never reused between sequential stages. Keep the same [allocation](mixing_active.md) including the last stage and both starting axes. Each experiment returns only the final scalar. Save the full common actuator and sensor tapes, every set of nominal centers, uncorrupted-by-sensor responses, measured values, stage schedules, estimates and proposals. The test coupling, training solver, 1,024 words and all 45 scores per fit are as before.

## Policies

Use three controls up to length 16. **Naive** repeats the Adaptive experiment, ignoring jitter. **Spread** repeats the random-centers design, also ignoring jitter. **Discount** chooses commands like Adaptive, downweighting unreliable measurements as described below. In addition include an exact-actuation Adaptive reference, which has privileged hardware.

Test two further procedures up to lengths 8, 16, 32 and 64. They repeat an initial held command $K$ times and then alternate for $h$ more steps, first moving the previously held axis. **Stop** uses $K=1$, padding any unused budget with zero-strength commands that do not change the state or the answer. **Repeat** uses $K=t-h$ at the stage of length $t$. The actual cost of Stop without padding is reported separately. All nonzero commands after the initial single-step coarse estimates have magnitude three. Both methods try to avoid operating beyond a scale where the answer is nearly random.

Let $F$ be the [alternating sequence](mixing_design.md#local-amplification) with amplitude $A=3$. At the estimated center and zero jitter, the squared derivative norm of the answer with respect to the vector of independent angular errors is
$$
 V(K,h)=2A^2\left(K F_{h+1}^2+\sum_{i=1}^h F_i^2\right).
$$
Indeed a unit angular error on any of the first $K$ commands makes the same displacement. An error in the suffix passes through only its remaining steps. Every step has positive slope $A$ at the center, followed by sensor slope $\sqrt2$. Stop and Repeat take the largest $h$ with $K+h\le t$ and $\tau\sqrt V\le .45$. Discount always uses $K=1,h=t-1$.

For all three noise-aware policies, weight this new stage's nominal squared loss relative to the old information by $1/(1+\tau^2 V/.2^2)$. Use the same weights in the covariance. These are **linearized approximations**. They ignore curvature in the mean and possible systematic bias. The initial short-stage fit ignores actuation errors. This executable comparison has distinct constants and procedures from the existence argument, which inverts the true noisy response mean.

## Budget

45 estimates and 2,025 scores on pilot draw 59491. An earlier timing at 59485 and $\tau=.0001$ gave errors of $1.37\times10^{-6}$ (Repeat), $5.60\times10^{-6}$ (Stop) and $1.26\times10^{-5}$ (Naive) at cap 16. Use one low-priority CPU worker up to five minutes for the pilot and exact replay combined. Allow .25 GiB privately. Synthetic development experiment. No pilot tests, GPU or original held-out outcomes.
