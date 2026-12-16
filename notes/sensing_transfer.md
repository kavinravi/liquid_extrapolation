# If we can read the sensor once, when should we do it?

16 December 2026 UTC · [Source training](commission.md) · [Simulation and decisions](../scripts/sensing_transfer.py) · [Contrasts](../scripts/sensing_contrasts.py) · [Checks](../tests/test_sensing_transfer.py)

A pair of inputs acts on a single reading. We know the calibration schedule and the decision that will follow it. We can collect only one end reading. Could a forecaster trained on short commands for a **single** input tell us which reading to take, then recommend one of two programs for **two** inputs? Neither measurement selection nor action choice was supervised. The experiment is synthetic. It tests transfer of a learned representation combined with an explicit design rule.

This follow-up was developed after source training began, before inspecting the results of either source cohort and before applying any fitted encoder to this problem. On a separate design draw with 2,048 simulated cases, selecting the best available time with knowledge of the dynamics gave 4.5–9.6% Longer errors across individual laws. Selecting before seeing the request gave at least 25%. We tested five physical controls and three untrained models on 128 examples of that draw and inspected Lag. The 2-stage filter gave about 12% error and the initialized 2-stage Transformer about 19%. This is reason to take both controls seriously. Exclude design draw 960101 and all software tests.

## Physical setup

Each input acts on an identical copy of one of the seven [commissioning laws](commission.md#unseen-systems). Both copies have the same rates and orientation, setting zero and no coupling. Use the original independent parameter distributions, including the second set for Difference. Let $h_j$ contain the two physical responses at the end of calibration command $j$. An instrument combines them with a fixed gain vector $w$ having two independent standard normal entries. Gains of either sign are allowed. The measured value at that time is

$$
r_j=w^\top h_j+\epsilon_j,\qquad\epsilon_j\sim\mathcal N(0,.005^2)
$$

with independent noise. The readout is shared across calibration and requests. No measurement or system metadata is available before the choice of index. In particular the network does not know the dynamics, the two responses or the gains.

Start at rest. Give twelve independent commands in the plane of the inputs. Each has length .8 and independent uniform direction. Durations are independent uniform on [.175,.325]. The indices we can select are the twelve endpoints. Restart the device at rest for the request.

A program $X$ consists of a command of length .8 with another independent uniform direction, the same command rotated a quarter turn either way with equal probability, then zero. A request gives the two candidate actions $X,-X$ and asks for the one producing the **larger final reading after release**. A second request uses $JX,-JX$, where $J(x_1,x_2)=(-x_2,x_1)$ at every time. The two requests are equally likely. Score them separately on the same device and give each policy exactly one reading per request, with no access to the other reading. The plan and request are known before calibration begins. All positions in a program last .25 for Short, .60 for Long and 1.20 for Far. Split runs the Long program in six steps of .30 and gives no extra information. Verify common final responses within $10^{-12}$ absolute and relative tolerances. On Valve and Difference use six internal integration pieces per simulator step to keep numerical error small. This refinement does not change encoder calls.

## Why there is a 25% limit

Let $q$ be the vector of final physical response differences between $X$ and $-X$. For the other request it is exactly $Jq$, even on nonlinear systems. Indeed swapping the two inputs swaps the responses, while reversing the sign of one input swaps the two outcomes being subtracted for that input. Check orthogonality and exclude a zero contrast by construction and assertion. The optimal choice depends on the sign of $w^\top q$ or $w^\top Jq$. With no measurement the gain symmetry forces 50% errors.

Give a competing oracle the full noiseless dynamics and both requests. It must choose **one time before it learns which request will be made**. After that it sees the request and one noisy scalar. Even allow the oracle to pick any noiseless scalar linear projection of the gains in advance. It still faces the following lower bounds.

For a fixed reading and a specified request the correlation of the scalar and true contrast is
$$
\rho=\frac{h_j^\top q}{\sqrt{\|h_j\|^2+.005^2}\|q\|}.
$$
Joint normality gives a Gaussian conditional distribution with mean proportional to $\rho r_j$. The sign of that mean minimizes both sign errors and expected forgone output. For a bivariate normal, the probability the signs differ is the angle between the two directions divided by $\pi$ by circular symmetry in their span. For a prediction with signed correlation $c$, including the inferred sign of the coefficient, the two risks are

$$
E(c)=\arccos(c)/\pi,\qquad L(c)=(1-c)/2 .
$$

Here $L$ is mean absolute output forgone divided by $\mathbb E|w^\top q|=\sqrt{2/\pi}\|q\|$ on this device and request. To see this, the expected forgone output is half the difference between the expected absolute contrast and the expected contrast times the predicted sign. Conditioning gives the latter as $c\mathbb E|w^\top q|$. A constant tie has both risks .5.

The optimal two sign choices use $c_i=|\rho_i|$. Orthogonality gives $c_1^2+c_2^2\le1$. Thus $\arccos c_1+\arccos c_2\ge\pi/2$ and $c_1+c_2\le\sqrt2$. Even a randomized selection without advance knowledge of the request has average error at least **.25** and average normalized loss at least **$(1-1/\sqrt2)/2$**, about .14645. Both limits are tight in the enlarged noiseless class. A nonlinear measurement, additional readings, dependence of the gains on the commands, or extra information on the gain direction could invalidate this argument.

Compute the best actual request-independent risks over twelve indices separately and verify the limits. Allowing selection after the request gives the oracle the largest absolute correlation among the twelve for that request. This provides a separate lower bound on errors and loss. Score each model's selected time with the correct sign given by an oracle as well, to separate a poor choice of time from misuse of its reading.

## Decision rule

Apply the same [frozen encoder](../scripts/frozen.py) separately to each channel and concatenate its features. Subtract the features from an all-zero drive with identical timing on calibration. Let $x_j$ be the resulting row at time $j$ and $v$ the feature difference between the requested programs at the endpoint. For $d$ total features and $\lambda=.001 d$, choose the earliest index maximizing

$$
\frac{(v^\top x_j)^2}{\|x_j\|^2+\lambda}.
$$

This is the reduction in posterior variance of the contrast under a surrogate with standard normal linear coefficients and Gaussian noise variance $\lambda$, by the rank-one covariance update. It need not be calibrated to the actual device uncertainty. Use the sign of $(v^\top x_j) r_j/(\|x_j\|^2+\lambda)$, the single-measurement Ridge forecast. No difference between two physical readings is used. Variance reduction for a specific quantity has precedents in [goal-oriented experimental design](https://arxiv.org/abs/1802.06517). [Patel, Rana and Batra](https://sustainability-lab.github.io/papers/2026/aaai_2026_air_active_gradient_camera_ready.pdf) optimize spatial sensor positions using mutual information. No priority claim is made for selecting observations.

Compare the same rule using the timestamp selected for the **other** request, a uniform timestamp averaged exactly and the last timestamp. Always use the correct program in interpreting the reading. Also allow all twelve observations with the [standard Ridge rule](context_basis.md) and integrate its Gaussian risk with the weighted observation noise. This is a larger information budget. Log the chance of changing timestamp across requests. Preserve a realized Gaussian gain, noise and individual prediction as a check alongside the integrated metrics.

Use all 27 trained Ridge models and the same five initializations as in the [instrument study](rig_transfer.md). Add five alternatives under the same selection and prediction rules. **Recent** keeps the last nonzero command. **Smooth** is a single relaxation at rate two. **Cascade** has two successive relaxations at rate two. **Filters** and **Pool** are the original banks of 180 and 392 responses. The latter knows the training families. No method gets the generating law or uses the outcomes of another request.

## Evidence and resources

Use 128 problems per training draw, generator namespace 960419, with all seven laws, four grids and both requests matched within a problem. Require the 32 source draws, paired with independent simulated problem batches. Use nine panels as in commissioning, with equal weight per law. Treat only the paired draws as independent. Combine both cohorts before inspection. The primary question concerns Ridge two-stage in both blocks at Long on the three familiar delayed laws together, and separately the three unseen laws together.

* Require beating **both** request-independent limits for a useful capability. Crossing the error bound only after supplying the true sign is evidence about the time selection alone. Check that replacing the chosen time with the one for the wrong request or a uniform time increases error.
* Require lower Long error and less increase from Short than ordinary Ridge SwiGLU for a duration-specific gain. Require both normalized loss comparisons for a corresponding advantage in output. Apply the same conditions to each numerical or neural alternative. Require lower Long error than the same initialization to credit training. Report individual laws, larger changes in duration, and subdivision separately. A shared result with simple filters narrows the interpretation.

Compare 37 methods in unordered pairs on Short, Long, Long minus Short, Split and Far error, Long normalized loss and its increase from Short, Long absolute output forgone, Long error with the ideal sign and Long error given all readings. For each method compare each grid's error and Long error given the ideal sign with .25, Long loss with its bound, and Long error with uniform, other-request, last and all-readings errors. Use one Holm family of $9(666\cdot10+37\cdot10)=63{,}270$ two-sided exact paired sign tests. Ignore ties, assigning one for all ties or any source ID failure. Require adjusted probability at most .05, strict majority of all draws, paired 95% Student interval for the mean strictly on the same side, and a difference of at least 10% of the absolute worse mean and .02 on error, .01 on normalized loss or .002 on absolute loss. Apply these tests symmetrically. Keep the unqualified outcomes visible.

Use one low-priority CPU thread, no GPU, up to 30 minutes per pass and 3 GiB of private records. Run the following per source cohort, then repeat without the recording flag. Require exact agreement on every score and stored array. Record weight IDs, source and trial hashes, input paths, selections, all single and full prediction maps, true contrasts, realized predictions and analytic correlations. Verify compact transfers against each training export.

~~~sh
python -m scripts.sensing_transfer "$study" "$out" --record
python -m scripts.sensing_transfer "$study" "$out"
python -m scripts.sensing_contrasts
~~~
