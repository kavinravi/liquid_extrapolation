# What does one extra measurement resolve?

14 December 2026. Fixed following the [sharp scalar floor](root_floor.md) and its rational checks, before fitting. Development study on an intentionally constructed system. Its purpose is to distinguish a restriction of the recurrent state from information absent in the observations.

## Data

Normalize both coordinates of the piecewise linear map to the unit interval and write $F_0(x)=F(16x)/16$, $F_1(x)=1-F_0(1-x)$. A binary command and duration are known at each token. A trajectory starts at a uniformly sampled $x$, with two hidden coordinates $(x,x)$ and a scalar readout. Define the common half-step operation
$$
 (h,g)\mapsto(F_u(g),h).
$$
World A reads the first coordinate and B the second. This is equivalent to keeping the readout fixed and swapping the internal coordinates of the second mechanism. Full steps repeat a command twice. From a diagonal state both worlds produce precisely $F_u(x)$ and reset to the diagonal. Even infinite data on any sequence of full commands cannot distinguish these worlds. No unobserved output is passed back to a network. True responses are computed in binary64 on the stored initial states, then rounded to binary32.

Train and validate on length 16 independent equiprobable unit commands. The ID metric compares RMSE to half that of predicting zero. Each fitting seed uses a different training bank and a common block of 192 evaluation trajectories. Construct three tests for both worlds.

* **Hold.** Repeat each command twice with half duration, 32 tokens. The even endpoints agree. Report the intermediate positions separately.
* **Switch.** Independent random commands at half duration, 32 tokens. Primary. This includes input changes that the coarse trajectories do not represent.
* **Long.** Same sampling as switch, 128 tokens. No measured update after initialization.

All paired test inputs must be bit-identical within each pair of worlds. Record predictions and the joint error over both possible truths. The exact lower bound for any estimator that receives only coarse observations follows from the parallelogram identity. For a single forecast $P$,
$$
 \frac{\|P-A\|^2+\|P-B\|^2}{2}=\left\|P-\frac{A+B}2\right\|^2+\left\|\frac{A-B}2\right\|^2 .
$$
Normalize norms by the square root of the number of outputs. The root mean squared error across worlds is minimized by the midpoint. No result on world A alone is an unbiased assessment under this symmetry.

## Models and control

Use [the existing evaluator](harness.md) for [72 fits](../configs/lifting.json), 12 paired seeds, 512 updates of 32 sequences, 32 warmup updates, width 12 for the two-block Transformers. CPU only, one low-priority thread, at most 45 minutes and 2 GiB. An input is the initial coordinate on token zero and zero thereafter, the binary command and a physical duration with nominal value 0.24.

The three small structured models use a trainable monotone linear spline with 288 equal intervals. This grid includes the knots in the proof. Parameterize the slope of each interval directly, integrate from zero and cap the result at one. Make the exact command reflection part of these models. The stable scalar model constrains slopes to $[0,1]$ and applies its learned half-step twice per full token. The loose variant permits slopes up to 2. The lifted model uses slopes at most one to learn a full transition and uses the displayed two-coordinate implementation. Report its first coordinate, second coordinate and mean separately from the same weights. Full-step gradients of both lifted outputs agree by symmetry. Additional references are ordinary token Transformers with a SwiGLU, GRU or feedback last sublayer, using the same training bank. The small splines use task information that the baseline Transformers must learn. This is a comparison of mechanisms, with no matched-capacity claim.

Include a training-only table lookup control. Use all first transitions, undo input and output reflection, order by the initial scalar and linearly interpolate, with nearest-value extension beyond support. Use the same lift and probe the same measurement as for the learned spline. Save the entire forecast for each method. Also include the exact network from the proof as a known reference for the best scalar uniform approximation. The training loss is mean squared error, so no optimizer is required to attain the uniform optimum.

## Interventions and inference

Before observing anything at half duration, a lift can predict the mean of its two coordinates. After training, in each world supply **one** extra reading at the fixed input $x=1$, command zero, time one half. Under the stated model class, all we need is the bit saying whether the value exceeds the midpoint of $61/192$ and $1$. Evaluate the selected coordinate on unseen commands in that world. Also verify both extremes of additive noise of magnitude $1/8$ at the probe. The selector assumes the two specified mechanisms. A single observation cannot generally disambiguate arbitrary hidden systems.

On the 4,097-point grid in the [theorem](root_floor.md) measure maximum full-step error under command zero. Apply the eight adaptive probes to each scalar half-step network. The lower bound only applies with a nonexpansive self-map, exact repeat and real arithmetic. Evaluate the spline checks in binary64 and allow $10^{-10}$ numerical tolerance. Independently check the exact piecewise linear uniform error of all learned scalar maps at knots and preimages of knots, including saturation. Save those breakpoints and errors.

Use one family of six paired comparisons. Use the joint RMSE on both worlds, giving them equal weight. Compare the lifted **mean** against each of the scalar stable, scalar loose and three standard neural baselines. Compare the single-probe lifted forecast with the lifted mean. Report a gain if all 12 clean paired seeds are ID qualified, mean reduction is at least 10%, the paired Student 95% lower endpoint is positive, two-sided paired sign flip Holm $p<0.05$ and neither hold-interior nor long reverses direction. Missing, restarted or invalid tests remain in the family at $p=1$. Report both versions of the lookup control beside any positive findings. For withheld half measurements, the information bound is the central result. A favorable margin for an architecture using privileged structure is insufficient for an empirical claim about unrelated systems.
