# After a reversal, what should stay still?

16 December 2026 UTC · [Experiment](../configs/stick_pilot.json) · [Simulated devices](../stiction/data.py) · [Cell](../stiction/cells.py) · [Independent checks](../tests/test_stiction.py)

A brake can come to rest at different positions under the same command. An integrator can also preserve position, but here a predictor has to learn both **when to move** and **where to stop**. The test is whether it can learn this distinction from brief holds alone. All five devices in this pilot are simulations. No claim about real actuators follows directly.

## One liquid update

For a held input, let a neural network emit a target $c$, slope $a>0$ and signed offset $b$ for every hidden channel. Time is in units of .25 s. A fourth projection supplies a read gate. For each channel the inverse time constant changes with the current state even while the command is fixed.

$$
\dot h = [a|c-h|+b]_+ (c-h).
$$

Here $[\cdot]_+$ is ReLU. Write $A=a|c-h_0|$, $r=[A+b]_+$ and $J=\int_0^t e^{-|b|s}\,ds$. The gain towards $c$ is

$$
g=\frac{rJ}{1+KJ}, \qquad K=\begin{cases} A& b\ge 0\\r& b<0.\end{cases}
$$

Then $h_t=h_0+g(c-h_0)$. On a moving interval, the distance $d$ solves $\dot d=-ad^2-bd$. The reciprocal obeys $\dot{(1/d)}=a+b/d$. Solving this linear equation and rearranging gives the stated expression, including the continuous limit $J=t$ at zero offset. A stationary input state has zero gain. Distance cannot increase. For $b<0$ the infinite-time answer is the closest point to $h_0$ in $[c+b/a,c-b/a]$. For $b\ge0$ it is $c$. This distinction is learned. The interval may disappear for some inputs. The update composes exactly when a hold is split, in real arithmetic.

For a finite stack with the local keys and values used here, a strictly positive attention clock suppresses the entire prefix as the last hold tends to infinity. Its bounded query and keys give bounded score differences, while the past mass falls exponentially. The last value then depends only on the held token. With local coefficients, if each recurrent branch also has one attracting limit independent of its incoming state, an induction over the residual blocks gives identical limiting predictions on paired histories. The adaptive update removes that restriction. This argument neither bounds the forgetting time at a finite duration nor applies to arbitrary Transformers, recurrent targets or GRUs.

State-dependent time scales have a history in [liquid time-constant networks](https://arxiv.org/abs/2006.04439). The interval of equilibria is closely related to [play hysteresis and fast-slow systems](https://epubs.siam.org/doi/10.1137/17M1110584). There is prior work on [neural hysteresis operators](https://www.sciencedirect.com/science/article/pii/S0263224123015300) and [play models for magnetic materials](https://www.mdpi.com/1996-1944/16/6/2422). We make no priority claim for these ingredients. The question concerns the behavior of a particular time-constant rule in a Transformer feedforward slot.

## Interventions

The main model replaces **both** feedforward sublayers of the two-block [interval Transformer](../dwell/__init__.py). The first layer attends causally to raw embedded commands. The second uses contextual queries with local keys and values. The attention mass uses learned command-specific rates. Each branch combines its dynamic state with a learned read of the contextual residual. There is no access to a future command, the true positions or the parameters of the six hidden channels. Test the same-width alternatives.

* **Input** replaces $|c-h|$ with $|c|$. Exact zeros are still available. **Positive** replaces $b$ by $|b|+.01$. The rate can change with the state but has no stopping band. **Frozen** computes the adaptive rate once on entry to each hold. **Timeblind** sets every nonempty duration to one in the recurrent branch only. The attention clock still sees the correct duration.
* **Viscous** moves exponentially towards the nearest point of a learned interval. This admits both a state-dependent rate and a state-dependent target interpretation. **Quadratic** makes squared distance decay exponentially towards the squared radius outside the interval. **Instant** immediately projects into the interval. They test more familiar priors. All eight versions including Adaptive have the same parameter tensors and start with identical weights at a given seed.
* Compare with interval SwiGLU, affine, two-stage lag, nonlinear warp, full neural rate-and-target feedback and power GRU. Separately train **four** internal updates per command for feedback, power GRU and Frozen. These receive four times as many recurrent transitions. The attention input and the number of supervision points stay fixed. Additional models change only the last feedforward layer or remove attention altogether.
* Also compare the original Transformer variants, LSTM and GRU grafts, standalone recurrent models and three convex physical banks with fixed command centers and learned thresholds. The banks know more about the form of the dynamics, but lack the nonlinear center correction. Report a better bank even if it defeats the neural methods. A tie with simpler play dynamics would narrow any claim specific to the adaptive rule.

## Data, decision and scope

Each of four consecutive training seeds (158120–158123) determines an independent six-channel device with unknown thresholds, weights, rates, sensor poles and nonlinear center adjustments. The same coefficients apply to five responses. **Slide** has a stationary strip and exponential settling of excess distance. **Drag** squares the excess, giving slower algebraic motion. **Delayed** applies a first-order sensor to Slide. **Drift** has weak creep through the strip. **Linear** has no threshold, retaining the same command nonlinearity. The last two are specificity checks. Slide matches the Viscous law after the nonlinear change of center. None uses the exact Adaptive equation as its generator.

Train 740 models (37 specifications × 4 seeds × 5 devices), width 32, batch 32, 1,280 steps per fit. Each example starts at rest with twelve held commands lasting .1 to .25 s. Predict a single weighted observation after every hold. Evaluate at common case seed 158004. Keep ordinary examples and copies with every duration doubled or multiplied by eight. Also evaluate 192 paired reversals. Two histories share the last level and every duration but differ on the two preceding levels. Each history ends once with the familiar short duration and once with a long hold of 2, 16 or **128 s**. The longest is 512 times the largest training hold.

Let $(a,b,c,d)$ now denote the four true terminal readings in order, short plus, short minus, long plus, long minus. The primary score is terminal RMSE across all four rows of every quartet at 128 s. The following are exact lower bounds for three different restricted prediction classes. RMS averages over quartets, and also over the two components where applicable.

1. If predictions coincide on the long pair, the floor is $\mathrm{RMS}(c-d)/\sqrt{8}$, even allowing perfect short predictions.
2. If changing the last duration cannot change predictions, the floor is $\mathrm{RMS}(c-a,d-b)/2$.
3. If the effect of history cannot vary with the duration, the floor is $\mathrm{RMS}(c-d-a+b)/4$. This is the length of the projection onto $(-1,1,1,-1)$ divided by two within each quartet.

These are least-squares projections giving the restricted predictor access to all true readings. A **crossing** requires ordinary trajectory RMSE below half the zero predictor and terminal RMSE at least $10^{-6}$ below **each** floor on the same device. Count all seeds. Do not drop gate failures. Also report the long-only error, the error on half the long pair difference, and the error on the pair mean. The last two squares sum to squared long-only RMSE. On the two forgetting controls the first bound can vanish, so compare their continuous errors without requiring a crossing.

Show all models on every law, absolute errors before ratios, parameter count, training seconds and inference latency. The pilot can select candidates for fresh devices. Treat a win by Adaptive over Frozen, Positive and Input as evidence for the particular mechanism only where all three comparisons favor it. Beating an information bound is separate from outperforming other learned models or a domain-specific estimator. Do not pool the five conditions into a universal win rate. No confirmatory inference on these four seeds.
