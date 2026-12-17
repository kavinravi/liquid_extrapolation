# From trained weights to a guarantee for arbitrary words

17 December 2026 UTC · [Pilot](peak_pilot.md) · [Comparator theorem](peak_bound.md) · [Enclosures](../scripts/peak_intervals.py) · [Propagation](../scripts/peak_reach.py) · [Measurement](../scripts/peak_export.py) · [Tables](../scripts/peak_verify.py)

Before training, specify three tests on **all** 320 local and direct fits with a moving stationary interval. Use Adaptive, Free, Viscous and Instant in the Transformer at one, four and eight channels and without the Transformer at one and eight. Each uses eight seeds on both Slide and Drag. Preserve the [pilot's finite endpoints, comparator, ordinary gate and margin](peak_pilot.md#what-changes) as the empirical test. These additional checks ask how far its conclusion can be extended. A conservative upper bound above the threshold leaves the question open.

## Quantifiers

Hold the learned weights fixed and interpret their binary32 entries as real numbers. Use the real activation functions and decimal constants of the model. Start at zero and compare the readout to the ideal position $y$, updated by projection onto $[x,x+1]$. We check the equation represented by the trained weights. Finite precision arithmetic over arbitrary lengths is outside this guarantee. For the empirical comparison retain the float32 predictions, their GPU replay and an independent CPU double precision check. No optimizer or fitting routine runs during verification.

1. **Specific words.** Use every endpoint in each of the two paired panels, including reversals. Bound worst absolute error over a box of perturbations applied once to the terminal state. Use radius 1/32 on Four or 1/64 on Eight. Only count a comparison on a panel if the fitted model has no more than the designated number of channels.
2. **Any word on the grid.** Use any finite sequence, possibly empty, of the 19 signed commands $j/9$ for $j=-9,\ldots,9$. Each command uses the exact two stored float32 readings and setting from Eight. Durations may vary independently in $[16,\infty)$. Append five identical neutral commands with both readings and setting zero and duration 16. Evaluate at the end. This includes all of Eight and all sequences of the long-pulse construction with sufficiently many neutral tokens. Report clean error and the same readout perturbation of 1/64 per coordinate.
3. **Continuous commands and nuisance.** Allow arbitrary independent $x,u\in[-1,1]$ at every step, and either mode. Use the stored binary64 mixing matrix $B$ for the seed, with sensor readings $(x,u)B$ and arbitrary additive errors of at most $2^{-22}$ per reading. This includes the small rounding errors in storing the mixed voltages. Use the same duration range, same five neutral commands at the end and same two perturbation choices. The ideal here uses the latent command $x$, independent of sensor error. The training simulator instead inverts stored voltages and integrates finite transients.

The arbitrary-word clean test is especially informative. If its worst error is strictly below $1/18$, [the limiting theorem](peak_bound.md#the-long-pulse-bound) rules out that accuracy for every bank of eight independent input-only relaxations with a continuous decoder, including any fixed finite window of preprocessing. It needs no readout noise or fixed upper bound on gain. For the specific finite words use the perturbation argument only with current-input coefficients. A windowed coefficient network would require guards between events too. These comparisons do not rule out additional persistent paths, unrestricted attention, a coupled recurrent model or a hard projection.

## Enclosing one update

Let $s$ be the two sensor readings. For one coordinate put $c=\tfrac12+w^\top s$, with learned radius $r$, speed $\nu$ and motion coefficients as in [the pilot](peak_pilot.md#feedforward-replacements). Let $L,U$ be $c-r,c+r$, each clipped into $[0,1]$. In the program $c$ is first clamped to $[-r,1+r]$. This gives the same clipped endpoints. In particular a command above the upper end of that range drives toward 1 from below. For Viscous, Free and Adaptive, the remaining gap to the nearest endpoint outside the strip is

$$
e(t)=\frac{e(0)\exp(-\nu t)}{1+\eta e(0)(1-\exp(-\nu t))}
$$

with $\eta=0$, learned nonnegative curvature or $1/r$ respectively. For Adaptive this follows directly from the hidden-state rate $\max(0,(\nu/r)|c-z|-\nu)$. The implementation's small-argument series never applies since $\nu t>3.2$. Instant has no remaining gap. Set $\rho=\exp(-16\nu)$ or zero for Instant. The fraction of the initial gap remaining after an allowed command is between zero and $\rho$.

Write $P(z;l,h)$ for clipping to the interval $[l,h]$. Every new coordinate $z'$ satisfies

$$
 P(z;(1-\rho)L,U)\ \le z'\le\
 P(z;L,(1-\rho)U+\rho).
$$

For example, below $L$ the new value is at least $L-\rho(L-z)$ and at most $L$. The lower estimate dominates both $z$ and $(1-\rho)L$. Above $U$ use $z\le1$ in the symmetric argument. Inside the interval both projections give $z$.

Round the two arguments defining the lower projection down and the upper ones up on a grid of unit $2^{-26}$. This enclosure is monotone in the incoming value. Each bounding projection is idempotent, so repeated identical letters need only one application to each endpoint. The true dynamics may still be settling.

## From one step to every length

For a specified sequence propagate two endpoints per channel. Initialize both at zero. Compare each final prediction interval to the known ideal level. Verify that each generated command, both signs of the probe and the five neutral tokens agree with the experiment.

On the discrete grid, the ideal system has ten possible states. For each state $k/9$ and each channel, store an interval enclosing every corresponding memory value. Only $k=0$ is reachable at the start and its initial value is zero. For each $j=-9,\ldots,9$ apply the two projections to the current endpoints. At the destination $k'=P(k;j,j+9)$ enlarge its interval just enough to include both endpoints. Iterate to a fixed point. Every endpoint is either zero or one of the finitely many stored clamp boundaries. Each interval only expands, so this terminates. Verify the zero initialization and all 190 transitions per channel at the fixed point. Induction gives containment for any finite sequence. Now process the five neutral commands, which can only tighten the invariant at each ideal level.

For continuous inputs first bound the absolute error in the learned direction by

$$
D=|B_{0,:}w-1|+|B_{1,:}w|+2^{-22}\|w\|_1.
$$

Apply the same linear calculation to each coefficient logit without subtracting one, allowing the full range of the mode term. Use monotonicity to bound $|r-1/2|$ by $R$ and $\rho$ by $\rho_*$ throughout the domain. Put $\Delta=\min(1,D+R+\rho_*)$. Both endpoints of each bounding projection differ from their ideal counterparts, after clipping the latter to $[0,1]$, by at most $\Delta$. The clamp is 1-Lipschitz in its three arguments under the maximum norm. Inductively $|z-y|\le\Delta$ after *every* command. There is no sum growing with the length of the input. This step loses some precision if channels compensate for one another or their error peaks at different commands.

## Terminal readout

At the final position all attention values within each head agree. The last three outputs of the first block each saw a three-token window containing only neutral commands. Its feedforward sublayer is pointwise. Consequently the last token of the second attention also mixes identical values. The only remaining history dependence comes from the stored channels. Evaluate the embedding, value and output projections, layer norms, SwiGLU, readout gate and head to enclose the intercept $A$ and effective weights $W$. For Direct use the linear head alone. The readout is

$$
A+\sum_i W_i(z_i+\xi_i),\qquad |\xi_i|\le\epsilon.
$$

Take the extreme products over the endpoints of the weight and disturbed-state intervals. Use the resulting error on both sides of the ideal target. For continuous inputs maximize over $0\le y\le 1$ using $z_i\in[\max(0,y-\Delta_i),\min(1,y+\Delta_i)]$. Only $0,1,\Delta_i,1-\Delta_i$ are needed for all channels combined. Between successive breakpoints each choice of product corners gives an affine signed error, whose maximum is at an endpoint.

Use integer and rational operations. [The exponential bound](../scripts/simplex_certificate.py) brackets $e^{-x}$, $x\ge0$, by $(1-x/2^{64})^{2^{64}}$ and $(1+x/2^{64})^{-2^{64}}$ with directed rounding at each square. The argument range is checked. For speed logit $v$ use $\rho=e^{-3.2}/(1+e^v)^{24}$, checking $v<20$ to stay on the smooth branch of softplus. The square root uses the [integer square-root enclosure](../scripts/excitation.py). The integer tables include all per-command projection pairs, the continuous deviations and the readout intervals. Pass decisions use exact rational arithmetic and a strict margin of .00001. CSV upper bounds are rounded up to 12 decimal places.

## Measuring the mechanism

For **every** Adaptive fit, keep all trained weights and replace the motion law across the entire history. Try Input, Positive, Frozen, Timeblind, Viscous and Instant from the [same pilot](peak_pilot.md#feedforward-replacements). Viscous retains the same stationary interval while removing the quadratic term. Instant retains the learned interval while skipping the transient entirely. These distinguish the effect of stopping from the particular motion up to the stop. No intervention provides additional training. An error after intervention is a sensitivity of this fit. The separately trained controls are the test of whether an alternative can learn the same skill.

The double precision program computes memory on full inputs and attention only on the last five commands for the two long panels. Tests compare this with the full model for every terminal endpoint and perturbation sign. Require maximum discrepancy under .0002 against the saved GPU forecasts across the four ordinary or shifted panels and both endpoint probes before any intervention. Keep every changed trajectory and every signed endpoint on ML2. Recompute and verify each array. Preserve the study and trial identities, code hashes, file hashes, CPU times, per-fit changes and certified intervals. The summary check uses [peak_verify.py](../scripts/peak_verify.py) and requires no private model weights.
