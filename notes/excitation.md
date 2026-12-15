# Adaptive cancellation experiments for rounding-limited identification

14 December 2026 UTC. The [ambiguous histories](rounding.md) motivate a change to the data collection protocol. This experiment assumes the ability to reset at rest, choose a new input and repeat a trajectory. It asks how much can be inferred **within the known switched oscillator family** with noiseless measurements and rounding only. It is a different learning problem from fitting a sequence model to a fixed bank. It offers no direct intervention for a static dataset.

### Primary question

Can twelve short trajectories using 52 rounded scalar labels determine the three original binary64 parameters of the exact nonlinear equation, observing only binary32 commands and binary32 positions? Use the 12 original [nonlinear pilot-replication systems](resonance_replication.md), the 12 new [hybrid systems](driven_replication.md), a new consecutive bank of 128 system seeds 7501–7628, and all eight corners of the parameter box. Treat the 128 as the new check. Count all 160. Report point recovery separately from *certified uniqueness*, and report every abstention.

The ideal sensor rounds each exact real position directly to binary32. Use the [integer enclosure](rounding.md#independent-integer-enclosure) to validate that operation. Also repeat with our ordinary simulation using binary64 intermediate state. That sensor need not match the mathematical one when the output nearly cancels. Record whether the inferred coefficient intervals actually contain the parameters in both settings. Applying an ideal-sensor certificate to data from the second device is a deliberate misspecification test. No claim about physical sensor accuracy follows.

### Probes

From rest, give $x=1/8$ or $3/8$, followed by a zero pulse in mode $i=0$ or $1$ and a pulse in mode 0. The initial mode is 0. With no final pulse the third position is
$$
F_i(x)=-a_i x/\sqrt{1+b_i x^2},\qquad
(a_0,a_1)=(D,G),\quad b_i=\eta s_i(1+a_i).
$$
For each of the four settings do the following three independent runs. Every input depends only on the earlier **observed labels** and the prescribed design.

1. Use three commands, ending with no pulse. Record the rounded third position $c$.
2. Repeat, changing the third pulse to $-c$. Append modes 1, 0 with no pulses. The true fifth position is $z=F_1(F_i(x)-c)$. Record the rounded fifth position $v$.
3. Repeat the second experiment with fifth pulse $-v$. Record the rounded fifth position $w$.

The largest possible magnitude of the first cancellation is at most $1.5(3/8)$ before rounding. The subsequent near-zero cancellation is smaller. Use all combinations with $x=1/8,3/8$ in the code.

For a nonadaptive comparison spend the same 12 trajectories and 52 labels using six prescribed initial amplitudes $j/16$, $j=1,\dots,6$, per mode. Use three commands on the first two and five on the last four, with the same appended growing pair. All later pulses are zero. Use all six direct single-pair responses for coefficient constraints. The passive calculation does not use all possible constraints from the appended pair. Report a separate check of *all* recorded passive labels on the histories that were previously indistinguishable.

### Interval inference

Let $I(\cdot)$ contain the exact rounding cell, with both midpoints included. A direct response belongs to $I(c)$. A second observation provides $z\in I(v)$. The final observation further gives $z\in v+I(w)$. From an enclosure for $G,b_1$ propagate
$$
F_i(x)=c-\frac{z}{\sqrt{G^2-b_1 z^2}}.
$$

For two distinct amplitudes $x_i$, $s_i=x_i^2$ and $\ell_i=(x_i/F(x_i))^2$ satisfy $\ell_i=p+q s_i$ with $p=1/a^2,\ q=b/a^2$. Solve the two-point equations in intervals, intersect across all available pairs and with the original physical bounds, then recover $\eta=b_1/((1+G)\sqrt{G/D})$ and intersect with its counterpart from mode 0. Use exact rational operations with integer bounds for square roots. Use four passes for the inversion using the second labels and four more with the final ones. Also report the initial direct bounds. Repeated passes use only the initial short data, no extra measurements.

In the known binary64 family, certify a unique triple when each interval contains a single binary64 value. Verify that the returned triplet matches the true hidden parameters as a separate experiment check. Otherwise report an unresolved estimate or contradiction. The experiment uses the rounding-cell assumption explicitly and near-zero readings are informative under that assumption. With additive measurement noise, drift between resets or insufficient actuator resolution, the same intervals need not cover the true law.
