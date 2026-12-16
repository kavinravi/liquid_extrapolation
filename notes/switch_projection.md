# How projecting small batches can shorten a forecast

15 December 2026. Research draft. [Observed proposal averages](motifs_batch.md) · [When to start averaging](motifs_window.md) · [Unknown encoders](switch_encoder.md)

Suppose a linear recurrent cell uses one dissipative generator $A_a$ per command. The state update over time $t$ is $\exp(tA_a)$. A natural training rule makes every proposed generator dissipative. When the true motion is a rotation, separately imposing that constraint on many noisy proposals can produce too much damping. Keeping the proposals until the averaging step can remedy this effect.

## A deterministic identity

For any square matrix $C$ let $S=(C+C^\top)/2$ and let $S_+,S_-$ be its positive and negative parts, both positive semidefinite, so $S=S_+-S_-$. The Euclidean projection $\Pi(C)$ onto dissipative matrices leaves the skew part and replaces $S$ by $-S_-$. Its damping per coordinate is
$$
 D(C)=-\operatorname{tr}\Pi(C)/d
 =\frac1d\operatorname{tr} S_-
 =\frac1d\max_{0\preceq P\preceq I} -\operatorname{tr}(P S).
$$
Indeed diagonalize $S$ and choose $P$ to project onto its negative eigenspace. In particular $D$ is convex. For any finite weighted average with nonnegative weights summing to one,
$$
 D\left(\sum_i w_i C_i\right)\le
 \sum_i w_i D(C_i).
$$
The right side is the damping of the average of the projected matrices, since the cone is convex. The inequality is strict unless a common maximizing $P$ works for every positive-weight proposal. Averaging before the projection preserves cancellations between apparent energy gain and apparent dissipation.

For a schedule with total time $H$ the determinant of the predicted update product is
$$
 \det \widehat U=\exp\left[-d\sum_i t_i\widehat D_{a_i}\right],
 \qquad \widehat D_a=-\operatorname{tr}(\widehat A_a)/d .
$$
This holds for every order, without any commutation assumption. Hence the estimate with projection after averaging always gives at least as large a volume at a fixed schedule. Larger volume is useful when the true volume is preserved. It does not by itself imply lower prediction error. A model can preserve volume and predict the wrong rotations.

The displayed comparison uses exactly the same proposals and weights, and just the cone constraint. An additional radial cap, rejecting some updates, changing weights adaptively between procedures and taking a new step from an already projected state can affect the comparison. The experiments include a radius cap. A [separate numerical check](../scripts/motifs_damping.py) isolates it.

## A sharp example with noise

This calculation is for a generator observation model. Each of $n$ observations reports all entries of one matrix with independent additive $N(0,\sigma^2)$ noise. Think of these as unbiased linearized estimates. It is a simpler experiment than the one-scalar prediction tasks. Fix $d\ge2$, a true skew generator $A$, and a factorization $n=mb$. Let $C_i$ be the independent means of $m$ batches of $b$ observations each. Compare
$$
 A_{\rm early}=\frac1m\sum_{i=1}^m\Pi(C_i),
 \qquad A_{\rm late}=\Pi\left(\frac1m\sum_{i=1}^m C_i\right).
$$
For a fitted generator $B$ use the RMS over coordinates and noise of the Frobenius discrepancy between $\exp(HB)$ and $\exp(HA)$. Equivalently reset to an isotropic vector and measure all terminal coordinates with equal weights. Uniformly in $A$, this RMS has orders
$$
 \begin{aligned}
 \mathcal R(A_{\rm early})&\asymp\min(1,H\sigma/\sqrt b),\\
 \mathcal R(A_{\rm late})&\asymp\min(1,H\sigma/\sqrt n).
 \end{aligned}
$$
The constants can depend on the fixed dimension. For any finite alphabet, the corresponding upper bounds extend to arbitrary schedules with one such independent experiment per command. A held command gives the lower bounds. If the observed batch size is held fixed, averaging more individually feasible proposals can leave a fixed forecast horizon even with arbitrarily many readings.

**Upper bound.** Projection is nonexpansive and fixes $A$. Apply the squared triangle inequality for a convex average, then the exponential difference formula with contractive propagators on both sides. The RMS is at most $C H$ times the appropriate noise scale. The prediction discrepancy is always at most two. For switching use the largest generator error over the fixed alphabet.

**Lower bound.** If $Z$ has independent standard normal entries, $D(A+\tau Z)=\tau D(Z)$, since the symmetric part of $A$ vanishes. The random variable $D(Z)$ is nonnegative, has finite second moment and has strictly positive mean, for example by considering an open neighborhood of $-I$. A single copy and every average of independent copies both exceed half this mean with probability bounded below, by Cauchy–Schwarz applied above that threshold. The damping of each fitted generator is therefore at least a constant times its own noise scale with constant probability.

At time $H$, the smallest singular value of the predicted map is at most the geometric mean of its singular values, $\exp(-H\widehat D)$. The true map preserves the norm of every vector. On a minimizing singular vector the discrepancy is at least $1-\exp(-H\widehat D)$. Divide by $\sqrt d$ to obtain a lower bound on normalized Frobenius error. This proves both assertions. For the projected grand mean, a matching minimax lower bound over skew generators follows by taking $A=0$ and $A'$ equal to a rotation in one plane at rate $c\min(1/H,\sigma/\sqrt n)$. The Gaussian divergence is at most a fixed small constant and the terminal separation is of the stated order.

## A limiting calculation

Orthogonal invariance of the Gaussian noise gives $\mathbb E\Pi(A+\tau Z)=A-\tau\mu I$, where $\mu=\mathbb E D(Z)>0$. For fixed $b$, as $m$ grows the early estimator converges to that shifted generator with $\tau=\sigma/\sqrt b$. At a fixed horizon its normalized RMS error tends to $1-\exp(-\tau\mu H)$ by bounded convergence. The identity also describes the limiting error across arbitrary switches when all true generators are skew and each uses the same $b,\sigma$.

The unbiased matrix experiment does not imply Gaussian, independent or centered proposals during neural training. Its role is to identify a source of bias and give a case in which that bias alone sets the forecast horizon. The numerical tests use final noisy scalar labels and repeated nonlinear fits. Their conclusions are reported separately.
