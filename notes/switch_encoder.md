# Learning the input features and the motion together

15 December 2026. Research draft. [Model and notation](switch_orders.md) · [Linear fitting with known features](switch_fit.md) · [Unknown smooth features](switch_smooth.md)

Suppose a recurrent model sees $x$ but has to **learn** the map from $x$ to the starting state. Keep the same elapsed times, orders, sensor and dynamics. Let $\mathcal H=L^2(P_X)$ and let $\Phi:\mathbb R^d\to\mathcal H$ have columns $\phi_1,\ldots,\phi_d$. The forecast as a function of a fresh input is
$$
 f(w,t)=\Phi e^{t_1 A_{a_1}}\cdots e^{t_m A_{a_m}}g=\Phi v(w,t).
$$
The functions can be nonlinear. Assume for now only that their **second moment is the identity**, i.e. $\Phi^*\Phi=I$. Two candidate models can have different features, denoted by $\Phi,\Psi$. They live in the same input space and are evaluated at the same observed $x$. The training discrepancy $\delta$ is the RMS difference of their scalar forecasts over starts, training orders and durations. The future discrepancy $\Delta_H$ is the supremum of their $\mathcal H$ distance over schedules of total duration at most $H$.

## The same orders still suffice

For rotations set $L=d-1$ and for contractions set $L=d$. Under the earlier coverage condition through $L$,
$$
 \Delta_H\le C\min(1,H^L\delta).
$$
Both this power and the coverage condition are sharp even when the common feature map is known. No smoothness, observability margin or finite dictionary is required for the **deterministic** assertion.

**Alignment.** For isometries $\Phi,\Psi$, choose an orthogonal $Q$ so that $\Phi^*\Psi Q$ is symmetric positive semidefinite. For example if the cross matrix is $U\Sigma V^\top$ take $Q=VU^\top$. In the axes of $U$, writing $a,b$ for the coordinates of $u,v$,
$$
 \|\Phi u-\Psi Qv\|^2
 =\sum_i \frac{1+\sigma_i}{2}(a_i-b_i)^2
          +\frac{1-\sigma_i}{2}(a_i+b_i)^2
 \ge \tfrac12\|u-v\|^2.                                      \tag{1}
$$
This works even with zero singular values. Rotate the second latent model by $Q^\top$ and its encoder to $\Psi Q$. In these coordinates the training discrepancy of the latent columns is at most $\sqrt2\delta$. Apply the [known-coordinate theorem](switch_orders.md) to bound the latent discrepancy at every future schedule.

**The encoder itself.** Let $D=\Phi-\Psi Q$. On the true latent trajectories $\|Dv\|$ has training RMS at most $(1+\sqrt2)\delta$ by (1) and the triangle inequality. Differentiate as in the [derivative estimate](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) to obtain $\|DA_wg\|\lesssim\delta$ through length $d-1$. The range here has dimension at most $2d$. For the [scaled orthonormal list](switch_orders.md#propagation-without-an-inverse-condition-number) $(s_i,b_i)$ this gives $\|Db_i\|\lesssim\delta/s_i$. The $i$th coordinate of the true future sensor is bounded by $C s_i H^{i-1}$. Hence the part due to the encoder is at most $C H^{d-1}\delta$. Add the latent error. The lower examples use the same isometry for both systems.

Equation (1) does not say the maps are close on the full unit ball. They can differ substantially on directions with very little weight in the data. The forecast proof pays for such directions in proportion to how far the dynamics can move into them.

## A finite dictionary gives a constructive estimator

Let $h_1,\ldots,h_D$ be a fixed bounded orthonormal dictionary for the input distribution, $D\ge d$. Assume $\Phi=h B$ for an unknown $D\times d$ matrix $B$ with $B^\top B=I$. Here $h$ maps a coefficient vector to its linear combination of functions. This includes unknown low-dimensional projections of nonlinear features. Use the same independent centered finite-variance measurement errors and uniform time boxes as in [the regression procedure](switch_fit.md).

1. Replace the known features in the moment calculations by the $D$ dictionary coordinates. The population blocks are now $B P_i X_i$, $B P_i Z_i$ and $B P_{m+1}g$. Stack them horizontally across all orders, calling the resulting matrix $F$. Let $\widehat F$ denote the sample version. Write $\eta=\|\widehat F-F\|_F$.
2. Take any $D\times d$ orthonormal matrix $U$ of leading left singular vectors of $\widehat F$, with an arbitrary orthonormal completion at a tie. Project every empirical column by $U^\top$, then run exactly the earlier $d$-dimensional regressions, giving one sensor and one generator per command.
3. The fitted encoder is $hU$. At prediction one evaluates the dictionary once at the start. The forecast uses $d$ state variables throughout.

The RMS risk for the supremum over all future schedules is at most
$$
 C\min\{1,H^L\sqrt{D/n}\}.                                    \tag{2}
$$
Here it suffices that the sum of squared dictionary values is at most a fixed multiple of $D$ uniformly in $x$, or that the signal itself has a uniform bound and each coordinate has unit second moment. In the first case use $\mathbb E_X |f(w,t)(X)|^2=\|v(w,t)\|^2\le1$ for any schedule. In either case $\mathbb E\eta^2\lesssim D/n$. The constant also depends on the fixed time tests and dynamics class.

**Why fitting a subspace works without an eigengap.** Since $F$ has rank at most $d$, $\|(I-UU^\top)F\|_F\le 2\eta$. Use (1) with $B,U$ to choose a common $Q$. For each column $Bv$ of $F$ take the approximation $UU^\top Bv$. Its matched latent vector is $Q^\top U^\top Bv$. Thus
$$
 \|U^\top\widehat F - Q B^\top F\|_F \le (1+2\sqrt2)\eta,
 \qquad
 \|(B-UQ)B^\top F\|_F \le 2(1+\sqrt2)\eta.                   \tag{3}
$$
The first inequality permits the regression proof in coordinates rotated by $Q$. That proof uses only the realized table error, hence no independent observations are needed after the singular value decomposition. It gives $O(\eta+n^{-1/2})$ latent error on the training law. The second inequality bounds $(B-UQ)X_1$ on every order because $P_1=I$. The [first-position test bound](switch_fit.md#which-test-functions-suffice) extends this estimate uniformly to $(B-UQ)v_1(t)$. The fitted and true encoders are isometries, so the deterministic theorem just proved gives (2).

If $D$ is fixed, the earlier two-point examples give the matching dependence on $n$ and $H$. Bound (2) alone can be loose for growing dictionaries. Rotation in the last observed plane and arbitrary dissipation carry different predictive costs. The [smooth-input analysis](switch_smooth.md) separates the errors of estimating the motion and the encoder.

## When normalization is a physical assumption

Suppose instead that $cI\preceq\Phi^*\Phi\preceq C I$, with fixed $0<c<1<C$, and likewise for $\Psi$. A rotation now has sharp amplification $H^d$ even though the exact coverage criterion remains **$d-1$**. A general dissipative model needs coverage through $d$ as before. Whitening unknown features can conjugate a skew generator to one that is no longer skew.

To prove the upper bound let $T=\Psi^\dagger\Phi$ using the left pseudoinverse. Its norm is bounded. Now the training RMS of $Tv-\tilde v$ and of $(\Phi-\Psi T)v$ is $O(\delta)$. The latter gives the earlier $H^{d-1}$ term. For the former, moments through $d$ imply
$$
 \|Tg-\tilde g\|\lesssim\delta,\qquad
 \|(\tilde A_a T - T A_a)b_i\|\lesssim\delta/s_i
$$
for every active $b_i$. Integrate the forcing in the second model as in the known-coordinate theorem. For rotations the [last-column lemma](switch_metric.md) supplies the same bound at index $d$ even under the shorter coverage condition. When $s_d$ is larger than a sufficiently large multiple of $\delta$, the training error of $(\Phi-\Psi T)v$ gives $\|(\Phi-\Psi T)b_i\|\lesssim\delta/s_i$ for every axis. Thus $T$ is bounded below where the lemma requires it. If $s_d$ is smaller, the final estimate follows from boundedness directly. Missing a required pattern still gives the earlier exact obstruction since the class includes known orthonormal features.

For sharpness choose a rotation chain on $d$ coordinates with alternating commands on consecutive edges. Use rate $\lambda/H$ on each edge and start the sensor at $e_1$. In the second model multiply the last edge rate by $1+\alpha$ and divide the last feature column by the same factor. The first model can use any isometry. Choose $0\le\alpha\le\alpha_0$ small enough for the feature bounds and choose $\lambda>0$ small for the speed bound. All output coefficients through degree $d-1$ agree. A path reaching the last edge for the first time at degree $d-1$ has its speed change exactly canceled by the feature change. The remaining series is $O(\alpha H^{-d})$ on bounded training times by telescoping. At the revealing word of $d-1$ steps, each of length $H/(d-1)$, the coefficient on the penultimate axis changes by
$$
 \sin(\lambda/(d-1))^{d-2}
 \left[\cos(\lambda/(d-1))-\cos((1+\alpha)\lambda/(d-1))\right]
 \gtrsim\alpha .
$$
This includes $d=2$ with an empty product. Thus the same latent rotation assumption can give a different horizon power depending on how the initial features are calibrated.

## Context

Learning a map from rich observations to a low-dimensional linear state is also important in [RichLQR](https://papers.nips.cc/paper_files/paper/2020/file/a70145bf8b173e4496b554ce57969e24-Paper.pdf). Here the input appears once at reset, there is a single scalar target after a switched experiment, and the loss concerns predictions on arbitrary future control schedules. The determinative assumption for the alignment result is equality of the feature second moments in the same physical metric in which the motion is contractive.
