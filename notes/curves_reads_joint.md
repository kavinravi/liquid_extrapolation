# Why the training and memory limits are correlated

16 December 2026 UTC. Final step in the [read and memory theorem](curves_reads.md). It is tempting to take the larger of two separate lower bounds, one from learning the law and one from encoding the prefix. For $q/m\to\alpha>0$ that argument misses a strictly positive part of the critical risk when both budgets are in their transition regions.

Use $n=q+\lceil 5\log_2 m\rceil$ and $d=m-n$. Denote the normalized limits in the statement by $a$ for the whole word and $b$ for the state since the cut. The [learning lower bound](curves_lower.md) alone suffices when $a=-\infty$ or $b=+\infty$. The [known-law lower bound](curves_reads_lower.md) suffices when $b=-\infty$ or $a=+\infty$. If $\alpha=0$ the two normal variables coincide and taking the larger lower bound suffices. It remains to treat $0<\alpha<1$ and finite $a,b$.

## Replacing only the suffix equation

Use the [hidden-direction prior](curves_lower.md#1-independent-parameters-at-fixed-speed) with the same $K,\epsilon,\tau$, shifts and revelations. Write $r=\sqrt{1-\tau^2}$. Keep the true unknown law through the cut. After the cut only, compare it with the response obtained by using the known reference curves
$$
 V^0_i(x)=\big(r\sin(x+\eta_i),r\cos(x+\eta_i),0,0,\tau\big).
$$
Condition on the shifts. Uniformly over all the hidden directions the difference in field **values** is $O(\epsilon)$. Indeed $|\beta'-1|\le C\epsilon^2K^2=O(\epsilon)$ for $p\ge2$, hence $\beta(x)-x=O(\epsilon)$ on a period. The difference in the last coordinate is at most $C\epsilon^2/\tau=O(\epsilon/K)$. Keeping the common last coordinate avoids paying an $O(\epsilon K)$ error.

The modified target $Y^0$ differs from the original noiseless response by $o(1)$ in mean square. Follow the derivative along the true path after the cut. By the [tracking estimate](mixing_memory.md#tracking-the-actual-error), initial error zero and a new forcing of size $O(\epsilon)$ per step lead to vanishing deviation with probability tending to one. To check the scale, the log growth on these $d$ steps is $\lambda d+O_p(\sqrt m)$ and $\log(1/\epsilon)=\lambda m+O(\sqrt m)$. Since $m-d$ is a positive fraction of $m$, the quadratic error induction has a linear-in-$m$ margin on the log scale. The true curve at the artificial state and the reference field there differ by $O(\epsilon)$, so the estimate only needs derivatives of the true curve. The responses are bounded. Clipping a forecast to $[-\sqrt2,\sqrt2]$ can only help, so replacing the target has vanishing effect on risk.

Averaged over the suffix, its reference response as a function of the cut state has diagonal Fourier covariance. The additional translation $\tau u_5$ only changes the phase of a multiplier. Conditional on the first two components' radius and $u_5$ the polar angle is still uniform. Therefore the power law is precisely the [earlier lattice walk](mixing_spectrum.md#2-a-walk-on-the-integer-lattice) with amplitude $3r$. It differs from the amplitude-three walk through $d$ steps by $o(1)$ in total variation, uniformly in the initial index. In fact the first two components of a uniform six-dimensional sphere point have density proportional to $(1-\|x\|^2/9)_+$ on the disk. The total variation distance to their $r$-scaled version is $O(1-r)=O(\tau^2)$. Conditional on the scaled coefficients and current frequency the same stochastic kernel assigns the shift. Tensorization or successive coupling costs $O(m\tau^2)=o(1)$. For sets of high-frequency modes, apply this statement to **total mass** before multiplying by any state dimension.

## Removing the high suffix frequencies

Let $R=\exp(B\log(2)/2+m^{1/4})$. Split the reference response into $Y^0_{<}$ and $Y^0_{>}$ according as its suffix frequency at the cut has radius at most $R$ or larger. By the [two-pulse and adaptive projection argument](curves_reads_lower.md#the-adaptive-read-argument),
$$
 \mathbb E\,gY^0_{>}=o(1)
$$
for every allowed clipped forecast. To spell out the use of the modified law, first remove the set of high modes of actual mass above $2^{-B}e^{-m^{1/4}}$ per mode. It has at most $2^Be^{m^{1/4}}$ entries. Its total mass under the original amplitude is $o(1)$ by lattice smoothing and hence under the modified law by total variation. The remaining modes satisfy the pointwise threshold directly. The argument may condition for this step on the full law, starts, training and extra revelations. None uses a continuous test pulse. The prefix good-event estimate of the two-pulse proof is uniform across the prior.

For the low part go back to the actual information in the statistical experiment. Let $\mathcal D$ include the training transcript and tape, extra revelations of the [prior argument](curves_lower.md#2-what-a-training-transcript-can-reveal), full test inputs and any independent predictor randomness. It does **not** include unknown parameters beyond those revelations. The read-limited predictor is measurable with all these data, and the unconditional target power is one. Completing the square gives
$$
 1-\mathbb E(g-Y^0)^2
 \le \mathbb E\,|\mathbb E[Y^0_{<}\mid\mathcal D]|^2+o(1).
$$
Using additional information for bounding the high correlation does not place that information in $\mathcal D$.

## The low suffix band still pays the cost of learning the prefix

Draw two independent parameter arrays from the posterior with the extra revelations. Let $z_n,z'_n$ be their respective states at the cut under the same observed controls. The uniform shift of each curve is revealed. Thus the two reference suffix maps agree. The posterior is independent of the suffix commands and query, conditional on the data available before those draws. Diagonalizing the suffix covariance and integrating out that suffix, the square of the conditional mean in the last display has expectation
$$
 \mathbb E\left[{\bf1}_{\{\|K_d\|\le R\}}\cos(K_d\cdot(z_n-z'_n))\right]+o(1),
$$
where $K_d$ is the amplitude-three frequency walk starting at the random terminal unit frequency. The total variation replacement costs $o(1)$ since the integrand is bounded by one. The walk is independent of the prefix. The double sampling identity is for real responses, equivalently one may pair opposite complex frequencies.

Let $J$ be the first run length in the prefix. Work at a fixed value $j$ of $J$ and pass to the geometric tail bound at the end. The [coupled difference-chain argument](curves_lower.md#3-turning-one-unresolved-direction-into-long-range-prediction-error) works uniformly for every bounded measurable function of the ending difference. It uses only $n\le m$ steps. After the first switch replace the evolving difference by the sine difference kernel at a total error $o(1)$. This replacement remains valid for the random Fourier wave at the cut. The posterior total variation estimate for the first selected direction is unaffected by conditioning on a fixed first run, since the types after the first one are independent. Continue the walk from $K_d$ backwards another $n-j-1$ fair steps and one forced switch. Let $Q$ be the coordinate changed by that switch, which corresponds in physical space to the coordinate moved by the initial run. As in the [single-coordinate formula](curves_lower.md#4-evaluating-the-residual-correlation), the previous display becomes
$$
 \mathbb E\left[
 {\bf1}_{\{\|K_d\|\le R\}}
 \chi\left(2\epsilon Q |\psi(U)|\,|\sin((\omega-\omega')/2)|\right)^j
 \right]+o(1).
$$
Here $U,\omega,\omega'$ are independent uniform angles and $\chi$ is the scalar control characteristic function. The first event only uses the initial $d$ steps of the same backward walk.

The [martingale argument](mixing_spectrum.md#3-the-two-gaussian-limits) with piecewise constant weights gives the joint normal limit of the standardized log radii at times $m-j-1$ and $d$. The two covariance contributions are the block of length $d$ and the remaining independent martingale increments in the covariance sense. More explicitly, the conditional variance of the sum with weights $u/(\nu\sqrt m)+v/(\nu\sqrt d)$ on the shared block and $u/(\nu\sqrt m)$ thereafter tends to $u^2+v^2+2uv\sqrt{1-\alpha}$. The bounded end corrections and almost surely summable lattice errors vanish after scaling. The single-coordinate estimate replaces the first log radius by $\log(1+|Q|)$ with $o_p(\sqrt m)$ error. No independence from the other radius is needed.

The logarithm of the positive random factor $2|\psi(U)|\,|\sin((\omega-\omega')/2)|$ divided by $\sqrt m$ tends to zero in probability. The continuous characteristic function tends to zero at infinity and is one at zero. Splitting outside a shrinking neighborhood in standardized units of each threshold and then using continuity of the normal marginals gives the limiting explained power bound
$$
 \Pr(Z_F<a,\ Z_S<b).
$$
The bounded response and geometric tail let us remove the restriction on $J$. This proves the proposed joint lower bound for both raw access models.
