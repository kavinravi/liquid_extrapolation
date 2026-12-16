# Where in the sequence does memory matter?

16 December 2026 UTC. Proof draft. [Model](curves.md) · [Indexed reads](curves_reads.md) · [Cost of storing the state over time](curves_storage.md)

The original bit limit holds the available storage fixed throughout a forecast. A system that can release memory over time faces a different question. It might be easy to answer **each** intermediate state question in isolation but hard to maintain accuracy for a whole trajectory. Here every trajectory is scored once, on the same terminal question.

## Result for a prescribed schedule

Use the [indexed read model](curves_reads.md#information-model) with at most $q$ total lookups, $q/m\to\alpha<1$, and free access to the reset and past types. Set $T=1-\alpha$. Specify the deterministic number of persistent bits $B_t$ after command $t$ and before seeing the next command or the terminal question. Write $b_t=B_t(\log 2)/2$. For $t\le q$ the allowance may even be zero. Assume $c$ is continuous on $[0,1]$ with $c(0)>0$ and, uniformly for $q<t\le m$,
$$
 b_t=\lambda(m-t)+\nu\sqrt m\,c((m-t)/m)+o(\sqrt m).
$$
As [before](curves_reads.md#prediction-risk) write $a=\lim (b_F-\lambda m)/(\nu\sqrt m)$ for the normalized precision of calibration. This includes $a=+\infty$ for a revealed equation.

**Proposed theorem.** For a standard Brownian motion $W$ the limiting minimax mean squared error is
$$
 1-\Pr\left\{W_1<a,\quad W_s<c(s)\ \text{for all }0\le s\le T\right\}.       \tag{1}
$$
A second version has no rereads, $T=1$, and input-dependent affine transitions between real states of dimensions $r_t$, with affine output. Give it an arbitrary initial encoding of dimension $r_0$ and no further direct access to the start. Require the same schedule including $t=0$ with $b_t=(\log r_t)/2$. Its limiting risk is also (1). The coefficients at each step may depend on the arriving input and the step. In particular, the number of transition parameters is unrestricted. The result does not charge for temporary arithmetic.

A buffer keeping the first $q$ pulses in their original positions also satisfies the first theorem. The proof for a variable schedule does **not** cover free arbitrary eviction. Far beyond step $q$, just the choice of membership can itself encode many bits.

### Constant margin

For known equations and $c(s)=d>0$ the risk is $2[1-\Phi(d/\sqrt T)]$. At $T=1$ with unknown equations, explained power is $\Phi(a)-\Phi(a-2d)$ if $a<d$, and $2\Phi(d)-1$ otherwise. Indeed paths reaching $d$ and ending below $a<d$ are equinumerous in probability with paths ending above $2d-a$ by reflecting the increments after first contact. This also gives the first formula with Brownian scaling. With $T=1$, known equations and margin one, the risk is about .317. A **single** storage restriction at the initial time with the same margin costs about .159.

## Growth along all suffixes

Let $S_i$ be growth along the auxiliary direction of the [tracking argument](mixing_memory.md#a-bound-for-all-error-injections-on-the-same-path). The two functions on the mesh $s=j/m$,
$$
 \frac{S_m-S_{m-j}-\lambda j}{\nu\sqrt m},\qquad
 \frac{\log\|K_j\|-\lambda j}{\nu\sqrt m},
$$
each extended linearly, separately converge in distribution in the uniform topology to standard Brownian motion. The walk $K$ begins at the terminal query frequency. No assertion about their joint law is needed.

For either **forward** process use the martingale representation in [the growth proof](mixing_spectrum.md#3-the-two-gaussian-limits). The maximal difference from the martingale after centering is $O_p(1)$ before division, since the corrector is bounded and the approximation errors are absolutely summable almost surely. A fixed linear combination of values uses piecewise constant weights on increments. Applying the characteristic function calculation with those weights gives the Brownian finite-dimensional laws. The averaged conditional variances converge on each nontrivial interval by subtraction of prefix limits.

For tightness the martingale differences have conditionally bounded fourth moments by the [increment comparison](mixing_spectrum.md#accuracy-of-the-continuous-approximation). A block sum of $h$ successive differences has fourth moment at most $C h^2$. Expand its fourth power one step at a time. The term with a single new difference has zero mean. The remaining increases are bounded by a constant times one plus the second moment of the preceding block sum, which grows at most linearly. By the fourth moment maximal inequality this estimate also bounds the fourth moment of the maximum partial block sum in absolute value, after changing $C$. On blocks of $\lceil\delta m\rceil$ terms a union bound over the blocks makes the probability of any block excursion greater than $\epsilon\sqrt m$ at most $C(\delta+1/m)/\epsilon^4$. Adjacent blocks suffice for the modulus of continuity. This proves tightness. Reversing the increments of the continuous limit preserves the Brownian law, giving the first process displayed above.

There is no ambiguity at contact in (1). On $[\eta,T]$ for fixed $\eta>0$ the supremum of $W_s-c(s)$ is a sum of $W_\eta$ and an independent random variable. It has no atoms. If the supremum on the full interval equals zero it must be attained away from zero since $c(0)>0$. Take a countable union over $\eta$ tending to zero. The final coordinate also has a continuous distribution.

## A running minimum suffices

When $a=-\infty$ the zero forecast is optimal by the [learning lower bound](curves_lower.md). Otherwise learn a field in the class with uniform error at most $m^C e^{-b_F}$ on a high-probability event, capping $b_F$ at $(\lambda+1)m$. Use the [same construction](curves_reads.md#upper-bound) for computing the entire simulated prefix through command $q+1$ in temporary workspace. Charge the $q$ rereads there. Only round the state **after** this computation. Thereafter round after every update. The affine construction instead starts at the reset, including that rounding.

Carry estimates $\widehat S_i$ of the log Frobenius norm of the full derivative product and retain one more rounded scalar
$$
 U_t=\min_{q<i\le t}\{\widehat S_i+b_i\}.
$$
Include $i=0$ for the affine version. Reserve $O(\log m)$ bits in total using [the small derivative calculation](mixing_memory.md#storing-the-derivative-in-logarithmically-many-bits) and mesh $1/m$ for the minimum. The log estimates differ from $S_i$ by at most $O(\log m)$ simultaneously with probability tending to one. The schedule is at least a positive constant times $\sqrt m$ everywhere that these bits are needed, by positivity of $c$ near zero and the linear term elsewhere. Use the remaining storage equally for the two angles. Return the simulated answer only if
$$
 \widehat S_m<\min\{U_m,b_F\}-m^{1/4}.
$$
Return zero otherwise. The timing and schedule are fixed in advance. The affine version represents each of the at most $2^{\lfloor\log_2 r_t\rfloor}$ possible stored strings by one basis vector. Rectangular transition matrices implement the deterministic updates and a linear map implements the terminal response.

On the common [segment event](mixing_memory.md#a-bound-for-all-error-injections-on-the-same-path) the scaled deviation at any step $j$ obeys
$$
 e^{-S_j}\|x_j-\widehat x_j\|
 \le m^C\left(E+e^{S_m}\max_{i<j}(e^{-S_i}\|x_i-\widehat x_i\|)^2\right),\qquad
 E=e^{-b_F}+\max_i e^{-S_i-b_i}.
$$
The maximum in $E$ only spans rounding times. This follows by summing all the linear injections, each scaled by $e^{-S_i}$, and the quadratic Taylor remainders as in [tracking](mixing_memory.md#tracking-the-actual-error). Polynomial factors absorb the reserved bits. On acceptance $e^{S_m}E\le m^{C'}e^{-m^{1/4}}$, enough for induction with bound $2m^C E$. Consequently the accepted error tends to zero in probability. The independent terminal question costs exactly one in expectation on rejection. The growth limit and absence of a contact atom prove the upper bound. A mesh endpoint differing from $T$ by $o(1)$ makes no difference by tightness.

## A lower bound at several cuts simultaneously

Fix any finite list of cuts $t$ with $(m-t)/m\to s\in(0,T)$ at each one and
$$
 (b_t-\lambda(m-t))/(\nu\sqrt m)\to d_s.
$$
Allow different thresholds if two limits $s$ coincide. The individual limits can be infinite. The proof will bound explained power by
$$
 \Pr\{W_1<a,\ W_s<d_s\ \text{at every listed cut}\}+o(1).               \tag{2}
$$
Take distinct integer cuts and sort them in time for each $m$. To simplify notation drop thresholds tending to positive infinity. If there are none the learning bound suffices. For $a=+\infty$ take the known sine law. For finite $a$ use the [same posterior lower bound](curves_reads_joint.md#replacing-only-the-suffix-equation), keeping the true equation up to the earliest listed cut $n$ and the reference sine with common shift thereafter. This replacement costs $o(1)$ in mean square because $n$ is at least a positive fraction of $m$. In both cases restrict to predictors with bounded joint second moment. The clipped forecast suffices for the bit model. In the affine case any sequence approaching an optimum has uniformly bounded second moment by the triangle inequality and the zero competitor. No clipping of an affine output is used.

Start at the terminal question and propagate the response **backwards** as a function of the state by composing with the successive known suffix maps. At each listed cut, just before propagating further, split the remaining Fourier expansion at radius
$$
 R_t=\exp(b_t+m^{1/4}).
$$
Remove the strictly higher part and continue with the lower part. By linearity, the sum of every removed response evaluated on its corresponding forward state and the last remaining response evaluated at $n$ is the modified target. This identity does not assume that the forward predictor ever computes a Fourier expansion.

At each split the future-averaged second moment is diagonal and its weights are the probabilities of the associated frequency walk surviving the **previous** cuts and arriving at a particular mode. This follows inductively by diagonal projection and [one more independent command](mixing_spectrum.md#2-a-walk-on-the-integer-lattice). They are bounded above mode by mode by the corresponding unfiltered weights. The [modified amplitude](curves_reads_joint.md#replacing-only-the-suffix-equation) changes the law of the whole walk by $o(1)$ in total variation. This estimate is used on total mass of sets, without multiplying the error by a state dimension.

At each cut the correlation of the actual forecast with the removed part is $o(1)$.

* In the bit model, grant the predictor any message of $B_t$ bits plus $O(\log m)$ bits for the previous count of reads. With all suffix inputs it can simulate its remaining computations by using at most $q$ prefix lookups. Here $t-q$ grows linearly. Use the [two missing pulses argument](curves_reads_lower.md) with this longer prefix, since the good event has a bound uniform over prefix lengths and any run has length $O(\log m)$ with high probability. The prefix now has two sorts of curves. The reference curve after $n$ has derivative norm $r=\sqrt{1-\tau^2}$, eventually between $1/2$ and one. The slope densities stay uniformly bounded, the derivatives remain uniformly Lipschitz and the negative exponential moment bound is uniform by the strictly positive mean argument over amplitudes in $[3/2,3]$. Thus the direction smoothing, run, segment and distortion estimates there hold unchanged, including when a deleted pulse precedes the change of law. The prefix maps at a cut remain independent of subsequent commands conditional on the system and training. Remove first the exceptional high modes of power over $2^{-B_t}\exp(-m^{1/4})$. The bound on their number and [frequency smoothing](mixing_spectrum.md#4-spreading-mass-around-each-large-radius) give $o(1)$ total power. Equation (4) of the two-pulse argument handles all other removed modes.
* In the affine model fix the law, training, independent randomness and prefix commands. As functions of the uniform start, all possible forecasts belong to a single space spanned by the $r_t$ stored coordinates and the constant. Each prefix dynamics map, including the modified one, preserves area. Pullback of the Fourier basis from the cut to the start therefore preserves orthonormality. The expected squared norm of the projection of the removed part onto the stored space is at most the power in $r_t+1$ modes by diagonality. This tends to zero by the same smoothing bound. Cauchy–Schwarz gives vanishing correlation in joint $L^2$. This argument also allows unbounded affine transition norms.

Only a fixed number of errors have been added. For a known equation the squared norm of the last surviving response is the probability of meeting all cut thresholds along the frequency walk. Completing the square bounds explained power by that probability plus $o(1)$. For a learned equation first condition this last response on the full training transcript, extra revelations and all test inputs. The [two posterior copies argument](curves_reads_joint.md#the-low-suffix-band-still-pays-the-cost-of-learning-the-prefix) now has exactly the same form with the one indicator replaced by
$$
 \prod_{t\ \mathrm{listed}}{\bf1}_{\{\|K_{m-t}\|\le R_t\}} .
$$
All its factors are determined by the walk through $m-n$, independently of the prefix. Use the same bounded difference test, continue that walk through the first switch and apply the single-coordinate estimate. The joint growth limit above gives (2) because the finitely many threshold equalities have probability zero. This uses the endpoint **of the same walk** for the calibration condition.

Finally use larger finite lists from a dense set in $(0,T)$, taking the limit in $m$ first. Continuity of paths, the schedule and the no-contact property yield (1). The argument prices restrictions all along the path without adding separate risks or assuming independent errors at successive times.
