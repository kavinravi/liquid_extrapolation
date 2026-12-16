# Noisy training with a budget of distinct words

15 December 2026. [Model, design and deterministic bounds](count_design.md)

This result concerns one very simple autonomous motion and its token-dependent alternative. It distinguishes a **word budget** from a **sample budget**. Sampling new initial conditions at the same word spends only the second budget.

## Result

There are $d$ commands. The chosen design fixes $N$ training records in advance, using at most $m$ different words of lengths between one and $K$. Each record has a fresh uniform starting phase $x\in[0,1)$, an independent uniform per-token duration $t\in[1,2]$ shared within the record, known counts $n$, and a single real measurement

$$
 Y=A\cos 2\pi\big(x+\phi+n\cdot b+t n\cdot v\big)+\xi,\qquad
 \xi\sim\mathcal N(0,1).
$$

All noise variables are independent of the inputs and one another. The amplitude $0\le A\le1$, phases $\phi,b_j$ modulo one and rates $|v_j|\le1$ are unknown. A test word has counts $n$ and total times $T$, with each individual duration between zero and two. Predict its noiseless sensor value at a new independent uniform start. Use root mean square over the training data and new start, then the supremum over test words of lengths $1,\dots,H$ and parameters. Allow arbitrary estimators, including those that never estimate trajectories.

Let $2\le K\le H$ and set

$$
 B=\min(m,1+\log H),\qquad
 S=\begin{cases}
 H^{d/(m-1)} & \text{if training words are unrestricted},\\
 \max(H^{d/(m-1)},H^{1/\lfloor m/d\rfloor})&\text{if each training word holds one command}.
 \end{cases}
$$

**Theorem.** With $m\ge d+1$, the minimax error optimized over the design has order

$$
 \boxed{\displaystyle
 \min\left(1,\frac{1}{\sqrt N}\max\{H/K,\sqrt B\, S\}\right)}
 \tag{1}
$$

with constants depending only on $d$. With fewer words the risk is bounded below by a positive constant. All lower bounds require only pure test words. In particular, taking as many training lengths as desired at $K=H$ still leaves a $\sqrt{\log H}$ factor in the worst case. The amplitude may be small. This is not a result conditional on a strong signal, and it does not cover label noise that vanishes with the number of samples.

## Lower bounds

We give details because multiplying a deterministic transfer constant by a rowwise regression bound gives the wrong answer when $H/K$ dominates.

1. **Local displacement.** Compare a unit-amplitude model with zero offsets and rates to one with every offset increased by $c\min(1/H,1/(K\sqrt N))$. The training relative entropy is at most $2\pi^2 c^2$ and a length-$H$ test has RMS separation of order $\min(1,H/(K\sqrt N))$. Use binary testing. With $m\le d$, use an exact nonidentifiable phase from the [character criterion](count_design.md#exact-criterion-for-one-query), multiplying the phase by an integer to get at least a quarter turn at a pure query.
2. **Many distant predictions with similar training signals.** Use the $H^d$ values of $b$ with coordinates multiples of $1/H$, rates zero, and $\phi=-n_1\cdot b$ where $n_1$ is any first training row. If there are $l$ distinct rows, the training turns are in $l-1\le m-1$ circles after dropping the first. Any two distinct candidates have integrated squared test separation at least $A^2/d$ on the uniform distribution over pure commands and lengths $1,\dots,H$. For a differing coordinate the mean complex exponential over those lengths vanishes. Integration over $x$ gives the claim. Thus the average test loss, and hence also its supremum **outside** the expectation, can be used for testing.

For precision, take an integer $D=\lceil\exp(c_d B)\rceil$ with $c_d>0$ small enough that $2\le D\le H^d$. Divide each training circle into
$\lfloor(H^d/D)^{1/(m-1)}\rfloor$
equal intervals. One box contains at least $D$ parameter points, and the side length is at most $C_d H^{-d/(m-1)}$ since $B/(m-1)\le2$. The largest pairwise relative entropy over this box is at most $C'_d N A^2 H^{-2d/(m-1)}$, regardless of the allocation. Set
$A=c'_d\min(1,\sqrt{B/N}\,H^{d/(m-1)})$.
Fano's inequality, or binary testing for bounded $B$, proves the second lower bound. This is a packing of **functions** on a finite mixture of test words. Nearest-neighbor decoding uses the integrated loss on that mixture.

3. **A sparsely observed command.** For pure training one command occurs at at most $q=\lfloor m/d\rfloor$ lengths. Set all other phases and $\phi$ to zero and vary only this command on the same grid. The $H$ choices are separated over its pure lengths. Apply the box argument in $q$ dimensions with $H$ choices and $D=\lceil\exp(c_d B)\rceil\le H$. The inequality $B/q\le 2d$ gives the extra term in $S$.

## Upper bound

Use $M=\min(m,\max(d+1,\lceil 1+\log H\rceil))$ allowed rows in the constructions of [the deterministic theorem](count_design.md#optimal-choice-of-training-words). Recomputing $S$ at $M$ increases it by at most a constant depending on $d$, and $M\lesssim_d B$. We state explicitly the three properties needed from those constructions. Write $p_i$ for the design masses and put $P\asymp_d H/\max(H/K,S)$. At bounded scales use $P=1$ as there.

* All words have length $O_d(P)$, and individual masses are at least $c_d/M$, with a fixed number of anchors of masses at least $c_d$. Among anchors there are $d$ linearly independent count rows with inverse norm $O_d(1/P)$.
* There are $d+1$ anchor rows $r_i=(1,n_i)$ forming an invertible integer matrix $L$. If real errors $e$ on these rows are corrected by $(a,z)=L^{-1}e$, then $|a|+P|z|\le C_d |e|$. For the pure designs take the length-one row of command one and a long row on every command. For the unrestricted design subtract its first row from every other anchor. At bounded scales use one and two tokens as in the proof.
* If $L(a,z)$ is integer but $(a,z)$ is nonzero on the torus, the weighted RMS of $\|a+n_i\cdot z\|_{\mathbb T}$ is at least $c_d/S$. To check the **scale** here, use the residue separation estimates in the constructions with the scale $P$ capped by $K$. In the unrestricted case the lower bound is $c_d P^{-d/(M-d-1)}$ when $M>d+1$. In the two pure designs it is $c_d P^{-1/(q'-1)}$ if $M=dq'+r$, $r>0$, $q'>1$, and $c_d P^{-1/(q'-1-1/d)}$ for $r=0$ with positive denominator. These are all at least $c'_d/S$ by $P\lesssim_d H/S$. The selected anchor equations make the relevant residue grid exact. When some other anchor is needed, a weighted distance below the threshold puts that anchor inside the tolerance used in the proof. For the bounded-scale design $L$ is unimodular and this property is vacuous.

If the claimed rate exceeds a small constant use the zero forecast. Otherwise $N$ is at least a sufficiently large multiple of $M$. Allocate records in proportions $p_i$ up to rounding, retaining at least a fixed fraction for each of the following independent stages. This costs no extra words.

### Estimating the rates from anchor rows

Put $e(u)=\exp(2\pi i u)$ and $Z=2Y e(-x)$. On one row,
$\mathbb E[Z\mid t]=F e(\omega t)$ where $F=A e(\phi+n\cdot b)$ and $\omega=n\cdot v$. Real and imaginary parts are uniformly sub-Gaussian after centering, also after multiplication by a bounded phase or an indicator.

Estimate $\omega$ on each of the $d$ independent count anchors. We claim

$$
 A^2\,\mathbb E\min(1,|\widehat\omega-\omega|^2)\lesssim_d N^{-1}
 \quad\text{if}\quad A\ge C_d\sqrt{(1+\log H)/N}.\tag{2}
$$

First maximize the modulus of the sample average of $Z e(-u t)$ on a grid of spacing $1/64$ covering $[-H,H]$. The population modulus is $A|\operatorname{sinc}(\omega-u)|$. Within $1/64$ the sinc is larger than .999. Outside $1/8$ its absolute value is less than .975, by monotonicity through the first zero and the bound on the remaining lobes. With probability at least $1-C H\exp(-c_d N A^2)$ the chosen $u$ is within $1/8$. This exceptional probability times $A^2$ is $O_d(1/N)$ under (2)'s signal condition.

On independent records of this row form the two sample averages of $2Z e(-u t)$ times the indicators of $[1,3/2)$ and $[3/2,2]$, respectively. Their conditional means are

$$
 F\operatorname{sinc}((\omega-u)/2)\,
 e((\omega-u)t_j),\qquad t_j=5/4,7/4.
$$

On successful localization, the phase difference in turns is $(\omega-u)/2$, within $1/16$ of zero. Add twice the estimated principal difference to $u$. Both conditional means have magnitude at least $.99 A$. If the sample errors are below $.1 A$ the phase error is bounded by a constant times their sum divided by $A$, with no wrap ambiguity. Otherwise use the truncated loss in (2) and Markov's inequality. The two sample means have mean squared error $O_d(1/N)$, which proves (2).

Invert these count rows to obtain $\hat v$. On any training word,
$A^2\mathbb E\min(1,|n_i\cdot(\hat v-v)|^2)\lesssim_d1/N$.
For a test with at most $H$ tokens the corresponding bound for $T$ is $O_d((H/P)^2/N)$, by the inverse norm and the fixed number of anchors.

### Picking among phase solutions

On new records estimate $F_i$ for every word by averaging $Z e(-t n_i\cdot\hat v)$. Write $E_i=|\widehat F_i-F_i|$. Under the signal condition,

$$
 \mathbb E E_i^2\lesssim_d 1/(N p_i),\qquad
 \mathbb E \sum p_i E_i^2\lesssim_d M/N.
$$

This follows by conditional sampling error and the preceding rate bound. Let $\widehat\psi_i$ be the phases of these averages, arbitrary at zero. Always
$A\|\widehat\psi_i-(\phi+n_i\cdot b)\|_{\mathbb T}\le C E_i$.
Use the modulus of one anchor estimate as $\widehat A$, clipped to $[0,1]$.

Solve the $d+1$ equations on the selected anchors modulo one. Among their finitely many torus solutions choose one minimizing the weighted sum of squared circular residuals on all rows. One feasible solution is the true parameter shifted by $L^{-1}$ times the principal phase errors on those anchors. Its amplitude-scaled phase errors on **all** training rows are at most $C_d$ times the largest anchor error. At a test they are at most this quantity times $H/P$. If another solution is chosen, the triangle inequality and the separation property imply

$$
 A^2\,{\bf1}\{\text{different solution}\}\lesssim_d S^2 \sum_i p_i E_i^2 .
$$

Here the right side controls even the anchor errors since each selected anchor has constant weight. This is the step that avoids multiplying the local rate by $\sqrt M$. Combining the amplitude error, the continuous correction, the possibility of an incorrect discrete choice and the error in the rates gives mean squared error $O_d(((H/P)^2+M S^2)/N)$.

Finally, at smaller amplitudes the same algorithm is safe without knowing that the signal is small. Conditional on any first-stage estimate the fresh anchor average has mean of modulus at most $A$ and variance $O_d(1/N)$. Thus the expected squared prediction error is $O_d(A^2+1/N)$. Since $B S^2\gtrsim_d1+\log H$, this also meets (1). This proves the theorem.

The estimator uses potentially expensive enumeration and is a proof of statistical attainability. Time and memory are separate questions. An unknown number of harmonics, smooth nonparametric sensors, a single trajectory replacing independent starts and noncommuting commands are outside this theorem.
