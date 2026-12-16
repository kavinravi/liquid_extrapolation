# How many past controls can replace a recurrent state?

16 December 2026 UTC. Research draft. [Smooth shear model](curves.md) · [Two missing controls](curves_reads_lower.md) · [Joint lower bound](curves_reads_joint.md)

A predictor can either remember a compressed history or go back and read some inputs. In this example the remembered bits and the number of past commands it can reread have a sharp exchange rate. Their effects on noisy calibration are different. With a macroscopic number of rereads there are **two correlated forecast horizons**. Taking just the smaller of two effective precision budgets gives the wrong answer in the transition region.

## Information model

Use the [same two angles and four balanced types](curves.md#model), amplitude three, unknown smooth unit-speed velocity laws, adaptive noisy training and fresh test command sequence. The target is the noiseless scalar response. The following rules apply during prediction only.

* The reset, the type labels seen so far, the clock and the learned parameters are free. An input pulse is its vector of five real control values. The predictor gets each arriving pulse for free, and the random query only at the end. Future pulses and future types are hidden.
* At most $B$ persistent bits can pass from one step to the next. Temporary workspace within a step is unrestricted. Independent public randomness is permitted. Time and randomness cannot be used to store input-dependent information.
* In addition, the predictor can read a total of $q$ past pulse vectors by index over the **entire** trajectory, including at the final query. Every returned vector costs one read, even on a repeat. The next address may depend arbitrarily on all information available so far. Contents of unrequested vectors cannot affect control flow except through the stored bits. All already spent read counts may be given for free.
* Alternatively the $q$-read allowance can be replaced by a buffer holding exactly $\min(t,q)$ distinct unchanged earlier pulses after step $t$, in chronological order with indices. The buffer can be consulted for free and its membership can be changed when the next vector arrives, using the old buffer, bits and new input only. Both arbitrary eviction and fixed eviction are allowed. Unused slots must follow the same rule. No auxiliary marks or freedom to permute the slots are provided.

These are two separate models. In particular the first does not permit a free search for the most relevant input. The second does not permit writing a learned summary into the storage allocated to an untouched input. This distinction matters even if such a summary has just one real coordinate.

## Prediction risk

Fix $q/m\to\alpha$ with $0\le\alpha<1$. Let $h=m-q$. For the adaptive calibration budget of $N$ noisy scalars on words of length at most $L$, write
$$
 b_F=\min\left\{\frac{p}{2p+1}(\log N+2L\log s),\ p\log N\right\},\qquad b_S=\tfrac12 B\log 2 .
$$
Use $b_F=+\infty$ if the correct law is given. Use the same $\lambda,\nu$ as in the [two growth limits](mixing_spectrum.md#3-the-two-gaussian-limits).

**Proposed theorem.** Assume that on the extended real line
$$
 \frac{b_F-\lambda m}{\nu\sqrt m}\to a,\qquad
 \frac{b_S-\lambda h}{\nu\sqrt h}\to b.
$$
In each of the two models the minimax expected squared error converges to
$$
 \boxed{1-\Pr(Z_F<a,\ Z_S<b)},\qquad
 (Z_F,Z_S)\text{ standard normal marginals, jointly normal with correlation }\sqrt{1-\alpha}.
$$
For known laws the result is minimax over the possible revealed laws and is sharp even on the single known sine system for the lower bound. When both limits are finite and $\alpha>0$, the two events exclude different paths with nonzero probability.

* With known equations, retaining a fraction $\alpha$ reduces the leading working bits per command from $2\lambda/\log 2$ to $2(1-\alpha)\lambda/\log 2$. The number of bits needed to store a raw real number would be unbounded. This statement prices the number of whole original records available for rereading.
* If $q=o(m)$, the leading coefficient is unchanged. Still, $q$ of order $\sqrt m$ moves the entire transition by a constant on the normalized scale. If $q=o(\sqrt m)$ even the transition is unchanged.
* When $a=b=0$ and $q/m\to1/2$, the limiting risk is $5/8$. To see this, write $Z_F=(Z_1+Z_2)/\sqrt2$ and $Z_S=Z_2$ with independent standard normals. Both are negative in a wedge of angle $3\pi/4$, of probability $3/8$. Either single restriction on its own gives risk $1/2$.

## Upper bound

If either limit is minus infinity predict zero. Otherwise use the [calibration procedure](curves_adaptive.md) to recover the assignment and obtain an admissible estimate with uniform error at most $\operatorname{poly}(m)e^{-b_F}$ with probability tending to one, capping $b_F$ at $(\lambda+1)m$. An estimate within the class can be obtained from a finite net as in the [global sensitivity proof](curves_robust.md#a-uniformly-lipschitz-recurrent-predictor). All arithmetic on the current input and temporary quantities is free in the stated model.

Ignore the first $q$ pulses until step $q+1$. There read them all in the same step, or use the full buffer, and simulate the fitted model **without rounding** through step $q$. In temporary workspace compute also the full prefix derivative product. Round the two angles on the grid using $B-O(\log m)$ bits, and start the suffix simulation, rounding after every step. Carry two estimates of the log Frobenius norm, each with its normalized product. One starts with the prefix product. The other starts at identity at the cut. Use the [logarithmic-space diagnostic](mixing_memory.md#storing-the-derivative-in-logarithmically-many-bits), choosing the mesh exponent large. The prefix product may simply be quantized at the cut as it would be in this diagnostic. On reaching the question return the predicted response only if the two log norms are respectively below
$$
 b_F-m^{1/4},\qquad b_S-m^{1/4}.
$$
Otherwise return zero. Ignore the contents of the buffer after the cut. With $q=0$ the same procedure starts directly at reset.

Write $S_t$ for log growth along a uniform independent auxiliary direction for the fitted path. Conditional on training, the derivative matrices are independent with the exact reference distribution even when the state is rounded. Both log estimates agree with $S_m$ and $S_m-S_q$ respectively up to $O(\log m)$ with probability tending to one. For the second claim apply the segment inequalities from the memory proof to $(q,m)$, using the propagated direction at $q$ for the lower bound. Relative product errors on the suffix have the same proof after centering growth at $S_q$.

For clarity, the two sources of state error must be tracked separately. With the [segment and drawdown bounds](curves_robust.md#a-uniformly-lipschitz-recurrent-predictor), put $a_j=e^{-S_j}\|x_j-\widehat x_j\|$ in compatible lifts. For $j$ through the full path the linear terms of the expanded error recursion are bounded by a polynomial times
$$
 E=e^{-b_F}+e^{-S_q-b_S}.
$$
The first term comes from injecting field errors at all times. The second comes from injecting rounding errors starting at $q$, using $\min_{i\ge q}S_i\ge S_q-O(\log m)$. The quadratic terms are at most a polynomial times $e^{S_m}\max_{i<j}a_i^2$. On simultaneous acceptance $e^{S_m}E\le \operatorname{poly}(m)e^{-m^{1/4}}$, so the same induction as in the [tracking proof](mixing_memory.md#tracking-the-actual-error) gives a vanishing final deviation. The rejection decision is independent of the terminal query. It costs one in expectation on that event.

The normalized pair $(S_m,S_m-S_q)$ has the claimed Gaussian limit after subtracting $\lambda$ times its two lengths and scaling by $\nu$ times their square roots. Use the [martingale proof](mixing_spectrum.md#3-the-two-gaussian-limits) with different constant weights on the first $q$ and last $h$ increments. For each linear combination the conditional variance converges after scaling because the mean conditional variances converge on prefixes and on the full interval. The largest weight is $O(1/\sqrt m)$ and conditional third moments are bounded. The conditional characteristic function argument therefore applies. The shared increments give correlation $\sqrt{h/m}$. This proves the upper bound.

## Why adaptive reading cannot do better

Make a cut after $n=q+\lceil 5\log_2 m\rceil$ pulses, which is eventually before the end. Give the receiver the reset, prefix types, any $B$-bit encoding made before seeing the suffix, and the entire suffix plus query. Allow $q$ adaptive probes of the unmodified prefix even if some reads were already used. A previous read count costs at most $O(\log m)$ extra bits. The buffer alternative reduces to this game too. Specify its indices at the cut, costing $\log_2\binom n q+O(1)=O(\log^2 m)$ extra bits, read those $q$ values and continue with the suffix. Neither simulation needs access to any further prefix value. The costs in bits and shifted length are $o(\sqrt m)$.

With high probability two unread pulses belong to different runs of the held coordinate. The [two-pulse lemma](curves_reads_lower.md) bounds the high-frequency information left by **any** such pair, even if far apart. Keeping the order of quantifiers here is important. We do not assume that an unqueried pair is independent of the answer. For known laws the result follows directly. In the critical regime for both training and state uncertainty the [joint argument](curves_reads_joint.md) splits the suffix into Fourier bands. Stored bits and probes remove the high band. Remaining uncertainty in the learned function removes exactly the portion of the low band which grew too rapidly over the whole path.

## Related models

[Garg, He, Li, Papakonstantinou and Yang, CCC 2026, Section 2](https://drops.dagstuhl.de/storage/00lipics/lipics-vol383-ccc2026/html/LIPIcs.CCC.2026.41/LIPIcs.CCC.2026.41.html) analyze access to raw data with a short auxiliary sketch. They derive probe bounds using conditional min-entropy for discrete problems. Our cut gives an analogous information structure, with continuous independent pulses and a real squared loss on one random future. [Chen et al.](https://arxiv.org/abs/2606.07205) analyze the space cost of approximating attention on a stream. [Wang](https://arxiv.org/abs/2604.17935) studies a restricted cache model on pointer chasing, with a product lower bound explicitly labeled conjectural. Here the target is a physical response, and a probe reads an unchanged input. This calculation does not bound arbitrary learned key-value caches, ordinary content-based attention, or real-valued recurrent state with unlimited precision. No priority claim is made.
