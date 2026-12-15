# Identical coarse responses can hide different memory requirements

14 December 2026 UTC. A development example connecting [the two-coordinate lift](root_floor.md), [sampling aliases](aliasing.md) and the [information in a block of commands](pulse_blocks.md). It tests how much of the past must cross a time boundary. Both systems below have **strictly contracting continuous-time dynamics** for any held command in an appropriate norm. They agree under *every* sequence of unit commands. Changing the commands faster while keeping total elapsed time fixed separates a two-dimensional model from one that can require arbitrarily many coordinates of memory.

## Two realizations of the same update

Identify a plane with the complex numbers. The commands are writes $x\in[-1,1]$ and reads $b\in\{-1,1\}$. These are known inputs. No measurements are fed back. Set $0<r<1$ and use the unit maps
$$
 W_x(z)=r z+(1-r)x,\qquad R_b(z)=r b z.
$$
Start at zero and observe a real scalar. Define $a=r(1-r)$.

**Ordinary differential equation.** At duration $t$, use $r^t z+(1-r^t)x$ on writes and $r^t\exp(i\pi(1-b)t/2)z$ on reads. Return the real part. Every command acts with Lipschitz factor $r^t$. There are two real states.

**Transport with a delay of one.** Keep a function $h$ in $L^2([0,1),\mathbb C)$ and return the real part of its integral. Under any one fixed command with map $F$, set
$$
 (T^F_t h)(s) = F^{\lfloor s+t\rfloor}\!\left(h(\{s+t\})\right).
$$
Here $F^0$ is the identity and braces denote fractional part. Positions move around a circle. Each time a position crosses the boundary it receives one application of the current command. Fractional parts and the carries in addition give $T^F_{t+u}=T^F_t T^F_u$ exactly. Translation is continuous in $L^2$ and the additional change for $t\downarrow0$ is confined to a shrinking interval, with integral of squared magnitude tending to zero. Thus these trajectories are continuous in norm, including for discontinuous profiles. The scalar observation is a continuous linear functional.

The change of variables $v=\{s+t\}$ preserves length. Since
$$
 r^{-2s}r^{2\lfloor s+t\rfloor}=r^{2t}r^{-2v},
$$
each command also contracts by **exactly** $r^t$ in the common Hilbert norm $\|h\|_*^2=\int_0^1 r^{-2s}|h(s)|^2ds$. This norm is equivalent to the usual one. The same construction works with an inequality for any $r$-Lipschitz unit maps on a finite-dimensional space. At an integer step every position receives exactly the unit update, so an initially constant profile stays constant at the observed endpoints. This proves indistinguishability under unit inputs, including adaptively chosen ones. The construction also works from a shared arbitrary initial point.

## A physical horizon of two

Choose a partition of a unit interval into $q$ pieces of lengths $\ell_i>0$. Write $x_i$ on piece $i$ of the first unit interval. Read $b_i$ on the matching piece of the next. At the end of the first interval the profile equals $(1-r)x(s)$, where $x(s)=x_i$ on the corresponding piece. At read time $u\in[0,1]$ the transport output equals
$$
 y(1+u)=(1-r)\left(\int_u^1 x(s)\,ds + r\int_0^u x(s)b(s)\,ds\right).
$$
This still holds for **different** write and read partitions. In particular the endpoint on matched partitions is
$$
 y(2)=a\sum_{i=1}^q \ell_i x_i b_i. \tag{1}
$$
On equal pieces with balanced read signs, the ordinary system rotates its real state by $\pi/2$ overall and has zero real endpoint. Choose $x=b$ to get transport output $a$. Every predictor based only on coarse data has absolute error at least $a/2$ on one world for this test. If the two mechanisms and $r$ are known, a single binary observation at the two-piece schedule $x=b=(1,-1)$, threshold $a/2$, resolves the world, even with additive error strictly below $a/2$. Knowing which world applies does not remove the memory cost of predicting it.

## Exact worst-case cost of a continuous state

Fix the partition in advance, sort the lengths in decreasing order for the following sum, and suppose the entire memory of the writes that the decoder can use is a continuous map of $x$ to $\mathbb R^d$. Reads are unknown while writing. The decoder can be arbitrary and knows the partition, all read commands and the true system. The smallest worst-case absolute error on (1) is
$$
 E_d=a\sum_{i>d}\ell_{(i)}.
$$
For equal pieces this is $a(1-d/q)_+$. Keep the $d$ largest pieces and fill the rest with zero for the upper bound. The stored coordinates can also be updated in place on their corresponding read intervals.

For the lower bound assume $d<q$. Use the sphere construction of [Siegel, Proposition 2 and Lemma 1](https://arxiv.org/pdf/2402.04407#page=5). Map the sphere $S^d$ linearly into $q$ coordinates with every $d+1$ rows independent, for example by evaluating a degree-$d$ polynomial at distinct points. On that sphere the $(d+1)$st smallest absolute coordinate has a positive minimum by compactness. Divide by this minimum and clip to $[-1,1]$. This gives an odd continuous map into the cube with at least $q-d$ coordinates saturated. Borsuk–Ulam applied after the memory map gives $x,-x$ with identical memory. Choose the same read vector $b_i=\operatorname{sign}(x_i)$ in both cases, breaking ties in either direction. Their outputs are opposite with magnitude at least $E_d$. One error must be that large.

This is the cube-width argument for an actual input-output problem. The unweighted width itself is a prior result. The proof counts **all** information passed from writes to reads, including skip connections and cached attention keys and values. It applies to real-valued continuous finite states with no bounds on sensitivity. It does not bound the hidden width per token of a Transformer with a growing cache.

**Bandwidth matters.** The obstruction uses commands allowed to vary on arbitrarily short intervals. With total variation at most $V$ on writes, store integrals of $x$ on $d$ equal time blocks and decode using each block mean. The maximum error is at most $a V/(2d)$. Within each block mean absolute deviation is bounded by half the range, by the variance bound for a bounded random variable. Sum those ranges. Conversely, take $2d$ pieces and scale every write by $\min(1,V/(4d-2))$. Every write schedule then has variation at most $V$. The same proof gives at least $(a/2)\min(1,V/(4d-2))$ for $d\ge1$. Thus the dependence on $V/d$ is necessary up to constants. Duration alone misses this distinction.

## Average error with finite information

Consider equal pieces and **independent** fair signs for all writes $X_i$ and reads $B_i$. A zero predictor has mean squared terminal error $a^2/q$. Report the error relative to this scale. A fixed absolute accuracy threshold can hide failure as $q$ grows. Suppose the memory $M$ carries at most $k$ bits of mutual information about the writes and all pre-read randomness is independent of the reads. This includes a state with at most $2^k$ possible values. Any auxiliary information used by the decoder, including shared randomness, must be included in $M$.

Let $e\in[0,1/2]$ satisfy $h_2(e)=(1-k/q)_+$ with $h_2$ binary entropy in bits. Then
$$
 \frac{\mathbb E[(\hat y-y)^2]}{a^2/q}\ \ge\ 4 e(1-e).
$$
Indeed the conditional mean is optimal. Averaging over the independent reads eliminates all off-diagonal products, giving normalized risk at least $q^{-1}\sum_i\mathbb E\,\mathrm{Var}(X_i\mid M)=v$. Put $f(s)=h_2((1-\sqrt{1-s})/2)$. This is increasing and concave on $[0,1]$ since
$$
 f(s)=1-\frac{1}{\ln 2}\sum_{j\ge1}\frac{(1-s)^j}{2j(2j-1)} .
$$
By subadditivity of entropy and Jensen's inequality, $q-k\le H(X\mid M)\le q f(v)$, proving the claim.

The bound is asymptotically tight for an arbitrary encoder at fixed rate $0<k/q<1$. Fix $e'>e$ below $1/2$. Sample $2^k$ independent uniform codewords. The probability of missing a fixed sign vector within Hamming radius $\lfloor q e'\rfloor$ is at most $\exp[-2^k 2^{-q}\binom{q}{\lfloor qe'\rfloor}]$. Stirling's formula and a union bound over all $2^q$ vectors yield a covering code for large $q$. Decode any covering word shrunk by $1-2e'$. Squared distortion per coordinate averaged over coordinates is at most $4e'(1-e')$. Independent sign queries translate that distortion into the same normalized endpoint risk. Take $e'\downarrow e$. This is a storage result. Encoding a stream with fixed working memory or implementing the decoder efficiently may have higher cost.

## Interpretation and related work

This construction isolates a recurrent memory requirement inside an otherwise stable system. It is deliberately structured. It makes no claim that naturally occurring systems typically behave this way. For background, [Błoch on transport semigroups](https://www.aimsciences.org/article/doi/10.3934/dcdsb.2025048?viewType=HTML) and [network transport with nonlinear dynamics at nodes](https://arxiv.org/abs/2606.01219) study transport with boundary dynamics. [Bhattamishra et al.](https://arxiv.org/abs/2406.09347) establish separations for recurrent memory and attention on discrete retrieval problems. [Siegel](https://arxiv.org/abs/2402.04407) gives the exact finite-dimensional width used above. The bit argument is an application of rate-distortion reasoning. The connection tested here is that **coarse input-output equivalence and uniform contraction can coexist with different memory requirements at fixed elapsed time**. Priority is unverified.
