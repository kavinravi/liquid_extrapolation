# How long can a model remember that service came first?

17 December 2026 UTC · [Sharp envelopes](../scripts/buffer_bound.py) · [49 examples](../results/sweeps/buffer_bound.csv) · [Independent checks](../tests/test_buffer_bound.py)

Two traces have identical amounts of work and identical service capacity. In one, service is offered before work first arrives. A model that reports only total work and service cannot distinguish them. A bank of ordinary exponential memory cells can distinguish them, but its signal can become very small, even if every clock chooses its own input-dependent speed.

This is a comparison with **any number of independent input-driven relaxation channels**, an arbitrary nonlinear decoder and an optional single perturbation at readout. The claim concerns the sensitivity required to extract the signal. A water tank, a storage device and a work queue all suggest the same idealized scalar test. No recording or learned weight enters the proof.

## One reversal

Take a buffer of capacity 1, initially empty. A work pulse of signed amount $u$ changes the level to $\mathrm{clip}(h+u,0,1)$. Positive pulses supply work and negative pulses offer service. Extra service goes unused.

Write $A$ for an arrival of $r$ and $B$ for equal service, $0\le r\le 1/2$. On the lower half of the buffer, $AB$ leaves the backlog unchanged and $BA$ takes its maximum with $r$. Thus, with varying $r$, the final backlog is the **largest amount in any service-first pair**, or zero if there is none. With $m$ equal pairs of size $1/2$, the two words

$$
 (AB)^m,\qquad BA(AB)^{m-1}
$$

end at 0 and $1/2$ for every $m$. The buffer starts empty in both. This is a simple instance of reflected workload dynamics. See [workload and fluid queues](https://pure.uva.nl/ws/files/876701/70371_05.pdf) and [Lindley's recursion](https://ir.cwi.nl/pub/15323/15323B.pdf#page=13).

## Sharp result for a bank of clocks

Each coordinate starts in $[0,1]$. Its transition for each command is

$$
 z\gets a z+(1-a)v,\qquad 0\le a,v\le1.
$$

The two coefficients may be completely different for every command, channel and test length. They can depend on all current token features, including duration, and on any fixed window of the previous $K$ inputs. They cannot depend on a stored state, absolute position or a counter. Require the same mapping at every occurrence. Prepend $K$ identical idle tokens and append $K$ of them after each pulse. Then a pulse with its following idles always acts by the same scalar map. We do not assume the approximating system stays still during these idles. Supply a common final local readout context, with an extra common idle if needed. The decoder sees all final states and the common context. Earlier inputs cannot reach it by another path.

The maximum possible difference in **any coordinate**, and therefore in the maximum norm of the entire bank, is

$$
 C_m=\frac{1}{m^2}\left(1-\frac1m\right)^{2m-2},\qquad C_1=1.
$$

Indeed let the two guarded affine maps have slopes $a,b$ and fixed points $u,v$. Their compositions have equal slope. Their translations differ by $(1-a)(1-b)(v-u)$. The suffix multiplies that difference by $(ab)^{m-1}$. Writing $x=\sqrt{ab}$ gives

$$
 |\Delta z|\le x^{2m-2}(1-x)^2\le C_m .
$$

The first inequality uses $a+b\ge2x$ and the second follows by differentiation. Take $a=b=(m-1)/m$ and the fixed points 1 and 0 to attain equality. Arbitrarily many internal calls per token do not change this calculation if the coefficients of every call still depend on inputs alone. Composition stays in the scalar affine class.

### Exactly how much accuracy can a readout recover?

Suppose an unknown disturbance of at most $\delta$ per coordinate can be applied once at the end. The final prediction is $L$-Lipschitz in maximum norm. For an affine scalar decoder, $L$ is the sum of absolute coefficients. The smallest worst error over **all binary orders of the $m$ pairs** is

$$
 \boxed{\frac12\left[\,r-L(C_m-2\delta)_+\,\right]_+}.
$$

Here the pairs have the same positive $r\le1/2$. The perturbations can reduce every coordinate gap to at most $(C_m-2\delta)_+$. The two true answers differ by $r$. The triangle inequality gives the lower bound. If the noise boxes overlap, the same $r/2$ bound applies to *any* decoder.

For the upper bound, use the single maximizing coordinate. Relative to the all-$AB$ word, every $BA$ increases the terminal state. The smallest increase is $C_m$ for a single reversed first pair. If $2\delta<C_m$, center a linear ramp of slope $L$ and value $r/2$ halfway between the two closest levels and clip to $[0,r]$. If $2\delta\ge C_m$ use the constant $r/2$. This achieves the formula even at intermediate orders. The initial value and baseline can depend on $m$.

At 32 pairs, $C_m$ is about .000136404. An error of .0001 on each state at final readout makes the two observations potentially identical, irrespective of width. Even with no disturbance, to reduce the worst error from .25 to .125 requires $L$ at least 1,832.79. An arbitrary noiseless decoder with no continuity restriction could exploit an extremely small signal. The assertion is dimension independent in the maximum norm. In Euclidean norm a $d$-channel bank gets a factor up to $\sqrt d$ in the sensitivity budget.

## Hiding the order to any fixed power of length

There is a stronger obstruction to uniform recovery. Pick $k\ge1$, $m=2^k$, $R=1/4$, $s=R/m$. Now $A,B$ supply and serve $R$ and $C,D$ supply and serve $s$. Encode a bit 0 by $ABC$ and a bit 1 by $BAC$. Each bit starts below or at $1/2$. It adds $s$ to the backlog after applying either the identity or the maximum with $R$. No arrival overflows the buffer on these words.

Take the first $m$ parities of the number of ones in the binary expansion of the index, starting at index zero. Compare this word with its complement, then append $n$ copies of $ABCD$ to each. Again the two orders have identical work and duration totals. The first 1 occurs on the second bit in one word and the first bit in the other. While the first such reversal wastes service, all later reversals leave the backlog unchanged before $C$. The common tail also leaves it unchanged. Final levels are $1/2-s$ and $1/2$.

In a clock coordinate let the slopes of the four commands be $a,b,c,d$. Each bit acts with slope $z=abc$. Its two possible translations differ by at most $c(1-a)(1-b)\le (1-\sqrt z)^2$. Each tail group contracts by $zd\le z$. The prefix difference is the translation difference times a signed sum of the first $m$ powers of $z$. Reversing the powers changes at most the overall sign. The [Thue–Morse](https://cs.uwaterloo.ca/~shallit/Papers/ubiq15.pdf) identity gives

$$
 \left|\sum_{\ell=0}^{m-1}(-1)^{\mathrm{popcount}(\ell)} z^{m-1-\ell}\right|
 =\prod_{j=0}^{k-1}(1-z^{2^j}).
$$

To check it, form the next word by concatenating the previous word and its complement. This multiplies the unsigned magnitude by $1-z^m$. Consequently the sharp maximum-norm separation for this pair is

$$
 D_{k,n}=\max_{0\le x\le1} x^{2n}(1-x)^2
 \prod_{j=0}^{k-1}(1-x^{2^{j+1}}).
$$

Set $c=d=1$, $a=b=x$, and give $A,B$ opposite fixed points. This attains the product. The minimax result on just these two words follows as before with $r$ replaced by $s$ and $C_m$ by $D_{k,n}$. For $n>0$ the logarithmic derivative with respect to $\log x$ decreases strictly from $2n$ to minus infinity. The [computation](../scripts/buffer_bound.py) brackets its zero with rational bisection. Evaluate the increasing factor at the upper endpoint and all decreasing factors at the lower one to enclose the maximum from above. Evaluate all factors at one common endpoint to enclose it from below. Lower and upper values in the table are rounded outward.

For $n=31$ and $k=3$, only 148 active pulses suffice. The true gap is .03125 and the maximum contrast available to an independent bank is below $8.17\times10^{-7}$. The table gives all 49 settings, including the original single reversal at depth zero. The tests compare exact scalar composition at the optimizing gate with the predicted separation and independently optimize each scalar product numerically.

For fixed $k$, bounding $1-x^d\le d(1-x)$ gives

$$
 D_{k,n}\le 2^{k(k+1)/2}\max_{0\le x\le1} x^{2n}(1-x)^{k+2}=O_k(n^{-k-2}).
$$

Thus **no sequence of these banks with polynomially growing readout sensitivity can have uniform error tending to zero** on this workload task. If $L_N=O(N^p)$ at length $N$, fix any $k$ with $k+2>p$. Keep that $k$ fixed as $n$ grows. With a fixed window size, $N$ grows linearly with $n$, while the response gap $s$ stays positive. The lower bound approaches $s/2$. The width and all parameters can change with $N$. This argument is uniform over the allowed pulse amounts. The lower bound for one fixed precision tolerance need not exclude every polynomial degree.

## One bounded liquid coordinate

With source $x\in\{0,1\}$, speed $v\ge0$ and contact width $0<\rho<1/2$, let

$$
 \dot h=\frac{v}{\max(\rho,|x-h|)}(x-h).
$$

Positive work targets 1 and service targets 0. An idle has $v=0$. The rate changes as the distance shrinks. At fixed speed its maximum is $v/\rho$. For work magnitude $w=vt$ write $d=|x-h|$ and $b=(d-\rho)_+$. The final distance is

$$
 D=(b-w)_+ + \min(d,\rho)\exp(-(w-b)_+/\rho).
$$

The state moves at constant speed until entering the last $\rho$ units, then approaches the endpoint exponentially. Splitting pulses is exact in real arithmetic. The output has unit readout slope and one normalized state.

**Uniform error at most $\rho$ for every signed sequence.** Suppose current distances to the target differ by at most $\rho$. The clipped physical distance map $P(d)=(d-w)_+$ is nonexpansive. Either $D=P(d)$ or $P(d)\le D\le\rho$. In the latter case $D$ cannot exceed the next true distance by more than $\rho$, and the true distance cannot exceed $D$ by more than $\rho$ by nonexpansiveness. The two states are on the same side of the common target. Induction proves the result for any sequence length, without assuming balanced pairs. Readout noise adds at most $\delta$. With exact initial conditions this bound is sharp as a supremum. At $r=1/2$ and $\rho\le1/4$, the liquid residual after repeated $AB$ follows $h_{j+1}=\rho\exp(h_j/\rho-1)$, starting at 0. It increases to $\rho$, while the true level returns to zero each time.

The ideal clipped accumulator solves this task exactly. This matters when the physical rule is known. The comparison is with independent relaxation channels. It does not restrict a general gated RNN, a coupled matrix update, a counter aware of the absolute position, long-context attention, nonlinear transformations of intermediate states, or a solver that integrates a chosen physical law. Signed or complex multipliers need separate analysis.

## Relation to earlier work

This uses the same elementary commuting-product distinction as the [earlier order reversal](order_reversal.md). That result used a linear readout or a nonlinear scalar projection with extra continuity assumptions. Here bounded positive scalar contractions yield a sharp sensitivity comparison with an arbitrary final decoder. See [Terzić et al.](https://arxiv.org/abs/2412.19350) on selective dense state space models and [Rochau](https://arxiv.org/abs/2611.03101) on diagonal representations and retrieval. The reflected workload, state-dependent relaxation principle and Thue–Morse cancellation are established ideas. We make no priority claim for the sensitivity bound without further literature review.
