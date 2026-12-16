# Two missing pulses leave a smooth distribution at the cut

16 December 2026 UTC. Proof draft for the [read and memory tradeoff](curves_reads.md). We give the reader the reset and all prefix types for free. It can choose which controls to revisit after seeing the entire suffix and terminal question. All laws in the class obey the estimates below with common constants.

## A simultaneous density bound

Write $z_t$ for the true state just after command $t$. Take any prefix length $n\le m$. Fix the velocity curves and balanced assignment, and let the types and continuous pulses be fresh independent test draws. A run is a maximal interval of consecutive commands holding the same coordinate, regardless of which of the two types is used.

There is an event $E$ measurable in the prefix and the system, of probability $1-o(1)$, with the following property. Given any two indices $a<b\le n$ in different runs, fix the initial point, all types and **all pulse vectors except those at** $a,b$. Push the remaining two independent pulse laws to $z_n$ and keep just the mass on $E$. This unnormalized measure has density at most $m^C$ relative to uniform probability on the torus. This is a pointwise domination for almost every fixed conditioning value. The removed probability is small **on average**. A conditional probability divided by a small chance of $E$ is never used.

The main issue is the possibility that the long intervening trajectory folds a curve many times. A lower bound on a single Jacobian without control of its variation would be insufficient.

### Derivative bounds on the actual path

Use $M_t=DF_t(z_{t-1})$ and $P_{u:v}=M_v\cdots M_{u+1}$. Norms below are operator norms. By the [segment estimates](mixing_memory.md#a-bound-for-all-error-injections-on-the-same-path) and [drawdown bound](curves_robust.md#a-uniformly-lipschitz-recurrent-predictor), there exist numbers $S_i$ along the prefix such that simultaneously
$$
 e^{S_v-S_u}\le\|P_{u:v}\|\le m^C e^{S_v-S_u},
 \qquad S_u-S_v\le C\log m\quad (0\le u\le v\le n).                 \tag{1}
$$
These inequalities hold with probability tending to one. They may equivalently be required with $S_i=\log\|P_{0:i}\|$ and polynomial factors **on both sides**, by comparison with the auxiliary direction. This makes the good event a function only of the actual prefix. In what follows powers of $m$ may be enlarged at finitely many uses.

On the same high-probability event, for each of the two coordinate vectors $e$ and every such product,
$$
 \|P_{u:v} e\|\ge m^{-C}\|P_{u:v}\|.                               \tag{2}
$$
To check this, after $u$ wait for the first shear holding the coordinate of $e$. The earlier matrices fix $e$ and the waiting time is at most $C_1\log m$ or the segment ends, simultaneously over starting points, by the geometric tail. The short product has polynomial norm. If the shear occurs, its normalized image of $e$ has bounded angular density independently of the remaining product. This follows from the slope law $Z$ on a bounded interval. Its projection on the top right singular direction of each independent remaining product is larger than $m^{-C_2}$ in absolute value except with probability $O(m^{-C_2})$. A union bound on products proves (2). Events for the many endpoints need not be independent.

Let $j$ be the coordinate moved by pulse $a$, let $i$ be the coordinate held at $b$, and put $k=b-1$. For indices in different runs, also require
$$
 |e_i^\top P_{a:k} e_j|\ge m^{-C}\|P_{a:k}\|.                     \tag{3}
$$
If there is no intermediate step moving $i$, then $i=j$. Otherwise the whole interval from $a$ through $b$ would hold $i$ and would be a single run. In this case the intervening steps fix $e_j$ and (2) applies. If some step moves $i$, take the last such step, conditioning first on the type sequence. For an incoming nonzero derivative vector $(v_i,v_{3-i})$, the new component is $v_i+Z v_{3-i}$. If $|v_{3-i}|\ge \|v\|/(2(A+1))$, its absolute value is below $\epsilon\|v\|$ with probability at most $C\epsilon$ by the bounded scalar density. Otherwise cancellation to that scale is impossible for small $\epsilon$. This uses a fresh control, and subsequent steps leave the component unchanged. With high probability every run in the prefix has length at most $C_3\log m$, so the remaining norm increase is at most polynomial. Use $\epsilon=m^{-5}$, a union bound over pairs and (2). This proves (3), including the case of adjacent commands.

### Controlling folds without charging an exponential number of branches

Fix the two indices and the conditioned data above. Pulse $a$ changes coordinate $j$ by a scalar $t\in[-3,3]$ with bounded density, independently of all other fixed pulse vectors. The state at step $a$ on a lift is $z_{a-1}+t e_j$. Run the fixed intervening shears and denote coordinate $i$ at step $k$ by $F(t)$ on this lift.

At any parameter $t$ satisfying (1)–(3), write $R=|F'(t)|$. We claim that on $|t'-t|\le m^{-D}/R$ the derivative of $F$ differs from $F'(t)$ by at most $R/2$, with a common fixed $D$. This statement is local at each good preimage. It does not require that $t'$ satisfy the event.

Write $r_v=\exp(S_v-S_a)$ through the intervening segment. Then $r_a=1$, $m^{-C}r_k\le R\le m^C r_k$, $r_u/r_v\le m^C$ for $a\le u\le v\le k$, and $\|P_{u:v}\|\le m^C r_v/r_u$. One-step ratios are polynomially bounded in both directions by (1) and the shear bounds. For $\Delta=t'-t$, let $d_v$ be the state change at step $v$. Expanding with the derivatives along the original path gives
$$
 \frac{\|d_v\|}{r_v}
 \le m^{C'}|\Delta|+m^{C'}r_k\max_{a\le l<v}\left(\frac{\|d_l\|}{r_l}\right)^2 .
$$
Indeed each nonlinear remainder is at most a constant times $\|d_l\|^2$, and $r_l^2/r_{l+1}\le m^{C'}r_k$. For $D$ sufficiently large this yields $\|d_v\|\le 2m^{C'}r_v|\Delta|$ by induction. Thus every intervening derivative matrix changes by at most $m^{C''} r_k|\Delta|$ using the uniform derivative Lipschitz constant.

For completeness let $P'_{a:v}$ be the product at $t'$. In its difference from $P_{a:v}$ expand with original suffix, single-step change and perturbed prefix. With $W=\max_{a\le v\le k}\|P'_{a:v}\|/r_v$, this gives
$$
 W\le m^{C'''}+m^{C'''}r_k|\Delta| W .
$$
After absorption the relative difference $\|P'_{a:k}-P_{a:k}\|/r_k$ is at most $m^{C_4} r_k|\Delta|$. Since $R/r_k$ is bounded below by an inverse polynomial, increasing $D$ proves the claim. All constants are independent of the conditioned values, the two indices and the system.

For a fixed output angle, a good preimage has no other preimage of that angle in this neighborhood. The lift is strictly monotone there and its variation is less than $2\pi$. Intervals of **half** these radii around distinct good preimages are disjoint because their center distance is at least the larger full radius. The intervals are contained in a fixed bounded interval, since $R\ge m^{-C}$ by (3) and determinant one. Their lengths show
$$
 \sum_{\text{good }t:\ F(t)=z\bmod 2\pi}|F'(t)|^{-1}\le C m^D .
$$
Changing variables on the open intervals of nonvanishing derivative gives the desired polynomial density for the held coordinate. Only conditions on the trajectory through $b-1$ are needed here. One may discard all later restrictions for an upper bound on unnormalized mass. At $b$ an independent bounded-density displacement is added to the other coordinate given the previous state. All later maps with the fixed controls preserve area. This proves the asserted joint density bound.

## The adaptive read argument

Take $n=q+\lceil 5\log_2 m\rceil$. On a further prefix event of probability $1-o(1)$, no run has length as large as $n-q$ by the geometric bound and union over starts. At least two unread pulses therefore belong to different runs. Order index pairs deterministically and choose the first such pair. A fixed deterministic reader uses only the message, reset, prefix types, public information, suffix and values it requested. For any candidate pair, simulate it while withholding just that pair. If it requests either of them the pair could not have been chosen. Otherwise one can determine both the chosen pair and the output. Thus the forecast times the indicator of choosing this pair is a function of the message, all other prefix data and suffix. This remains true after fixing any independent randomness. The proof does not condition the pulse law on the selected pair.

Let the suffix response at state $z$ have a Fourier expansion with expected diagonal second moment $p_\ell$ over the future and query. This is the case for the known sine law. A small modification used for unknown curves is justified in the [joint proof](curves_reads_joint.md). Consider a frequency band $\mathcal H$ with $\max_{\ell\in\mathcal H}p_\ell\le p_*$. Write $F_H$ for its response evaluated at the prefix state. We show that for a forecast $g$ clipped to $[-\sqrt2,\sqrt2]$,
$$
 |\mathbb E(g F_H)|\le o(1)+m^{C} \sqrt{2^{B'}p_*} ,                  \tag{4}
$$
where $B'=B+O(\log^2 m)$ includes the optional bookkeeping in the cut. The same calculation holds given additional information independent of the prefix controls and future, conditional on the reset, prefix types, training and law. The encoder can know the full system for this bound.

The contribution off the good prefix event tends to zero by Cauchy–Schwarz. At every fixed prefix state the suffix-averaged squared band response is at most one by diagonality. Now fix the other controls and side information for a pair in different runs. On the two remaining pulses use their product measure restricted to the good event, without renormalizing. The message partition has at most $2^{B'}$ cells and is fixed before the suffix arrives. For any fixed suffix the contribution of $g$ on the branch choosing this pair lies in the space of functions constant on those cells. Write $T$ for pullback of functions on the torus by the prefix-state map. By the density bound $\|T\|^2\le m^C$. The expected squared norm of the projection of the pulled-back suffix band onto the partition space is at most $2^{B'} m^C p_*$. Indeed on any unit basis function of the space its coefficient has second moment at most $p_*$ times the squared norm of the adjoint pullback on that vector. Sum over the basis. Cauchy–Schwarz and the uniform forecast bound give (4) after summing at most $m^2$ candidate pairs. Infinite Fourier series may be obtained by $L^2$ approximation. The good prefix density bound makes the pullback continuous for this step.

## The remaining bandwidth

Use radius $R=\exp(B\log(2)/2+m^{1/4})$. Above this radius remove the modes whose masses exceed $p_*=2^{-B}\exp(-m^{1/4})$. There are at most $2^B\exp(m^{1/4})$ such modes. By the [two-step lattice smoothing estimate](mixing_spectrum.md#4-spreading-mass-around-each-large-radius) their total power is $o(1)$ since the suffix length is comparable to $m$. At any prefix state they consequently contribute $o(1)$ in mean square over the independent future. The rest of the high band has vanishing correlation with any allowed forecast by (4). The decay of $\exp(-m^{1/4})$ absorbs every polynomial and the extra bookkeeping.

With a known sine law the low band thus limits the explained power to at most $\Pr(\|K_{m-n}\|\le R)+o(1)$. To see this, use $2\mathbb E g F_{\rm low}-\mathbb E g^2\le \mathbb E F_{\rm low}^2$. This probability tends to $\Phi(b)$ by the growth limit. In particular the lower bound is insensitive to granting the reset at every step. The [joint calculation](curves_reads_joint.md) addresses the remaining uncertainty when the law itself must be learned.
