# How accurately must the commanded experiment be realized?

15 December 2026. Extension of the [noisy training result](mixing.md). Proof draft. A known grid for commands and an unknown perturbation applied after each command have quite different consequences.

## Unknown, independent angular errors

In each *training* token only, add an unobserved independent $N(0,\tau^2)$ error to the phase appearing in the displacement. The command is rotated through this angle before it acts. Its magnitude does not change. The variance is known. Keep the same independent additive sensor noise and the same exact test controls. For $0<\tau\le\tau_0(A)$ small enough set
$$
 d=\lfloor\log_s(1/\tau)\rfloor,\qquad
 G(L,\tau)=
 \begin{cases}
 s^L& L\le d,\\
 \sqrt{1+L-d}/\tau & L>d .
 \end{cases}
$$
Use $G(L,0)=s^L$.

**Claim.** In each prediction class of the [main theorem](mixing.md#a-common-transition-for-three-prediction-budgets), replace $L\log s$ by $\log G(L,\tau)$. The same Gaussian transition holds, also for a sequence of noise levels, assuming $N/(L\log(L+2))\to\infty$. In particular increasing the training length can at first buy exponential precision, but after the noise scale is reached each additional token provides only bounded additional information at fixed $\tau$. Repeating a measurement before amplification matters in this regime.

### Information upper bound

Use the common translation prior. In a training experiment of length $t$, reveal, for the first $(t-d)_+$ tokens, the actual sums $\eta_i+\epsilon_j$ of the unknown phase and its private error. These unwrapped Gaussian observations contribute at most $(t-d)_+/\tau^2$ to the expected squared score. Conditional on them, the state after that prefix is known independent of any additional phase information, since all commands and the reset are fixed given the past. For the remaining $\min(t,d)$ steps, reveal just the private errors, whose law is parameter independent. The derivative bound for the suffix gives at most $C s^{2\min(t,d)}$ additional information from the final scalar. This is a more informative experiment. Equivalently the marginal score is a conditional mean of the augmented score. The sum is bounded by $C G(L,\tau)^2$, uniformly in the chosen word. Conditioning on previous answers again makes total information at most $C N G(L,\tau)^2$. Apply the [Fourier argument for noisy training](mixing.md#from-growth-to-risk).

### A coherent prefix followed by amplification

We construct a pair of scalar experiments with local sensitivity of order $G(t,\tau)$ at each allowed cap $t$. Consider one channel and use centered commands as in [the design proof](mixing_design.md). Hold axis $i$ for $K$ repetitions with common amplitude $\alpha$. Then alternate at full amplitude $A$ for $h$ steps, first moving $i$. Read $\sqrt2$ times the sine of the last moved angle. Also use the swapped experiment. The start is zero. Center according to the current estimate and write $\Delta$ for the actual two-dimensional phase error.

Choose small fixed $c>0$, then $\tau_0$ sufficiently small with $\tau_0\le c/A$. Set
$$
 K=1+(t-d)_+,\quad
 \alpha=\min(A,c/(\tau\sqrt K)),\quad D=K\alpha,\qquad
 h=\min\left(t-K,\left\lfloor\log_s\frac{c}{\tau\alpha\sqrt K}\right\rfloor\right).
$$
Then $K+h\le t$, $D\ge A\sqrt K$, $\tau\alpha\sqrt K\,s^h\le c$ and
$$
 D s^h\asymp G(t,\tau).
$$
If $t\le d$, $K=1$ and at most a fixed number of full steps is lost. If $t>d$, the two possible values up to rounding are $Ds^{d-1}$ and $c\sqrt K/\tau$, the first at least a constant times $\sqrt K/\tau$ since $s^d>1/(s\tau)$.

Let $H(\Delta)$ be the pair of population mean responses. It vanishes at zero by simultaneous sign reversal of the private errors. First omit the private errors. After the prefix the moved coordinate is $D\sin\Delta_i$. In coordinates ordered as $(i,j)$, the derivative at zero of the scalar, divided by $\sqrt2$, is
$$
 (F_h+D F_{h+1}-1_{\{h\ {\rm odd}\}},\
   F_{h+1}-1_{\{h\ {\rm even}\}}),
$$
where $F_0=0,F_1=1,F_{h+1}=A F_h+F_{h-1}$. This follows by shifting by $\Delta$ for the last $h$ steps and then subtracting the shift. The second row swaps the two entries. The first coefficient exceeds the second by at least a fixed positive multiple of $D s^h$ because $D\ge A>2$, including $h=0$.

We bound the effect of noise on this derivative.

* At zero, the random prefix coordinate has expected absolute magnitude at most $\alpha\tau\sqrt K$ by independence and symmetry. Its derivative has norm at most $D$ and differs from its exact counterpart by expected norm at most $D\tau^2/2$ since $1-\cos z\le z^2/2$.
* In the last $h$ steps, the maximum expected absolute distance from the zero orbit is bounded by $C_A s^h(\alpha\tau\sqrt K+\tau)$, using the one-step Lipschitz bound and adding the discounted errors. The same estimate at an intermediate step $u$ uses $s^u$.
* The phase derivative at step $u$ is bounded by $C_A D s^u$ uniformly. In comparing derivatives to the unperturbed calculation, the difference in the one-step slope has expected magnitude at most $C_A(s^u(\alpha\tau\sqrt K+\tau)+\tau)$. Its effect on the last derivative is bounded by multiplying by $C_A D s^u$ and $s^{h-1-u}$. Use the same slope difference for the direct phase injection. Summing the geometric series, including the derivative of the sensor, gives a total expected error at most
$$
 C_A D s^h\big(\tau^2+s^h(\alpha\tau\sqrt K+\tau)\big).
$$
The bracket is small uniformly for our choices, since $\alpha\sqrt K\ge A$. Choose $c$ small enough to preserve the singular value lower bound on taking expectation.

The second derivative of the prefix has norm at most $D$. The usual composition bound now gives $\|\nabla^2 H\|\le C_A (D s^h)^2$. Differentiation under the expectation follows from these uniform bounds on the individual responses. Hence $H$ is bi-Lipschitz at scale $G(t,\tau)$ on a ball of radius $c'/G(t,\tau)$.

### From local to global accuracy

The initial single-step procedure still locates the phases to any needed fixed small tolerance with exponentially high probability. The bias of its two noiseless response means is at most $C\tau_0$ by Lipschitz continuity, so reduce $\tau_0$ once after fixing the first ball. The empirical averages have uniform sub-Gaussian concentration because the perturbed response before the additive Gaussian noise is bounded. At each stage invert the corresponding **population mean**, which depends only on $\Delta$ and known quantities. No oracle posterior is required. The ratio $G(t+1,\tau)/G(t,\tau)$ is bounded independently of all horizons. Thus the same staged projection and final refinements as in [the exact design](mixing_design.md#choosing-the-next-center) yield $O_p(1/(\sqrt N G(L,\tau)))$ phase accuracy. The test law is unchanged. Both the Fourier construction and the nonlinear tracking argument carry over.

An economical variation keeps a subsequence of stages whose target gains roughly double, adding the last stage. There are $O(1+\log G)$ retained stages and their successive gain ratios stay bounded. This gives the same result under the weaker condition $N/[(1+\log G)\log(2+\log G)]\to\infty$. No assertion is made about the exact finite-sample constants or optimality when the number of labels is of order $\log G$.
