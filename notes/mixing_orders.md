# Computing the interaction limit at short and moderate lengths

16 December 2026 UTC. [Argument and definitions](mixing_interactions.md) · [Operator](../scripts/mixing_walk.py) · [Numerics](../scripts/mixing_orders.py) · [Independent checks](../tests/test_mixing_orders.py)

Use the [square convolution](mixing_width.md#numerical-implementation) without sorting. Index the planes of the array by $j$, the number of **unmarked** steps to date. For each plane $p$ first compute the ordinary next masses and first exits. Subtract the diagonal mass $D p$ from the surviving square, moving this mass into the next plane instead. A first exit requires a mark. Within each plane sign and axis symmetries hold. At step $t$ the mass of plane $t$ equals $\rho^{2t}$ where $\rho=\alpha((1,0))$.

## Bounding the post-exit count

For each plane and time keep the exited mass $\mu$ and maximum mass $\beta$ per signed exit mode, with the last half-period column split equally between the two signs. Use the same coupling error $t\epsilon_R$ as in the width problem for periodization. One can evolve the artificial exit bins by the untruncated operator after that exit. This artificial process differs from the true one only if there was an affected jump before or at first exit. The maximum mass never increases after exit by double stochasticity.

For any subprobability of this mass and maximum, write $U$ for the integral of
$$
 \tfrac12(\phi(k_1)^2+\phi(k_2)^2).
$$
Here $\phi(l)=8J_2(Al)/(Al)^2$ with value one at zero. This upper bounds the mass of a miss at the next step. At first exit from radius $R$, use the exact held coordinate contribution and bound the one beyond $R$ with $64/(A(R+1))^4$. Clip the result above at $\mu$, giving an upper bound $U_0$.

After each step $U'\le(U+C)/2$. Indeed the retained coordinate supplies the first term. For the changed coordinate with nonzero held mode $l$, the maximum probability per shift is at most $c/|l|$ for $c=2\sqrt2/A$. Integrate the absolute characteristic function on $[0,\pi]$, divided by $\pi$, using
$$
 |\phi(2l\sin(t/2))|\le \min(1,2\pi^2/(Alt)^2).
$$
Integrating the right side to infinity gives the stated constant. For the $2b-1$ rows with $|l|<b$, each resulting entry is at most $\beta$ by convolution with a probability. In all other rows it is at most the total incoming row mass times $c/b$. Hence for any integer $b\ge1$ take
$$
 B=1+2\sum_{l=1}^R \phi(l)^2+128/(3A^4R^3),
 \qquad C=\min(\mu,B[(2b-1)\beta+c\mu/b]).
$$
The last term in $B$ bounds the squared tail by an integral. Choose $b$ by rounding $\sqrt{c\mu/(2\beta)}$ upwards, with minimum one.

With $n$ commands left, the expected mass-weighted number of additional misses is bounded by $wU_0+(n-w)C$ where $w=2(1-2^{-n})$. It is also at most $n\mu\rho^2$. To bound the mass gaining at least $a>0$ misses, divide by $a$ and intersect with $\mu$ times the upper tail at $a$ of a binomial with parameters $n,\rho^2$. The latter follows from the uniform mark coupling. Mass that already has enough misses qualifies on both sides. Accumulating over exits and including the known surviving law gives lower and upper bounds on
$$
 \Pr(J_t\le d)=\Pr(M_t\ge t-d).
$$
Enforce monotonicity of the upper bounds by taking the minimum over all larger $d$. The mean order divided by $t$ is one minus the mean of this CDF at $0,\ldots,t-1$. This quantity equals half the expected squared change from replacing a uniformly random command.

## Computation

Evaluate every horizon through 64 on both laws. Use radii 64 and 128 on Mild, 128 and 512 on Strong, with extra 25% padding on the smaller radius. Intersect and check both intervals. As in the [width check](mixing_width.md), the tail is bounded but rounding is not certified. Log each array, exit summary and transform drift. This is deterministic. Compare to the paired observations from the [command replacement replication](mixing_twins_replication.md) descriptively. Tests compare against independent radial integration and signed convolutions, and verify the binomial tail and agreement across truncations.

The radius-512 timing for eight steps was .70 s without saving. Use one low-priority CPU thread for up to 15 minutes including exact replay, a further five minutes for hash checks and 6 GiB privately. No GPU.
