# A gain requirement for longer, weaker sequences

15 December 2026 UTC. The [linear measurement theorem](evidence.md) places no limit on how much an output network can amplify a measurement. Here we permit nonlinear token transformations, attention to every earlier sample and input-dependent exponential smoothing, but constrain how strongly a change to all the readings can affect the prediction. The questions are different. Even the static case, exactly solvable with one sum, separates these two classes.

## A coupling

Take the [Gaussian sign experiment](evidence.md#experiment) with $q>0,\kappa\ge0$. Suppose a scalar terminal output $f_n$ is Lipschitz with constant $L_n$ in the **maximum** coordinate norm of the readings. All other inputs are deterministic or shared independent information. Couple $X_i=b\theta_i+Z_i$ to the independent pure noise record $Z$, with $b=\sqrt{q/n}$. The prediction on $Z$ has zero correlation with the true sign. In particular,
$$
 |\mathbb E[\theta_n f_n(X)]|\le L_n\sqrt{q/n},\qquad
 \mathbb E[(\theta_n-f_n(X))^2]\ge1-2 L_n\sqrt{q/n}.
$$
This needs only integrability and a Lipschitz bound along the coupled pairs. The same argument holds in expectation with a random bound. Since $F$ improves squared risk over zero by at least $q e^{-2\kappa}/(1+q)$, achieving even half this improvement requires $L_n\ge c\sqrt n$. For several bounded gains $g_i$ independent of the signs and common to both records, use $\max_i|g_i|\sqrt{h_i}$ in place of $b$. Supplying both $X_i$ and $\sqrt{h_i}X_i$ changes the bound by at most a constant for bounded durations. A lower bound on improvement when the gain switches can be obtained by weighting $X_i$ by its known signed gain in the oracle calculation. The two numerical columns do not encode two independent sources of information.

The mean square difference between the **two** answers on a pair of mirror records need not go to zero. A prediction depending on just the last noise can exhibit perfect antisymmetry and negligible useful correlation. The argument couples the *same* noise to different signals.

## Operations that preserve a uniform gain bound

Use a fixed number of layers of fixed width, with constant weights, and maximum norm over positions and channels. Constants may be different for different networks.

* Shared pointwise maps with a common Lipschitz bound, deterministic linear pooling with bounded absolute row sums, concatenation, sums and residuals preserve the bound.
* A softmax attention head preserves it when queries, keys and values are bounded and uniformly Lipschitz in the entering states. Arbitrary shared content-independent score offsets and causal masks are allowed. In each row the change of the logits in maximum norm is at most a constant times the change in states. The softmax has derivative $p_j(u_j-\sum p_i u_i)$ in direction $u$, whose sum of absolute values is at most $2\|u\|_\infty$. The change of a weighted average is therefore bounded by the change in values plus the bound on values times this change in weights. No sequence length factor occurs. With finite weights a pre-normalized block with a fixed strictly positive denominator regularizer in LayerNorm has these properties. Its residual stream may itself be unbounded. A gated pointwise MLP evaluated on bounded normalized features is Lipschitz there.
* The scalar smoother $H_i=(1-\alpha_i)H_{i-1}+\alpha_i v_i$, with a common bounded start, $|v_i|\le M$ and $0\le\alpha_i\le1$, also preserves a uniform gain bound under the following assumptions. Targets are uniformly Lipschitz. Gate changes satisfy $|\alpha_i-\alpha'_i|\le C\alpha_i\epsilon$ for sufficiently small entering perturbation $\epsilon$ in maximum norm. For the two runs
$$
 |H_i-H'_i|\le (1-\alpha_i)|H_{i-1}-H'_{i-1}|
    +\alpha_i(C_v+2 M C)\epsilon
$$
with $M$ also bounding the start. This telescopes to a length-independent bound. Larger perturbations follow from boundedness. Coordinatewise updates and a fixed number of such layers have the same property. For instance $\alpha_i=1-\exp(-t_i\,\mathrm{softplus}(r_i))$ satisfies the relative condition for any shared nonnegative $t_i$ and uniformly Lipschitz $r_i$. At positive $t_i$ the derivative of $\log\alpha_i$ in $r_i$ lies in $[0,1]$ since $x/(e^x-1)\le1$ for nonnegative $x$ and the derivative of softplus is no larger than softplus. At zero time the two gates coincide.

These sufficient conditions include the normalized attention and original input-only relaxation in the [pilot](evidence_pilot.md). They do not establish a uniform bound for all GRUs, hidden-state-dependent gates, arbitrary linear memories, content-dependent hard selection, or gates that can turn on from exactly zero. In particular the new bounded affine control has $\alpha=|\tanh\ell|$ in its evidence step and does not meet the relative condition at zero. There is no finite-length ranking here. Constants can be large at the lengths tested.

## How little extra gain suffices?

If each layer increases the bound by at most a fixed $A>1$, a gain of order at least $\sqrt n$ requires depth at least $(\log n)/(2\log A)-O(1)$. The logarithmic order suffices in the static example. At $n=4^j$, first compute the uniform average of the raw readings, then $z=\tanh(\sqrt q\,\bar X)$. Repeat the bounded shared function $z\mapsto2z/(1+z^2)$ exactly $j$ times. Its Lipschitz constant is two. The double-angle identity gives the exact posterior. This uses a deterministic average with unnormalized values and a length-dependent number of applications. Equivalently supply a single length-dependent rescaling. Another option is to keep an unbounded additive state and apply the hyperbolic tangent at the head. Finally, the scalar positive-rate [evidence update](evidence.md#a-scalar-filter-and-an-exact-parallel-control) implements the same sum in bounded coordinates with a history-dependent rate.

## Related limitations

[Hahn (2020)](https://arxiv.org/abs/1906.06755) analyzes formal languages and the influence of changing one token. [Chiang and Cholak (2022)](https://arxiv.org/abs/2202.12172) give constructions and normalization or scaling changes that alter the conclusion for particular tasks. [Kim, Papamakarios and Mnih (2021)](https://arxiv.org/abs/2006.04710) explain why ordinary dot-product attention on unbounded inputs does not have a general Lipschitz guarantee. The assumptions above concern a specific normalized architecture, the maximum norm, and weak changes at all tokens simultaneously. The argument does not place a universal expressivity limit on attention.

## The bounded affine control with an exactly closed gate

There is another bound that allows arbitrary functions of a single reading, including discontinuities. Condition on the sensor identities, sampling schedule, all other independent information and a latent sign path. Suppose measurements are independent $X_i\sim N(\mu_i,1)$ with $|\mu_i|\le\epsilon=C/\sqrt n$. Each memory coordinate uses an affine update
$$
 H_i=a_i(X_i)H_{i-1}+v_i(X_i),\qquad
 0\le a_i\le1,\quad |v_i|\le M(1-a_i).
$$
The functions may vary with time, sensor history, $n$ and training data. They may not depend on earlier test readings. Take bounded initial coordinates independent of the latent path, fixed width, and a uniformly Lipschitz readout of the final vector. Compare with a pure noise input to the same device. The output distributions conditional on the path can be coupled to have expected absolute difference at most $C'\sqrt{(\log n)/n}$ for $n\ge2$. Thus the correlation with the terminal sign vanishes even with extremely sharp gates. This argument uses bounded **targets**. A linear recursion with small additive innovations and a coefficient near one need not have that form.

To prove it, couple each Gaussian $p_i$ with the standard Gaussian $p_0$ by keeping their common density identical and sampling the residual masses, independently between times. For any previous $|H|\le M$, a single update changes it by at most $2M(1-a_i)$. Writing $D_i$ for the expected difference in one coordinate, we get
$$
 D_i\le (\mathbb E_{p_i}a_i)D_{i-1}
    +2M\int (1-a_i)|p_i-p_0|.
$$
At $|x|\le R=C_1\sqrt{\log n}$ the relative difference $|1-p_0/p_i|$ is at most $C_2\epsilon R$ from the Gaussian likelihood ratio, with constants allowed to depend on $C$. Outside this region the total tail probability is at most $C_3 n^{-3}$ for a sufficiently large $C_1$. Hence the additive cost is bounded by $C_4\epsilon R(1-\mathbb E_{p_i}a_i)+C_5 n^{-3}$. Iterating proves the claim. The same coupling works for the whole vector by summing the coordinate bounds.

For the [pilot's structured bounded control](evidence_pilot.md) with $u=\tanh(t_i X_i)$, $a_i=A_i(1-|u|)$ and $v_i=u$, the bound improves to $O(n^{-1/2})$ with no restriction on the size of the gain $t_i$. The only requirement on $t_i,A_i$ is that they use the independent information above, with $0\le A_i\le1$. For $|\mu_i|\le1$, the Gaussian density difference is bounded by $C|\mu_i|(1+|x|)e^{-x^2/4}$ by differentiating in the mean. Also $|u|\le\min(1,|t_i|)(1+|x|)$ and $\mathbb E_{p_i}|u|\ge c\min(1,|t_i|)$ by integrating on $1\le x\le2$. Apply these inequalities to $1-a_i=1-A_i+A_i|u|$ in the last integral. Its cost is at most $C|\mu_i|(1-\mathbb E_{p_i}a_i)$. This covers the table and controller versions with only sensor identity and time entering the gain predictor. The direct Transformer replacement depends on preceding readings, so this step does not apply to that arm.

The logarithmic factor can occur for general discontinuous gates even in the static case. Update to the sign of the current reading whenever its magnitude exceeds the two-sided standard normal threshold of tail probability $1/n$. Otherwise hold the previous value, starting at zero. The probability of any update under either signal sign is bounded away from zero. Given an update its sign bias toward the true sign is at least the hyperbolic tangent of the product of the threshold and $b$, by the density ratio at either sign of a given absolute value. Independence gives the same bias for the last update. The threshold is of order $\sqrt{\log n}$ by the Gaussian tail bounds, so this gives matching **correlation** order. It does not imply the same order for the improvement in mean squared risk.
