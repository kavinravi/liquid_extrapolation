# Why longer calibration cannot remove the cost of unknown shape

16 December 2026 UTC. Lower bound for [learning a smooth motion law](curves.md). This argument is a research draft. It has three ingredients. We hide independent directions in different parts of a curve without changing its speed. A typical test location then retains uncertainty about its direction. Finally we compute how much that uncertainty changes a fresh forecast.

Let $g=\log s$ for the adaptive problem. In the fixed-list lower bound take $g=\log s-\kappa>0$ for a sufficiently small constant specified below. Define
$$
 b_g=\min\{p(\log N+2Lg)/(2p+1),\ p\log N\},\qquad
 K=\left\lceil\exp(b_g/p+m^{1/4})\right\rceil,\qquad
 \epsilon=c K^{-p}.
$$
It suffices to treat $b_g=O(m)$ since the corresponding learning lower bound is zero on the other side. Then $\log N=O(m)$. We use a prior depending on $m$. The integer $K$ grows faster than any power of $m$ even at a bounded training budget.

## 1. Independent parameters at fixed speed

Use a known assignment. Both types holding a given axis can use the same curve. For each of the two axes construct the following curve with $K$ independent uniform angles $\omega_j$ on $[0,2\pi)$. Choose a fixed smooth $2\pi$-periodic function $\psi$, positive on $(0,2\pi)$ with all derivatives and the value zero at zero. For example take $\psi(t)=\exp[-1/\sin^2(t/2)]$ off its zeros. Write $b(x)=\epsilon\psi(Kx)$. Let $j$ be the cell index of $x$ among $K$ equal intervals. Set
$$
 V(x)=
 \left(a\sin\beta(x),\ a\cos\beta(x),\
 b(x)\cos\omega_j,\ b(x)\sin\omega_j,\ \sqrt{\tau^2-b(x)^2}\right),
 \qquad a=\sqrt{1-\tau^2}.
$$
The curves of the system are $v_i(x)=V_i(x+\eta_i)$ with an independent uniform shift $\eta_i$ for each axis. All parameters on both axes are independent. The coordinates patched across cell boundaries are smooth by flatness of $\psi$. The norm is identically one. To give speed one impose $\beta(0)=0$ and
$$
 \beta'(x)=\frac{1}{a}\sqrt{1-(b'(x))^2\,\tau^2/(\tau^2-b(x)^2)} .
$$
Choose $\tau$ so that the average of this derivative is one. For $\tau=u\epsilon K$ with $u$ in a compact positive interval this average equals
$$
 1+\frac12\epsilon^2 K^2\big(u^2-\operatorname{avg}(\psi')^2\big)
    +O(\epsilon^4 K^4+\epsilon^2).
$$
Here $\operatorname{avg}(\psi')^2$ denotes the mean of the square. The expansion follows from $b^2/\tau^2=O(K^{-2})$. Continuity and two constants on either side of the root give $\tau\asymp\epsilon K$ for all large $m$. This choice is independent of the hidden angles. The square roots have positive arguments and $\beta(x+2\pi)=\beta(x)+2\pi$.

The resulting curves belong to the claimed class when $c>0$ is sufficiently small. For $0\le h\le p-1$, the derivatives of order $h$ of $\beta'-1$ are bounded by $C\epsilon^2 K^{2+h}$ by the chain rule with the rescaled variable $Kx$. For orders $1\le h\le p$, derivatives of the last coordinate are bounded by $C\epsilon K^{h-1}$, using the $O(K^{-2})$ term in $\sqrt{1-b^2/\tau^2}$. The two middle entries cost $C\epsilon K^h$. These bounds and $\epsilon=c K^{-p}$ give the required derivative bounds with slack because $H>1$. In particular $V$ is within $O(\epsilon K)$ of $V_0(x)=(\sin x,\cos x,0,0,0)$ in $C^1$, uniformly over all choices. Thus, uniformly for unequal points on the circle,
$$
 \frac{\|V(x)-V(y)\|}{2|\sin((x-y)/2)|}=1+O(\epsilon K).                 \tag{1}
$$
Integrate the derivative discrepancy on the shorter arc, whose length is at most $\pi/2$ times the denominator.

## 2. What a training transcript can reveal

Write $D$ for training answers, including the independent training random tape. Experiments can be reconstructed from $D$. Reveal both shifts after training. The held coordinate and start of the first test command select one of the $2K$ angular parameters uniformly, independent of the training transcript conditional on the shifts. Call its index $J$. The exact within-cell offset is also uniform. We may grant additional information to the predictor for a lower bound. In both constructions below the information depends on the test start and first axis but never on subsequent controls or the terminal query.

### Noise-limited case

Suppose the first term defines $b_g$. Here $L=O(m)$. Reveal every parameter except $\omega_J$. We show that, averaged over the experiment, its posterior tends in total variation to a fresh uniform angle. By convexity of relative entropy in its second argument, the conditional mutual information is bounded by the average relative entropy for replacing this one angle by an independent copy. For Gaussian observations the sequential likelihood chain rule gives that divergence as the sum, averaged under the original law, of squared differences of noiseless replies divided by $2\sigma^2$. At a fixed history one uses exactly the same chosen word in the two systems, even with a discontinuous policy.

Under an adaptive policy that word visits at most $L$ parameter cells on its original trajectory. If $J$ is absent there is no change. At each step a direct change to the displacement is at most $C\epsilon$ and each subsequent map is $s$-Lipschitz. Hence the total squared reply change averaged over the independent uniform $J$ is at most $C L\epsilon^2 s^{2L}/K$. This gives the required information bound with $g=\log s$.

For a fixed list we can reduce the growth exponent. Uniformly for all allowed curves of the **prior**, every prescribed word of length $\ell$ satisfies
$$
 \int\|DF_w(x)\|^2\,dx\le C e^{2g\ell},\qquad g=\log s-\kappa.           \tag{2}
$$
The measure is uniform probability on the torus and here $F$ uses the unshifted curves. To see this, use the [fixed-list argument](mixing_design.md#why-a-fixed-list-loses-an-exponential-factor). The derivative and inverse norm bounds and the cost of adjacent equal axes are unchanged. The second derivative is uniformly bounded, as required by the curve length argument there. At a good time $|u^\top V'|\ge A-C\delta$, so $|u^\top V_0'|\ge A-C'\delta$ by uniform $C^1$ proximity for large $m$ at fixed $\delta$. The first two control components define a sine and cosine combination of amplitude at most $A$. Thus the two possible held-angle neighborhoods still have size $O(\sqrt\delta)$ and separation $\pi$. The displacement is $O(\sqrt\delta)$ by orthogonality of the two unit vectors $V,V'$. The same itinerary count and length proof apply with constants independent of $K,\omega$. One chooses all box and block parameters first, then takes $m$ large. This proves (2).

Rotate the selected angle by a fresh uniform offset in $[0,2\pi]$ along a linear path in that angle. For fixed interpolation time the resulting parameter array is again independent uniform and independent of $J$. Bound the squared reply difference by integrating the squared derivative along the interpolation. By Cauchy–Schwarz the integrand for an experiment of length $\ell$ is at most
$$
 C\ell\epsilon^2\sum_{t=1}^{\ell}
 {\bf1}_{\{\text{cell visited at }t=J\}}\,
 \|DF_{t+1:\ell}(x_t)\|^2 ,
$$
where $x_t$ is the state just after step $t$ in shifted coordinates. The indicator refers to the held position just before that step. Average over $J$, which costs $1/(2K)$ in every term. For a fixed design the initial shift makes the shifted start uniform and independent of the unshifted curves. Every prefix preserves this measure. Use (2) on each suffix. This gives the same information bound as before with the smaller $g$. The shifts are revealed only after training. A design given them before choosing the words would require another argument.

In both instances the bound after all $N$ experiments is at most
$$
 C N L\epsilon^2 e^{2gL}/K\le C' L\exp[-(2p+1)m^{1/4}]=o(1).
$$
Pinsker's inequality and Jensen's inequality imply the stated average total variation bound.

### Coverage-limited case

Now $b_g=p\log N$. The learner may use experiments of arbitrary length. Giving away **all** other cells could make one bit of global information informative about any remaining cell. Instead hide a small random set. The chain rule, independent Gaussian noise and the bound $\sqrt2$ on each signal imply
$$
 I(\omega;D\mid\eta)\le C_\sigma N.
$$
For example compare each conditional reply distribution to the noise-only Gaussian. No assumption on the trajectories is needed.

Put $M=2K$, $d=\lfloor M/m^3\rfloor$. Use a random permutation of cell indices and choose a rank uniformly among its last $d$ positions, with the index at this rank equal to $J$. Equivalently, condition on the actual $J$, select the rank and fill the other positions uniformly without replacement. Reveal the permutation, the rank and the angles **before** this rank. Write $S$ for the remaining set, including $J$, of size at most $d$. Conditional on the shifts, the permutation and chosen rank in the first description are independent of the parameters and training data. For a fixed permutation the sum of conditional information contributions over all ranks is the displayed total information. Averaging over only the last $d$ positions bounds the contribution at the chosen rank by
$$
 C_\sigma N/d=O(m^3 e^{-m^{1/4}})=o(1).
$$
The first test location adds only the already known cell index and independent within-cell and other continuous coordinates. Thus again the selected angle has posterior approaching uniform in average total variation. The two posterior samples used next can differ on **all** of $S$, which is why we need its small size. In the noise-limited case take $S=\{J\}$.

## 3. Turning one unresolved direction into long-range prediction error

For squared loss the best conditional prediction is the conditional mean. Its explained power equals the expected product of the targets for two independent posterior draws, run on the same fresh input. The unconditional target power is one. Averaging the product over the terminal angle gives the cosine of the difference in the queried coordinate. The prediction risk with the extra information is one minus this expected cosine.

Let $R$ be the length of the first run holding the same axis $i$ and moving the other axis $j$. Except for truncation at $m$, it has a geometric tail. We may work at each fixed $R$ and then let the cutoff on $R$ increase. Both channels on this axis share the same curve. Until the first switch, the difference of the two states is zero on $i$ and on $j$ has law
$$
 D_j=2\epsilon |\psi(U)|\,|\sin((\omega_J-\omega'_J)/2)|
       \sum_{q=1}^R Z_q,
$$
where $U$ is the rescaled uniform location in the cell. The projections $Z_q$ are independent copies of the scalar sphere marginal. This statement is conditional on the two curves and the location. In particular the two unknown directions differ in **one cell** even in the coverage argument during this run.

After a switch, every held coordinate will have been moved at least once before it is read. Given the curves, starts and axis sequence, each increment along the first trajectory has the same bounded wrapped density, independent of the past. Consequently the chance of reading a held point from the unrevealed cells after the first run is at most $C m |S|/K=o(1)$ by a union bound. This uses no independence of the two trajectories. The first trajectory alone suffices. At all other steps evaluate both differences using the second curve, since it agrees with the first at the first position.

If the held-angle difference is $z$, the next difference increment is a fresh projection scaled by the chord length of that curve. By (1) its conditional law is within $C\epsilon K$ in total variation of the law of $2\sin(z/2)Z$. At $z=0$ both are zero. For nonzero $z$ this follows by integrating the derivative of the rescaled scalar density, since $\int |f(t)+t f'(t)|dt<\infty$ for the sphere marginal. Successive maximal couplings, or telescoping the conditional kernels, give total error at most $C m(\epsilon K+|S|/K)=o(1)$. Thus the difference follows the **ordinary sine difference chain** up to vanishing error, starting with one forced switch and then independent fair axes. Conditioning on both present states in this comparison is legitimate since the next control remains fresh. We may also replace the two selected angles by independent uniform draws in the initial difference formula at vanishing cost, by the averaged posterior result. No assumption of independence of the remaining unknown cells is made.

## 4. Evaluating the residual correlation

For the sine difference chain a wave $e^{ik\cdot z}$ evolves in expectation by the [same frequency walk](mixing_spectrum.md#2-a-walk-on-the-integer-lattice). This follows by multiplying the wave by the characteristic function $\chi(2k_j\sin(z_i/2))$ on a step moving $j$. Run the walk backwards from the terminal unit coordinate for $m-R-1$ fair steps, then apply the forced step that **changes frequency coordinate $j$**. Call the resulting coordinate $Q$. Integrating the initial difference in the preceding display gives the expected real correlation
$$
 \mathbb E\,\chi\left(2 Q\epsilon |\psi(U)|\,|\sin((\omega_J-\omega'_J)/2)|\right)^R+o(1).
$$

We need the growth law for one coordinate. Before the forced step the norm $r$ obeys the [lattice central limit theorem](mixing_spectrum.md#3-the-two-gaussian-limits). Put $h=e^{m^{1/4}}$. If the retained frequency has magnitude at least $r/h$, the single-bin estimate bounds the conditional probability of $|Q|\le r/h^2$ by $C(h^{-1}+h/r)$. If it is smaller the other coordinate has magnitude at least $r/2$, and the shift second moment gives probability $O(h^{-2})$ for the same event. Also $\Pr(|Q|>rh)=O(h^{-2})$. Since $r$ grows exponentially in probability, $\log(1+|Q|)$ has the same normal limit on centering by $\lambda m$ and scaling by $\nu\sqrt m$. A fixed $R$ changes neither constant.

The random factor multiplying $Q\epsilon$ is bounded and positive almost surely under the limiting independent uniform draws. Its logarithm divided by $\sqrt m$ tends to zero in probability. Also $\log(1/\epsilon)=b_g+o(\sqrt m)$. The characteristic function is bounded by one in magnitude, continuous with value one at zero, and tends to zero at infinity. Separate the normalized logarithm of the argument into values below $-\delta$, above $\delta$, and between them. Let $m\to\infty$ and then $\delta\downarrow0$. If $(b_g-\lambda m)/(\nu\sqrt m)\to a$, the correlation tends to $\Phi(a)$, including either infinite endpoint. The geometric tail of $R$ completes the averaging.

Thus the Bayes risk even with the extra revelations tends to $1-\Phi(a)$. The supremum risk of the original problem is at least as large in the limit. This proves the two stated learning lower bounds.
