# Why the Fourier modes and the trajectory have the same threshold

15 December 2026. Proof draft for the [random shear prediction problem](mixing.md). Norms are Euclidean. All Fourier inner products use uniform probability measure. The proof first analyzes derivatives in continuous coordinates, then the integer walk obtained by averaging squared Fourier coefficients. A final smoothing step explains the factor of two in the log width.

## 1. Continuous derivative products

On a fixed trajectory each next derivative matrix, conditionally on the past, has law
$$
 M=I+Z e_j e_i^\top,\qquad
 i\text{ fair},\quad j=3-i,\qquad
 f(z)=\frac8{3\pi A}(1-z^2/A^2)_+^{3/2}
$$
for the density of $Z$. Indeed $Z=u\cos(x_i+\theta_{ic})-v\sin(x_i+\theta_{ic})$ and the disk law is rotationally symmetric. The density is the marginal of the uniform sphere in six real coordinates. The matrices are independent with this same law even if the phase estimate came from an earlier independent training experiment. The transpose law is identical. Both $M$ and its inverse have norm at most $s=(\sqrt{A^2+4}+A)/2$ by the two singular values of a shear.

Let $v$ be a unit direction, identifying antipodes. Write $\xi(M,v)=\log\|Mv\|$ and $T_M v=Mv/\|Mv\|$ on this projective circle. Let $\mathcal P$ be the transition operator of the directions. We use three explicit facts.

* The mean $g(v)=\mathbb E\xi(M,v)$ has a **uniformly positive** minimum. Put $x=v_1^2$, $y=v_2^2$, $t=Z^2$. Multiplying the four squared lengths for the two signs and two choices of axis gives
$$
 1+2t(x-y)^2+2t^2 xy+\big(t^2xy-t(x-y)^2\big)^2 .
$$
It exceeds one for $t>0$. Take one eighth the logarithm, average and use compactness.
* The direction kernel has a common probability component with positive weight in two steps. With probability at least $1/2$ the first shear holds a largest coordinate. The ratio of the other coordinate to it starts in $[-1,1]$ and gains $Z$. Its new density is bounded below on that same interval since $A>2$. In either chart restrict to ratios close to $+1$. In a common chart these two laws both dominate a positive multiple of Lebesgue measure on a fixed neighborhood of slope one if the first ratio interval extends **slightly** beyond one, which it does since $A>2$. The common component already holds in one step. Following with either choice of axis puts positive density on the whole projective circle. This gives a unique invariant probability $\pi$ of full support and geometric convergence uniformly in the starting point. For example, removing the common mass at each step contracts total variation by a fixed factor.
* For a Hölder function $G$, the Poisson solution
$$
 h_G=\sum_{j\ge0}\mathcal P^j(G-\pi G)
$$
is bounded and Hölder with some positive exponent. Uniform norms decay geometrically. The Hölder seminorms grow at most exponentially since $T_M$ has a common Lipschitz bound. Taking the smaller of the sup norm bound and this difference bound, or interpolating with a sufficiently small positive exponent, gives a summable geometric series in a weaker Hölder norm.

Define
$$
 \lambda=\pi g,\qquad h=h_g,\qquad
 D(M,v)=\xi(M,v)-\lambda+h(T_M v)-h(v),\qquad
 V(v)=\mathbb E D(M,v)^2,\qquad \nu^2=\pi V.
$$
Here $0<\lambda<\log s$, the strict upper inequality following from $|Z|<A$ almost surely. The conditional mean of $D$ is zero. Also $\nu>0$. Otherwise continuity and full support would force $D$ to vanish identically, even at $Z=0$ where it is $-\lambda$. Both $g$ and $V$ satisfy the regularity used above. The sum of the log increments is $\lambda m$ plus a martingale and a bounded end correction. We give the Gaussian limit for both processes together below.

## 2. A walk on the integer lattice

For a unit Fourier wave $e^{ik\cdot x}$, composition with a shear that updates $x_j$ multiplies it by
$$
 e^{i k_j [u\sin(x_i+\theta_{ic})+v\cos(x_i+\theta_{ic})]} .
$$
The uniform phase in the disk law removes every cross term between different Fourier indices of this multiplier on averaging. Thus an input second moment diagonal in Fourier coordinates remains diagonal under an independent command. Begin with the terminal query. The random $\gamma$ diagonalizes the two signs and gives mass $1/2$ to each of $\pm e_I$. Equivalently one can begin with $+e_I$ for the complex wave. Draw commands backwards. The frequency $K$ keeps its $j$ coordinate and adds a random integer $D_l$ to the other one, with $l=K_j$. Its probabilities $p_l(b)$ are the mean squared moduli of the multiplier coefficients. Their sum is one by Parseval. Their characteristic function is
$$
 \mathbb E e^{itD_l}=\phi(2l\sin(t/2)),\qquad \phi(t)=\int_{\mathbb R}e^{itz} f(z)\,dz.       \tag{1}
$$
Indeed take the correlation of the multiplier at two angles distance $t$ apart. The coefficient of $(u,v)$ in the exponent difference has length $2|l\sin(t/2)|$. This also shows the probabilities are even in $b$ and $l$, so the walk is symmetric and doubly stochastic on $\mathbb Z^2\setminus\{0\}$. For $l=0$ there is no change. For $l\ne0$ every integer shift has positive probability. In the power series of the multiplier in the radial amplitude, the first term contributing at frequency $b$ has order $|b|$ and nonzero coefficient. A positive interval of small radii is available.

### Accuracy of the continuous approximation

Since $f$ has integrable second derivative, $|\phi(t)|\le C/(1+t^2)$ by integration by parts. Fourier inversion in (1) gives, uniformly in integers $b$ and $l\ne0$,
$$
 p_l(b)=\frac1{|l|}\left(f(b/|l|)+O(|l|^{-1/3})\right),
 \qquad \sup_b p_l(b)\le C/|l| .                                     \tag{2}
$$
Set $z=|l|t$ in the integral. Through $|z|=|l|^{1/3}$ use the bounded derivative of $\phi$ and the sine error $O(|z|^3/l^2)$. Beyond this, $|2l\sin(t/2)|\ge2|z|/\pi$ on the inversion interval. Both tails have integral $O(|l|^{-1/3})$. This proves (2). Summing on $|b|\le A|l|+1$ and using total probability also bounds the tail outside. The law differs in total variation by $O(|l|^{-1/3})$ from rounding $lZ$ to the nearest integer. We also have $\mathbb E D_l^2=l^2\mathbb E Z^2$ by differentiating (1), or by Parseval for the first derivative.

Write $R=\|K\|\ge1$ and $v=K/R$. One can couple the new lattice frequency $K'$ to a continuous shear $MK$ so that, except with probability $O(R^{-1/6})$,
$$
 \|K'-MK\|/R\le 2 R^{-1/4}.
$$
For $|l|\ge\sqrt R$ use the rounding comparison. For smaller $|l|$ use $|lZ|\le A\sqrt R$ and the second moment bound to exclude $|D_l|>R^{3/4}$. Enlarge constants on bounded sets. Since $\|Mv\|\ge1/s$, direction and log increment differ by $O(R^{-1/4})$ on the good event at large $R$. The negative part of $\xi'=\log(\|K'\|/R)$ is at most $\log R$ and the positive part has uniformly bounded moments of every fixed order by the bound on $\mathbb E D_l^2/R^2$. Cauchy–Schwarz on the exceptional event therefore shows the following.

* In conditional expectation, replacing $(\xi',K'/\|K'\|)$ by $(\xi(M,v), T_M v)$ in any fixed polynomial in the first entry with Hölder coefficients in the second costs $O(R^{-\eta})$ for some $\eta>0$. The constants are uniform in $v$.
* There are $a>0$, $\rho<1$ and $R_0<\infty$ such that for $R>R_0$,
$$
 \mathbb E[(\|K'\|/R)^{-a}\mid K]\le\rho .
$$
Choose $a<1/6$ sufficiently small. The continuous bound follows from uniform positive mean log growth and bounded increments by Taylor expansion. On the exceptional event the lattice contribution is at most $O(R^{a-1/6})$.

### Escape even from a single low mode

The last inequality stopped at first entrance to $R\le R_0$ bounds the probability of ever reaching that ball from $R>R_0$ by $(R_0/R)^a$. Indeed stop the nonnegative supermartingale $R^{-a}$ at the entrance or after a finite number of steps and then increase the step count. From the finite ball the walk can, with a uniformly positive probability, make a jump far enough that its return probability is at most $1/2$. Use a nonzero coordinate and the strict positivity of all shift probabilities there. It follows by conditioning at visits that there are almost surely finitely many visits to the ball. We may enlarge $R_0$ to get positive conditional mean log growth bounded away from zero outside.

The centered log increments have bounded second moments. Their average tends to zero almost surely, for instance by convergence of their martingale series with weights $1/t$ and summation by parts. Consequently $R_t=\|K_t\|$ grows at least exponentially eventually almost surely. All conditional approximation errors $O(R_t^{-\eta})$ above are summable almost surely. There was no assumption of a large initial frequency.

## 3. The two Gaussian limits

Use $v_t$ for the direction in either chain and $\xi_t$ for the log increment from step $t-1$ to step $t$. Correct $\xi_t-\lambda$ by $h(v_t)-h(v_{t-1})$ and subtract the conditional mean of this result to obtain a martingale difference $d_t$. The subtracted means are zero in the continuous case and absolutely summable almost surely for the integer walk. Conditional variances $v_t^*=\mathbb E_{t-1}d_t^2$ differ from $V(v_{t-1})$ by errors of the same type. Third absolute moments are uniformly bounded conditionally, by the comparison or the direct bounded-increment estimate.

Apply the Poisson solution $h_V$ to $V-\nu^2$. Summing the identity $V-\nu^2=h_V-\mathcal P h_V$ gives bounded end terms, bounded martingale differences and a summable approximation error. Hence $m^{-1}\sum v_t^*\to\nu^2$ almost surely. For completeness the Gaussian limit follows by expanding conditional characteristic functions. For fixed $u$, the conditional expectation of
$$
 \exp(iu d_t/\sqrt m+u^2 v_t^*/(2m))
$$
is $1+O_u(m^{-3/2})$. All products through $m$ are uniformly bounded in modulus. Telescoping expectations gives a limit of one for the product's expectation. Replacing the real exponent sum by its constant limit is valid by bounded convergence. We obtain
$$
 \frac{\log R_m-\lambda m}{\nu\sqrt m}\Rightarrow N(0,1).
$$
For derivatives, $R_m$ here is $\|M_m\cdots M_1 v_0\|$ for any unit starting vector independent of the matrices.

For the integer walk the same assertion holds with the largest radius through step $m$. In the corrected sum the end terms and summed conditional errors are uniformly $O_p(1)$. The maximum martingale magnitude through $m$ is $O_p(\sqrt m)$ by its second moment maximal inequality. Thus with probability tending to one, no time more than $m^{3/4}$ before the end attains the maximum. On the remaining interval the maximum martingale difference from its value at the start of that interval is $O_p(m^{3/8})$. The positive linear trend therefore makes the gap between the two log radii $o_p(\sqrt m)$.

## 4. Spreading mass around each large radius

A large radius alone would not show that an arbitrary feature space needs large dimension. Here two fresh shears smooth the frequency law in **both** coordinates.

Use disjoint pairs of steps in the last $\lceil\log m\rceil$ pairs. At any nonzero frequency, with probability at least a fixed $p_0>0$, the first step holds a largest coordinate, the updated coordinate has new magnitude at least a fixed positive multiple of the incoming radius, and the next step holds that updated coordinate. Indeed the first choice has probability at least $1/2$, the shift has a fixed chance to add in the outward direction with magnitude at least $|l|/2$ by (2) and positivity at bounded $|l|$, and the next choice is an independent coin. Call these pairs successful. With probability tending to one at least one succeeds. Also all single-step radius ratios in this final stretch are at most $s+1$ with probability tending to one, by the coupling and eventual exponential escape. For example on the event that every previous radius there exceeds $\exp(c m)$, the union bound on bad transitions with such starting radius is $O(\log m\,e^{-cm/6})$ for sufficiently small $c>0$.

Fix a candidate radius $R$. If the final radius is at least $R$, except for these events a successful pair starts above $R/m^C$. For any given starting mode there, the probability of both success and any particular output mode is at most $C'm^{2C}/R^2$. Given either choice of axes the target specifies the two shifts uniquely. Apply (2) first to the held largest coordinate and then to the newly large coordinate. Average over starting modes and use double stochasticity, which cannot increase a largest point mass, for the remaining transitions. Sum this bound over the candidate pairs. For any weights in $[0,1]$ of total at most $r$, the mass they collect at radii above $R$ is therefore at most
$$
 o(1)+C'(\log m)m^{2C} r/R^2 .
$$
The exceptional probability is independent of $R,r$ and the weights. Taking $R=\sqrt r\,e^{m^{1/4}}$ proves the last property in the [risk calculation](mixing.md#from-growth-to-risk).
