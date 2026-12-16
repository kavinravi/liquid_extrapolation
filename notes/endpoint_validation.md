# Can we reject a wrong short transition using only long transitions?

Research draft, 15 December 2026 UTC. Consider a trained candidate at a time for which no labels have ever been collected. One could fit a separate estimator at that time and check agreement. The [estimation bound](endpoint_rates.md) would then set the resolution. A test can do better. It uses a weighted difference **within** each late observation, and multiplies two **independent** estimates of that difference. The independence is across estimates of the entire residual.

## Statistical experiment and result

Use the exact start, uniform random duration on $[1,2]$, periodic velocity $v$ with $\|v\|_{C^s}\le M$, and lifted displacement observation $Y=G_T(X)-X+\xi$ of [the estimation problem](endpoint_rates.md#result). For a fixed $0<t\le 1/2$ supply a candidate $Q$ independently of the $n$ validation records. Assume it is a diffeomorphism of the lift commuting with integer translations, $\|Q-I\|_{C^s}\le M_1 t$ and $\|DQ^{-1}\|_\infty\le M_1$ for a fixed sufficiently large $M_1$. This includes the true maps and smooth competitors with the same uniform bounds. The learned map need not compose. For the estimator below one must be able to integrate its known displacement against trigonometric tests and evaluate its inverse and inverse Jacobian determinant. These are real computational restrictions.

Write $D(Q)=\|Q-G_t\|_2^2$ under uniform new starts. Test $D(Q)=0$ against $D(Q)\ge r$, uniformly over candidate and truth. Let $r_n(t)$ be the smallest squared separation (infimum) at which both error probabilities can be made at most $1/4$. The upper bound uses independent centered conditional noise with bounded conditional second moment. For the lower bound fix positive Gaussian variance. For integer $s\ge2$ and $s\ge 1+d/4$, up to fixed positive constants,
$$
 \boxed{\displaystyle
 r_n(t)\asymp \min\left\{
 t^2 n^{-2s/(2s+d/2+2)},\
 t^{d/(2s+d/2)} n^{-2s/(2s+d/2)}
 \right\}.}                                                    \tag{1}
$$
Constants are uniform in $t$ for sufficiently large $n$. Only the lower bound here needs the second smoothness restriction. The candidate in the worst case can depend on $n$ and $t$. The upper bound also provides an oracle inequality for selection among several models. A finite-sample test with specified numerical size needs known bounds on the nuisance constants or a separate calibration result.

## A residual with observable coefficients

Take $w$ supported inside $[1,1+b]$, $b<1/2$, as in the [shifted weight argument](endpoint_rates.md#estimation-by-shifting-the-weight). Set $A(x)=\int w(r)G_r(x)\,dr$ and $A_t(x)=\int w(r-t)G_r(x)\,dr=A(G_t(x))$. Then
$$
 H_Q=A\circ Q-A_t,\qquad a^2 D(Q)\le\|H_Q\|_2^2\le B^2 D(Q)
$$
for fixed uniform bi-Lipschitz constants. Although $A$ has a linear part, $H_Q$ is periodic. For a scalar periodic test $\phi$ define the change of variables
$$
 (P_Q\phi)(x)=\phi(Q^{-1}x)\,|\det DQ^{-1}(x)|.
$$
One record supplies the vector
$$
 Z_\phi=\int\phi(x)(Q(x)-x)\,dx+
 \left[w(T)P_Q\phi(X)-w(T-t)\phi(X)\right]Y.                  \tag{2}
$$
Its expectation is exactly $\int\phi H_Q$. To verify this, write the two late maps as identity plus periodic displacements, change variables only in the displacement composed with $Q$, and use conditional centering. Formula (2) needs no endpoint measurement at $Q(X)$ and no labels at $t$. A uniform start distribution is used here. A known positive sampling density can be handled by dividing the random summand by the joint density relative to the uniform design.

Take an orthonormal real trigonometric system on the frequency cube of radius $K$ in sup norm, including the constant. Stack (2) over all tests and output components to get $Z$ of dimension $p=d(2K+1)^d$. Let $h=\mathbb E Z$ and $S=\|h\|^2=\|\Pi_K H_Q\|_2^2$.

**Signal.** For all sufficiently large $K$,
$$
 c D(Q)-C t^2 K^{-2s}\le S\le B^2 D(Q).                     \tag{3}
$$
In fact set $e=Q-G_t$ and $J(x)=\int_0^1 DA(G_t(x)+u e(x))\,du$. Then $H_Q=Je$, $\|e\|_{H^s}\le Ct$ and $J$ is a uniformly bounded Lipschitz periodic matrix. Uniformly approximate $J$ in operator norm within $a/2$ by a trigonometric matrix $J_0$ of fixed degree $K_0$ independent of $Q,v,t$. For instance a product Fejér kernel gives a uniform approximation by the common modulus of continuity. The product $J_0\Pi_{K-K_0}e$ belongs to the tested space. The optimal projection residual therefore has norm at most $(a/2)\|e\|_2+C t K^{-s}$ for $K\ge2K_0$. Apply the lower bound on $\|H_Q\|_2$ and square, or subtract squared norms using orthogonality. This step avoids assuming an extra spatial derivative of the late flow map.

**Noise.** The covariance operator of $Z$ has norm at most
$$
 L_K=C\min(1,t^2 K^2).                                      \tag{4}
$$
Test any unit vector of coefficients, corresponding to a vector trigonometric polynomial $\phi$ of $L^2$ norm one. The known integral is deterministic. By the bounded conditional second moment of $Y$ it suffices to bound the squared norm of the bracket in (2). The unscaled bound follows by change of variables and bounded inverse Jacobian. For the small bound, the weight change costs $O(t)$ in norm and $\||\det DQ^{-1}|-1\|_\infty=O(t)$. For small $t$, interpolate the identity and $Q^{-1}$ linearly. Their derivatives differ by $O(t)$ and every interpolant has bounded density change. Integrating the derivative of $\phi$ along this path gives
$\|\phi\circ Q^{-1}-\phi\|_2\le Ct\|\nabla\phi\|_2\le CtK$.
For $t$ bounded below use the unscaled estimate with a larger constant. These arguments yield (4) for every unit vector. They use the covariance operator, rather than a sum of independent noise assumptions across frequencies.

## Test and selection

Divide a block of independent observations into two halves of size $m$. Compute $\widehat S=\langle\bar Z_1,\bar Z_2\rangle$. It has mean $S$ and, writing $\Sigma$ for the covariance of one $Z$,
$$
 {\rm Var}(\widehat S)=2 h^\top\Sigma h/m+\operatorname{tr}(\Sigma^2)/m^2
 \le 2 L_K S/m+p L_K^2/m^2 .
$$
The equality follows from independence of the two halves and centering the two averages. For a heteroskedastic design with distinct observation laws the same upper bound holds by bounding each covariance separately, provided the means agree. The score may be negative. A one-sided threshold of order $L_K\sqrt p/m$ controls the null by Chebyshev, and a sufficiently large multiple of the same scale for $S$ controls the other error. Equations (3) and (4) give the upper bound
$$
 C\left[t^2 K^{-2s}+\min(1,t^2K^2)K^{d/2}/n\right].
$$
Use $K=\lceil n^{1/(2s+d/2+2)}\rceil$ for $t\le n^{-1/(2s+d/2+2)}$, and $K=\lceil(nt^2)^{1/(2s+d/2)}\rceil$ otherwise. This gives (1).

For $N$ candidates independent of validation, apply the same calculation on $b_0$ disjoint blocks and take the median for each candidate. Chebyshev gives $|\widehat S-S|\le S/2+C L_K\sqrt p/m$ on a block with probability at least $7/8$ for a sufficiently large constant. Choose an odd $b_0$ of order $\log(2N/\delta)$ with $b_0\le n/2$ and $m=\lfloor n/(2b_0)\rfloor$. A binomial tail bound and a union bound give the same inequalities for all medians with probability at least $1-\delta$. Minimize the median to obtain
$$
 D(\widehat Q)\le C\left[\min_j D(Q_j)+t^2K^{-2s}+
      L_K K^{d/2}\log(2N/\delta)/n\right].                    \tag{5}
$$
The statement is for a fixed common $K$. Choosing it at the preceding scale with $n$ replaced by $n/\log(2N/\delta)$ gives the corresponding selection guarantee when this effective sample size is sufficiently large. No independence across candidate scores is needed. Exact access to $Q$ in (2) is assumed throughout.

## Matching testing obstruction

Use the coordinate perturbations of the [estimation proof](endpoint_rates.md#why-the-powers-are-necessary), with independent uniform **signs** $\theta_j\in\{-1,1\}$ in every cube and coordinate change $H_\theta=I+A_0 f_\theta e_1$ where
$$
 f_\theta(x)=\sum_j\theta_j\psi(kx-j),\qquad
 c=c_0\min(1,1/(kt)),\qquad A_0=\lambda/(c k^{s+1}).
$$
Here $k$ is the testing cutoff above, $N_0=k^d$, and $c_0,\lambda$ are sufficiently small fixed constants chosen in that order. The null is constant translation of speed $c$ with its true candidate $Q(x)=x+ct e_1$. The alternative has flow $G_r^\theta=H_\theta^{-1}(H_\theta(x)+cr e_1)$. It satisfies the same velocity bounds. On a fixed fraction of each cube the sign changes the speed relative to $c$ by at least a constant times $\lambda k^{-s}$ during the entire query, since $kct$ is small. Thus $D(Q)\ge C_1\lambda^2 t^2 k^{-2s}$ for every sign vector.

Subtract the null displacement from the observations. At a late start and duration $z=(x,r)$ the alternative mean is, uniformly,
$$
 A_0 \sum_j \theta_j b_j(z)e_1+O(A_0^2 k),\qquad
 b_j(z)=\psi(kx-j)-\psi(k(x+cr e_1)-j),
$$
with periodic continuation. This follows directly by rearranging the coordinate identity, using $\|G_r^\theta(x)-x-cr e_1\|\le C A_0$ and $\operatorname{Lip}(f_\theta)\le Ck$. Replacing the means by their linear terms costs at most $C n A_0^4 k^2$ in Gaussian relative entropy, uniformly in signs. By the cutoff choice $n A_0^2\le C \lambda^2 k^{d/2}$ and $A_0\le C\lambda k^{-s}$. Thus the cost is at most $C\lambda^4 k^{d/2+2-2s}$, bounded by $C\lambda^4$ in the stated regime. This is where the extra condition on smoothness enters.

For the linear experiment write $b=(b_j)$, $V=\mathbb E bb^\top$. Its operator norm is at most $C/N_0$, since the bumps have disjoint supports at each of the two positions and both positions are uniform for each fixed duration. Also $|\theta^\top b|\le C$. For independent copies of the signs, the likelihood-ratio second moment of the uniform mixture relative to the null equals
$$
 \mathbb E_{\theta,\theta'}\left(\mathbb E_z
 \exp\left[\frac{A_0^2}{\sigma^2}(\theta^\top b)(\theta'^\top b)\right]\right)^n
 \le \exp(C n A_0^4)\,
 \mathbb E_{\theta,\theta'}\exp\left[\frac{n A_0^2}{\sigma^2}\theta^\top V\theta'\right].
$$
The inequality follows from a second-order remainder bound and the uniform bound on the two signed sums. Conditional on $\theta$, the product of the hyperbolic cosines is at most $\exp(C n^2 A_0^4\|V\theta\|^2)$, hence at most $\exp(C n^2 A_0^4/N_0)$. The entire second moment is at most $\exp(C\lambda^4)$ by our choices. The linear mixture is close to the null in total variation by Cauchy–Schwarz. The actual mixture is close to the linear mixture by Pinsker's inequality and convexity of total variation. Choose $\lambda$ so the sum of these distances is strictly less than $1/2$. The null error plus the worst alternative error must then exceed $1/2$. This proves the lower bound in (1).

The separation is for a validation experiment with an externally supplied candidate. It is not a minimax lower bound for choosing among two given maps promised to contain the truth. Distinguishing two specified alternatives can be much easier.
