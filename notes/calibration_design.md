# Choosing the distribution of a hidden setting

15 December 2026 UTC. [The estimation rate](settings.md) leaves a design question open. If we can change the population of systems we see in training, **how often should we draw the most extreme settings?** The learner knows the population and sees one noisy measurement for each realized setting. A constant calibration error in the quadratic term can destroy a long forecast.

Here we isolate the information about the highest coefficient at a fixed energy. There is a sharp distinction between a balanced design with exact observations and an optimal design with a noisy sensor. For a quadratic and a symmetric population the optimal total mass on the two extremes is **strictly between one third and one half**, for every finite positive Gaussian noise level. Both the noiseless limit and the very noisy limit give one half. We also give a reduction to at most $r+1$ settings in any degree and the exact leading information constant at high noise.

The optimum for ordinary polynomial regression is classical. See [Kiefer and Wolfowitz (1959)](https://doi.org/10.1214/aoms/1177706252) and the [historical account in Studden (1968)](https://dml.mathdoc.fr/item/1177698123/). Design with covariate errors is also an established subject. For example [Konstantinou and Dette (2017)](https://onlinelibrary.wiley.com/doi/full/10.1002/asmb.2226) consider Bayesian determinant criteria for nonlinear regression with noisy covariates. The calculation below uses a random latent draw with its full mixture likelihood and one coefficient of interest. It does not establish priority.

## The local criterion

Draw $X$ from a probability distribution $\pi$ on $[-1,1]$, and measure $W=X+sZ$ with $Z$ standard Gaussian. Here $s=\nu/D$ is a noise ratio, independent of smoothness in the energy variable. For the training pulse at one interior energy $P$ from the [earlier construction](settings.md#construction-using-noisy-inputs-only), observe
$$
 Y=\sqrt P\left[1-\cos\left(\sum_{j=0}^r a_j(DX)^j\right)\right]+\sigma\epsilon
$$
with independent standard normal $\epsilon$, $D>0$ and $\sigma>0$. Settings and sensor noise are independent. Use the point $a_0=w_0=1.4$ with all other coefficients zero. Here $Y$ is independent of $W$. Differentiate the mixture density under its integral, justified by boundedness of $X$ and Gaussian tails. The score for a perturbation of the angular speed by $v(X)$ is
$$
 \frac{\sqrt P\sin(w_0)}{\sigma}\epsilon\,\mathbb E[v(X)\mid W].
$$
The efficient information for $a_r$ is the squared length of its score after orthogonal projection off the scores of the other coefficients. It equals $P\sin^2(w_0) D^{2r}V_r(\pi,s)/\sigma^2$, where
$$
 V_r(\pi,s)=\min_{p\ {\rm monic},\,\deg p=r}\mathbb E\left[\mathbb E[p(X)\mid W]^2\right].
$$
The lower powers of $X$ span the nuisance directions. Scaling each by a nonzero power of $D$ leaves their span unchanged. At positive noise, for a finite design with masses $p_i$ on $x_i$, put $q_i(w)=p_i\varphi_s(w-x_i)$ with $\varphi_s$ the normal density of standard deviation $s$. With $v_i=(1,x_i,\ldots,x_i^r)^\top$, the information matrix after dropping common factors and individual powers of $D$ is
$$
 G=\int\frac{(\sum_i q_i v_i)(\sum_i q_i v_i)^\top}{\sum_i q_i}\,dw.
$$
For nonsingular $G$, $V_r=1/(G^{-1})_{rr}$ using indices from zero. The corresponding least-squares residual formula avoids a direct inverse.

No information is available in this criterion for a law with at most $r$ support points. A monic polynomial can vanish at every point. With more than $r$ points the criterion is positive. For a polynomial $p$ use the [Gaussian correction](settings.md#construction-using-noisy-inputs-only) $\tilde p$ so that $\mathbb E[\tilde p(W)\mid X]=p(X)$. If $\mathbb E[p(X)\mid W]=0$ then $\mathbb E[p(X)^2]=\mathbb E[p(X)\tilde p(W)]=0$, so the basis has full rank.

The criterion is specific to the null and to this short interrogation. It ignores training algorithms. A protocol in which the experimenter observes the actual setting or even the index of a deterministic treatment can have much more information.

## A finite optimum in every degree

There is an optimal design with exactly $r+1$ points, including the two endpoints. This holds at every finite noise level, even if all distributions are allowed.

First fix a monic polynomial $p$. Its objective is continuous under weak convergence of the design. For $s=0$ use ordinary integration of a continuous function. For positive $s$ use the displayed density formula with sums replaced by expectations. The denominator is positive, and the integrand is dominated by $\max |p|^2$ times the largest Gaussian density at that observation among centers in $[-1,1]$, an integrable function. The infimum is upper semicontinuous, so a maximum exists by compactness. It is positive by the full-rank argument.

At any optimal design let $g(W)$ be the residual score $\mathbb E[p(X)\mid W]$ achieving the minimum. This is bounded and continuous on the observation support. Its defining constraints are $\mathbb E[X^k g(W)]=0$ for $0\le k<r$. For any function $h$ satisfying those constraints under a given design,
$$
 2\mathbb E[X^r h(W)]-\mathbb E[h(W)^2]\ \le\ V_r(\pi,s),
$$
by completing the square with the residual for that design. Equality holds for $g$ at the original design.

Keep $g$ fixed. Both the $r$ constraints and the expression on the left are linear averages over $X$ of continuous functions of $X$. Maximize the last coordinate of their joint convex hull with the first $r$ coordinates zero. This optimum is on a face of dimension at most $r$, or the whole hull has dimension at most $r$. By the finite-dimensional convex hull theorem it is a convex combination of at most $r+1$ points. Equivalently, eliminate affinely dependent vectors while preserving all coordinates within a supporting hyperplane. The new distribution still satisfies the constraints, so the inequality shows it also attains the optimum. Positivity forces at least $r+1$ points.

Finally, an interval of support shorter than two can be expanded affinely onto $[-1,1]$ by a factor $b>1$. Changing the variable in the monic minimization multiplies the value by $b^{2r}$ and changes $s$ to $s/b$. Less noise cannot decrease the value since one can add independent Gaussian noise to the more accurate observation and apply conditional Jensen. Thus an optimum spans the whole interval.

## Two limiting designs

Let $H$ be the monic orthogonal polynomial of degree $r$ for the design, and $M=\mathbb E H^2$. First suppose the support has at least $r+1$ points. The roots are real, distinct and in $[-1,1]$ by the sign-change argument in [the rate proof](settings.md#a-family-that-is-hard-to-tell-apart). At zero noise $V_r=M$. For every $s$,
$$
 \frac{M^2}{\displaystyle\sum_{j=0}^r
   (s^{2j}/j!)\mathbb E[H^{(j)}(X)^2]}
 \ \le\ V_r(\pi,s)\ \le\ M.
$$
The upper bound uses $H$ in the objective and Jensen. For the lower bound take any monic $p$. Then $\mathbb E[p(X)\tilde H(W)]=\mathbb E[p(X)H(X)]=M$. Apply Cauchy–Schwarz after conditioning on $W$. The denominator follows by expanding the corrected polynomial as $\tilde H(X+sZ)=\sum_j H^{(j)}(X)s^j{\rm He}_j(Z)/j!$, using the generating function $\exp(tZ-t^2/2)$ of the probabilists' Hermite polynomials. The expectation of two such generating functions is $\exp(tu)$, giving orthogonality and squared norms $j!$. Thus $V_r\to M$ at small noise for each fixed design.

At large noise the following stronger, relative estimate holds uniformly over designs of full rank.
$$
 V_r(\pi,s)=\frac{M^2}{r!s^{2r}}\big[1+O_r(s^{-2})\big].
$$
The preceding lower bound suffices from below since $H^{(r)}=r!$ and the other derivatives are uniformly bounded. For the upper bound take $p=H$, put $h=1/s$ and write $U=\exp(hXy-h^2X^2/2)$. The resulting upper bound is
$$
 J(h)=\int \varphi(y)\,(\mathbb E[H U])^2/(\mathbb E U)\,dy.
$$
For every smooth $F$ the interpolation error at the $r$ roots of $H$ gives
$$
 |\mathbb E[H(X)F(X)]|\le M\,\max|F^{(r)}|/r!.
$$
Indeed the interpolation polynomial integrates to zero against $H$, and the residual is bounded by $|H|\max|F^{(r)}|/r!$. Applied to each of the first $2r+2$ derivatives of $U$ with respect to $h$ and to $U$ itself, the inequality bounds the corresponding derivatives of $\mathbb E[HU]$ by $C_r M (1+|y|)^{C_r}e^{|y|}$ for $|h|\le1$. The denominator is at least $e^{-|y|-1/2}$ and its derivatives have the same kind of bound without $M$. Gaussian tails therefore justify the Taylor expansion of $J(h)/M^2$ with a uniformly bounded remainder through order $2r+1$. Orthogonality and $\mathbb E[HX^r]=M$ give first term $M h^r{\rm He}_r(y)/r!$ in the numerator before squaring. The integral is even in $h$ by reflection in $y$. Consequently $J(h)=M^2 h^{2r}/r!+O_r(M^2 h^{2r+2})$ as claimed.

To maximize $M$ take the scaled Chebyshev polynomial $2^{1-r}T_r$ with $T_r(\cos\theta)=\cos(r\theta)$. Since it is monic, $M\le4^{1-r}$. Equality requires all the mass on its extrema $x_i=\cos(i\pi/r)$ for $i=0,\ldots,r$ and the scaled polynomial itself to be orthogonal to all lower powers. The solution has weights $1/(2r)$ at the two ends and $1/r$ elsewhere. With these weights the sums of $\cos(k i\pi/r)$ vanish for $1\le k<2r$, by pairing the $2r$ roots of unity. The product formula for cosines gives the required orthogonality. Uniqueness follows because the $r$ signed moment constraints form a Vandermonde matrix of rank $r$, and normalization fixes the multiplier.

The optimal value tends to $4^{1-r}$ as $s\to0$ and is asymptotic to $4^{2-2r}/(r!s^{2r})$ as $s\to\infty$. Every sequence of maximizers converges weakly to the same extremal design in both limits. Indeed their $M$ values must converge to its maximum. Defining $M=0$ at deficient designs, upper semicontinuity follows from the monic minimization at $s=0$, so every limit point must maximize $M$. Compactness and uniqueness finish the argument. This deals also with varying designs whose support almost collapses.

## At finite noise, use the center more often

For $r=2$ **among symmetric populations**, an optimal distribution puts total mass $p$ on the two endpoints and $1-p$ at zero. Its endpoint mass is uniquely specified by maximizing the scalar function below. For all $0<s<\infty$,
$$
 \frac13<p_*(s)<\frac12 .
$$
This rules out the classical noiseless weights as an exact optimum even if asymmetric populations are allowed. We do not prove optimality of the symmetric solution in the larger class.

### Why the two radii are 0 and 1

By symmetry the posterior for $X^2$ has even mean as a function of $W$, orthogonal to the conditional mean of $X$. Therefore $V_2=\mathrm{Var}(\mathbb E[X^2\mid W])$. In the finite-support argument above use the symmetric distribution conditional on each radius and an even residual score. Only the mean-zero constraint remains. Thus the same optimal value is attained using just two distinct radii $0\le a<b\le1$. For total mass $p$ at the larger radius write
$$
 f_u(w)=\tfrac12[\varphi_s(w-u)+\varphi_s(w+u)],\quad
 m=(1-p)f_a+p f_b .
$$
The conditional variance formula for a binary indicator gives
$$
 V_2=(b^2-a^2)^2\,p(1-p)\left(1-\int f_a f_b/m\right).
$$
The overlap integral increases with $a$ and decreases with $b$. To verify, differentiate in $a$. The resulting integral is that of $p(f_b/m)^2\partial_a f_a$. For $a<b$ the ratio $f_b/f_a$ increases with $|w|$, since the derivative of its log for $w>0$ is $[b\tanh(bw/s^2)-a\tanh(aw/s^2)]/s^2>0$. Also $|a+sZ|$ increases stochastically with $a\ge0$, seen by differentiating its Gaussian tail at each nonnegative threshold. Holding the increasing multiplier fixed, its expectation thus has nonnegative derivative. In $b$ the multiplier becomes $(1-p)(f_a/m)^2$, decreasing with $|w|$. These differentiations are justified by bounded multipliers at fixed $p\in(0,1)$ and integrable Gaussian derivatives. Expanding the range strictly improves the prefactor as well as weakly reducing overlap. Take $a=0,b=1$.

### How much mass to put at the endpoints

Write $f=f_0$, $q=f_1$, $m=f+p(q-f)$ and
$$
 V(p)=p^2(1-p)^2 B(p),\qquad B(p)=\int (q-f)^2/m .
$$
Take expectations with respect to the probability density $(q-f)^2/(mB)$ and put $v=(q-f)/m$. Then
$$
 (\log V)'=2/p-2/(1-p)-\mathbb Ev,\qquad
 (\log B)''=2\mathbb E v^2-(\mathbb E v)^2.
$$
Since $-1/(1-p)<v<1/p$, the second derivative of $\log V$ is strictly negative, and its first derivative at $p=1/3$ is positive. The endpoint values of $V$ vanish. It remains to prove a strict sign at $p=1/2$.

At equal masses, put $\ell=\log(q/f)$, $H=(q-f)/(q+f)=\tanh(\ell/2)$, and use expectations under $m=(f+q)/2$. Then $\mathbb E_m H=0$ and $V'(1/2)=-\mathbb E_m H^3/2$. The density of $\ell$ is skewed in a useful direction. Put $\tau=1/s$, $A=\tau^2/2$, so $\ell=\log\cosh(\tau w/s)-A$. By change of variable its density under $m$ on $x>-A$ is proportional to
$$
 G(x)=\frac{(1+e^x)\exp[-F(A+x)/(2\tau^2)]}{\sqrt{1-e^{-2(A+x)}}},
 \qquad F(u)=(\operatorname{arcosh}e^u)^2.
$$
For $0<x<A$, $G(x)<G(-x)$. Indeed $F'(u)=2\operatorname{arcosh}(e^u)/\sqrt{1-e^{-2u}}>2u$ for $u>0$. Thus $F(A+x)-F(A-x)>4Ax=2\tau^2x$. In the ratio $G(x)/G(-x)$ this exponential factor more than cancels $e^x$, and the denominator ratio reduces it further. For $x>A$, $G(-x)=0$. Subtract $\tanh^2(A/2)\,\mathbb E_m H=0$ from $\mathbb E_m H^3$, and integrate over positive $x$ using $G(x)-G(-x)$. The factor $\tanh(x/2)[\tanh^2(x/2)-\tanh^2(A/2)]$ has the same sign as that difference on both intervals. The result is strictly positive. This proves the claim.

The improvement can be tiny. The practically consequential issue is first to avoid a support so small that the response of interest disappears altogether. Optimizing masses is a separate question once the support resolves the law.

## Numerical results

[Fixed grid](calibration_design_test.md) · [240 values](../results/sweeps/calibration_design/scores.csv) · [15 optima](../results/sweeps/calibration_design/quadratic.csv) · [135 restarts](../results/sweeps/calibration_design/search.csv) · [Stationary point check](../results/sweeps/design_stationary/manifest.json)

![Mass on endpoint settings and gains for degrees two through four](../results/sweeps/calibration_design.png)

The best improvement among the 15 quadratic ratios was **1.219%** at $s=1$. Moving from weights (.25, .5, .25) to (.22960, .54081, .22960) increased information from .0162352 to .0164331. For scale the noiseless value was .25. At $s=.125$ the total optimal mass at the ends was .49999934. At 16 it was .499515. This is for the symmetric optimum. An unconstrained search found essentially the same weights and support on the five ratios searched. A finite search offers no guarantee in the asymmetric class.

Allowing additional powers changed the size of the observed effect. At $s=.25$, on the cubic design the optimized inner points moved from $\pm.5$ to approximately $\pm.44009$, for a **5.83%** increase. In degree four the inner nonzero points moved from $\pm1/\sqrt2$ to $\pm.64485$ with probabilities .26259 each. The mass at zero was .24579 and each extreme received .11452, increasing the criterion by **15.61%**. These locations and weights are rounded from the numerical solutions. A better design establishes suboptimality of the old design even if the search missed a global optimum.

All computations in the table use the full Gaussian mixture. On positive noise the two composite integration orders gave a largest relative discrepancy of $1.31\times10^{-7}$ across degrees and fixed designs. At the highest noise, independent 60-digit Gaussian quadrature on the extremal distributions agreed to relative error $1.28\times10^{-8}$ or smaller. The two integration orders agreed to better than $6\times10^{-14}$ relative on all 135 local search results. At each of the 15 search conditions, objective values agreed across nine starts to relative error below $7\times10^{-14}$. One of those line searches terminated abnormally. A separate solution of the stationarity equations for it gave the same information to that tolerance, with positive eigenvalues of the numerical Hessian of negative log information. These checks do not remove optimization uncertainty.

The information here is for an infinitesimal change at a setting-independent law. It can be very different from information away from that point, especially when the output itself reveals the latent setting.
