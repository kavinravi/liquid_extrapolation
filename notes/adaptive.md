# The exact price of linear observations in the switching experiment

15 December 2026 UTC. The [dimension result](evidence.md#the-dimension-theorem) gives the order $d^{-3}$ of the best excess squared loss from $d$ linear measurements. The [two-sum calculation](bridge_constant.md) gives a constant **within** one measurement design. Here we optimize the leading constant over **all** linear measurements, including adaptive choices. The optimum differs for fixed and adaptive measurements. Three batches suffice to reach the fully adaptive constant. One of them has a single measurement.

The key is that terminal errors caused by flipping the hidden sign at two different times can have opposite signs. The first pass estimates those signed sensitivities. The second pass can then pair fluctuations with opposite effects. One last measurement recovers all the cross terms. This gives an asymptotic gain even over allocating additional modes according to the magnitude of the sensitivity.

## Result

Use the same $n$ steps with independent flip probability $(1-e^{-\kappa/n})/2$, fair initial sign and $X_i=\sqrt{q/n}\,\theta_i+Z_i$ with independent standard normal noise. Fix $\kappa,q>0$. Let $F$ be the exact posterior mean of $\theta_n$. A procedure requests at most $d$ real linear forms of $X$ and returns a number $Y$. Directions may use separate randomization, the known parameters and, for adaptive procedures, all earlier answers. Costs count the scalar answers, without charging arithmetic, passes over the data or precision. Write $R_{\rm fix}$ and $R_{\rm ad}$ for the respective infima of $\mathbb E(Y-F)^2$. This is excess loss relative to the best prediction of the actual sign.

For the limiting constants use a fair continuous sign process $\theta(t)$ changing at Poisson times of intensity $\kappa/2$. Let $W$ be an independent Brownian motion. Define
$$
 S(t)=\sqrt q W(t)+q\int_0^t\theta(s)\,ds,\qquad
 R(t)=S(t)-\frac{\kappa}{2}\int_0^t\sinh(2R(s))\,ds,
$$
$$
 H(t)=-\sinh(2R(t))\,\mathrm{sech}^2 R(1)
 \exp\left(-\kappa\int_t^1\cosh(2R(s))\,ds\right).
$$
Here $H(t)$ is the limiting derivative of the terminal prediction with respect to inserting a small extra flip probability at time $t$. Write $H_\pm=\max(\pm H,0)$ and define
$$
\begin{aligned}
 C_{\rm fix}&=\left(\int_0^1(\mathbb E H(t)^2)^{1/4}\,dt\right)^4,\\
 C_{\rm mag}&=\mathbb E\left(\int_0^1\sqrt{|H(t)|}\,dt\right)^4,\\
 C_{\rm ad}&=\mathbb E\left[\left(\int_0^1\sqrt{H_+(t)}\,dt\right)^4+
                       \left(\int_0^1\sqrt{H_-(t)}\,dt\right)^4\right].
\end{aligned}
$$
The expectations are under the joint observation law above. Throughout, a fourth power inside an expectation is applied to the integral **before** averaging.

For any sequence $d\to\infty$, $d/n\to0$,
$$
 \boxed{
 \lim d^3 R_{\rm fix}=\frac{2\kappa^2 q^2}{3\pi^4} C_{\rm fix},
 \qquad
 \lim d^3 R_{\rm ad}=\frac{2\kappa^2 q^2}{3\pi^4} C_{\rm ad}.
 }
$$
A two-batch construction attains the intermediate expression with $C_{\rm mag}$. We make no optimality claim for that batch count. In fact
$$
 0<C_{\rm ad}< C_{\rm mag}\le C_{\rm fix}.
$$
The final inequality is Minkowski's inequality in fourth norm. For strict improvement over magnitude allocation, the continuous input process has positive probability in a small uniform tube about any prescribed smooth path from zero. This follows from Brownian full support conditional on each sign path. One can prescribe $R$ smooth from zero with positive and negative intervals, then solve the display for $S$. Dependence on $S$ is continuous on bounded sets by the integral equation and Grönwall's inequality. On a small tube both sign integrals are positive. The cross products in the fourth power of their sum give strict inequality. These arguments also show positivity. The estimates below show finiteness.

## First reduce to a Gaussian quadratic problem

Use $m=\lfloor d^{9/10}\rfloor$ blocks whose sizes $B_i$ differ by at most one. Let $h_i=B_i/n$, $h=\max h_i\asymp1/m$. Use the two [bridge weights](bridges.md#use-the-two-ends-of-a-block) per block, and call the collection of these $2m$ sums $U$. Write $\Pi_i$ for projection onto those two directions in block $i$. The reference $Q$ is the standard Gaussian law on all $X$. Use the [notation of the local expansion](bridge_constant.md#one-interval) as follows.

* $A,A_\theta$ are the density of the true data and its unnormalized last sign moment relative to $Q$. Thus $F=A_\theta/A$.
* $C,C_\theta$ are their two-sum counterparts from products of the original normalized Gaussian shift likelihoods, so that $F_0=C_\theta/C$. They depend only on $U$. The density $C$ integrates to one. Both $A$ and $C$ are at least $\exp(-q/2)$ by sign symmetry and have all fixed finite moments bounded uniformly in $n,m$ by the bounded shift norms.
* Write $B_{<i},B_{>i}$ for the original approximate products strictly before and after a block, $J$ for the matrix that flips signs, $\pi_0$ for the fair initial row, $e_\theta,e_1$ for the columns of signs and of ones. Define
$$
 \eta_i(U)=\frac{\pi_0 B_{<i} J B_{>i}(e_\theta-F_0e_1)}{C}.
$$
The factor for block $i$ is **replaced** by $J$ in the numerator.
* Use $K_i$ with entries $4(\min(s,t)-st)$ at $s,t=1/B_i,\ldots,1$ in its block and $c=\kappa q/4$. Form the quadratic approximation
$$
 Y_0=F_0+c\sum_i h_i^2\eta_i(U)
   \frac{X_i^\top K_i X_i-\operatorname{tr}K_i}{B_i}.
 \tag{1}
$$
Here $X_i$ inside the sum is the entire block. Its unobserved components are Gaussian **under the auxiliary law $C\,dQ$ conditional on $U$**. They are not assumed Gaussian under the true law.

### Why the substitution preserves optimal error

The [product expansion](bridge_constant.md#from-a-local-expansion-to-a-product) applies without change to these block sizes. The local expansion uses $h_i$ in each summand, and every bound on remainders uses $h$ with $mh$ bounded. In particular, in $Q$ norms,
$$
 \|A-C\|_2=O(h^{3/2}),\quad
 \|A-C\|_p+\|A_\theta-C_\theta\|_p=O_p(h)
$$
for every fixed finite $p\ge1$. The first estimate is the [two-copy bound](bridges.md#block-variances), the second follows by telescoping. By positivity and bounded posteriors, $\|F-F_0\|_p=O_p(h)$ as well. The notation $O_p$ here permits the constant to depend on the moment index. It does not indicate convergence in probability.

Subtract $F_0$ times the density expansion from the sign expansion. This gives
$$
 A(F-F_0)=C(Y_0-F_0)+O_{L^2(Q)}(h^2).
$$
Replacing $A$ on the left by $C$ costs $O(h^2)$ by the two fourth-norm bounds. Dividing by $C$ yields
$$
 \|F-Y_0\|_{L^2(C\,dQ)}=O(h^2)=o(d^{-3/2}). \tag{2}
$$

For a lower bound give the procedure $U$ first, for free. For upper bounds include these measurements in its budget. In either situation fix an arbitrary measurement policy starting with $U$. Denote the best squared risk for target $F$ under the true and auxiliary laws by $r_A$ and $r_C$. The optimal answer under either law is a conditional expectation given the transcript, including the independent seed. Its distance from $F_0$ in fourth norm under that law is $O(h)$ by conditional Jensen, Hölder with the density and the eighth-norm bound. The same holds under $Q$ by the lower bounds on both densities. Therefore the change in squared loss of either optimal answer on switching measures is at most
$$
 \|A-C\|_2\, O(h^2)=O(h^{7/2})=o(d^{-3}).
$$
Using the two minimizers in turn gives $|r_A-r_C|=o(d^{-3})$ uniformly over policies. By (2), under $C\,dQ$ changing the target from $F$ to $Y_0$ changes the best root mean squared error by $o(d^{-3/2})$. This justifies optimizing (1), including when taking an infimum over arbitrary measurable policies.

The explicit quadratic answers below also transfer. Each is either the conditional expectation of (1) or the stated cross-term recovery rule. The former has fourth norm difference $O(h)$ from $F_0$ by Jensen, since (1) has this bound even in eighth norm by summing the terms and using the bounded moments of the factors. The same bound for the latter rule is checked below. Thus changing measure costs $o(d^{-3})$ in squared loss for the actual target $F$.

## A signed quadratic form of a Gaussian

Given $U$, let $Z$ denote the still unobserved standard Gaussian coordinates in $\bigoplus_i\ker\Pi_i$ under $C\,dQ$. The quantity (1) has the form
$$
 a(U)+l(U)^\top Z+Z^\top M(U) Z-\operatorname{tr}M(U),
 \quad
 M(U)=\bigoplus_i c h_i^2\eta_i(U)D_i,\quad
 D_i=\left.(I-\Pi_i)\frac{K_i}{B_i}(I-\Pi_i)\right|_{\ker\Pi_i}.
 \tag{3}
$$
Here $a$ is the conditional mean. The linear term comes from pairing the observed part of each block with its unobserved part. Its vector lies in the fixed sum of the ranges of $(I-\Pi_i)K_i\Pi_i$, of dimension at most $2m$.

### Fixed directions

For a fixed orthogonal projection $P$ of rank at most $k$ on the residual coordinates, conditional expectation given $U,PZ$ has squared error conditional on $U$ equal to
$$
 \|(I-P)l\|^2+2\left(\|M\|_F^2-\|PMP\|_F^2\right).
 \tag{4}
$$
Indeed the conditional quadratic is $Z^\top PMP Z-\operatorname{tr}(PMP)$, with variance $2\|PMP\|_F^2$ by diagonalization. Centered quadratics and linear functions of standard Gaussian coordinates are orthogonal. Any fixed set of linear measurements together with the free coarse data reduces to such a fixed projection by subtracting observed components.

Since $\|PMP\|_F^2\le\operatorname{tr}(P M^2)$, the average risk over $U$ is at least twice the sum past the first $k$ largest eigenvalues of $\mathbb E_C M^2$, where expectations with subscript $C$ use $C\,dQ$. This trace inequality follows by dropping the left projection and, in the eigenbasis of the average square, using that the diagonal of $P$ is in $[0,1]$ and sums to at most $k$. The matrices have a **common fixed eigenbasis** from the $D_i$. Measuring the top $k$ directions in this basis attains the quadratic bound. Also measuring the fixed ranges containing $l$ can only improve recovery and removes its contribution. Thus the lower bound with $k=d$ and the construction with $k=d-4m$ suffice. Independent randomization cannot improve the lower bound.

### One choice after the coarse data

If the $k$ directions are chosen simultaneously after observing $U$, (4) applies conditionally. Measure the eigenvectors of $M$ with the largest absolute eigenvalues. Include the direction of $l$ if needed. With $k=d-2m-1$, twice the expected sum of squared absolute eigenvalues after index $k$ is an upper bound. In fact the leading constant is exact for this particular first batch, since (4) gives the corresponding lower bound at $k=d$. This procedure allocates modes according to magnitude.

### Arbitrarily adaptive directions

For a real symmetric $M$ let $\lambda_j^+(M)$ be the positive eigenvalues in descending order and $\lambda_j^-(M)$ the magnitudes of its negative eigenvalues in descending order. Complete both lists by zeros. For **any** $k$ adaptive linear measurements given $U$, the conditional squared error for (3) is at least
$$
 2\sum_{j>k}\left((\lambda_j^+(M))^2+(\lambda_j^-(M))^2\right). \tag{5}
$$
One can attain this error or better using $k+1$ adaptive measurements in two further batches.

To prove the lower bound, condition on the transcript. The remaining Gaussian has a known mean and covariance equal to the orthogonal projection onto a subspace of codimension at most $k$. This holds by induction. Given previous answers, subtract their directions from the next direction. If its residual is nonzero, conditioning on its coordinate in the current standard Gaussian leaves an independent standard Gaussian in the orthogonal complement. The residual direction is fixed conditional on those earlier answers. This also permits redundant queries and stopping rules.

Let $L$ be the residual subspace and $M_L$ the compression to it. The remaining quadratic term has variance $2\|M_L\|_F^2$, orthogonal to the remaining linear part, even though both coefficients depend on the transcript. The $j$th positive eigenvalue of $M_L$ is at least $\lambda_{j+k}^+(M)$ whenever the latter is positive. Intersect the original leading $j+k$ dimensional positive span with $L$ and use the minimum Rayleigh quotient on the resulting subspace of dimension at least $j$. Apply the same argument to $-M$. This proves (5) for every transcript.

For the upper bound pair the largest $k$ positive and negative eigenvalues in order. For each pair $p,-b$ with unit eigenvectors $e,f$, **measure**
$$
 v^\top Z,\qquad v=\frac{\sqrt p\,e-\sqrt b\,f}{\sqrt{p+b}}.
$$
The remaining unit direction $u=(\sqrt b\,e+\sqrt p\,f)/\sqrt{p+b}$ satisfies $u^\top M u=0$. Measure any unpaired nonzero direction in these first $k$ slots directly. These at most $k$ measurements are simultaneous. Measurable choices follow by fixing the block eigenbases in advance and breaking ties in index order.

Write $z$ for the observed projection and $w$ for its unobserved complement. The last linear query is
$$
 (l+2Mz)^\top w .
$$
Its direction is known from $U,z$, and the measurement is implemented by projecting the direction off the already observed subspace. Return the quadratic answer for $z$ with the corresponding centered trace, plus $a+l^\top z$ and this last scalar. Equivalently replace $w^\top M w$ by its mean **before** the last query. The error is the centered quadratic on the subspace remaining after observing $z$. The paired directions contribute no quadratic there, and there are no off-diagonal terms between different pairs. Its conditional squared expectation given $U,z$ is exactly (5). This also explains why measuring mixed directions without the last query need not help.

For the transfer between laws, this last residual has conditional fourth norm bounded by a constant times $\|M\|_F$, by diagonalizing the centered quadratic. Since $\|D_i\|_F\le C'$ and $\eta_i$ have bounded fourth moments under $C\,dQ$, its fourth norm is $O(\sum h_i^2)=O(h)$. The triangle inequality with (1) proves the required bound on the constructed answer minus $F_0$. The lower bound uses $k=d$, the construction $k=d-2m-1$.

## Convergence of the coefficients

Let $t_i$ be the end of block $i$. Use $R_j^n$ for the full posterior half log odds after observation $j$, $R_0^n=0$, and
$$
 \phi(x)=\operatorname{atanh}(e^{-\kappa/n}\tanh x).
$$
The derivative from inserting $(1-s)I+sJ$ at $j$ and differentiating at zero is
$$
 H_j^n=-\sinh(2R_j^n)\,\mathrm{sech}^2 R_n^n
        \prod_{l=j}^{n-1}\phi'(R_l^n).
$$
The extra flip multiplies the filtered mean by $1-2s$, giving the initial factor after changing coordinates. For every fixed finite moment index $p\ge1$,
$$
 \max_i\|\eta_i-H_{n t_i}^n\|_{L^p(Q)}=O_p(\sqrt h).
$$
Indeed replace the factors to either side of $J$ by exact factors by telescoping. This costs $O_p(h)$ by the same row-sum estimate as in the product expansion. Insert the missing exact block immediately before $J$, which costs $O_p(\sqrt h)$ because it differs from the identity by this order. Change $C,F_0$ to $A,F$ with cost $O_p(h)$ by the density bounds and Hölder with higher finite moments. The resulting ratio is exactly $H_{n t_i}^n$. All estimates are uniform over $i$. Taking a maximum inside a moment still gives convergence to zero by using a moment $p'>\max(p,2)$ and $m^{1/p'}\sqrt h\to0$. The same argument applies under $A\,dQ$ or $C\,dQ$ by Hölder.

Under the true law couple all $n$ by sampling the continuous sign at times $j/n$ and using $\sqrt n$ times the Brownian increments for $Z_j$. This gives exactly the specified sign transition probabilities. The piecewise constant cumulative inputs $S^n_j=\sqrt{q/n}\sum_{l\le j}X_l$ converge uniformly almost surely to $S$ by Brownian continuity and the almost surely finite number of sign changes. The running sum bound gives $\max_j |R_j^n|\le2\max_j|S^n_j|$, with a uniform bound by $2(\sqrt q\sup |W|+q)$ on the coupling. For the continuous equation the analogous bound follows by considering the most recent zero of $R$ before a given time and the sign of its drift since then. This gives global existence by local uniqueness and continuation for the ordinary integral equation for $R-S$.

On any bounded state interval,
$$
 \phi(x)-x=-\frac{\kappa}{2n}\sinh(2x)+O(n^{-2}),\qquad
 \log\phi'(x)=-\frac{\kappa}{n}\cosh(2x)+O(n^{-2})
$$
uniformly by Taylor expansion. Summing the first expansion in $R_j^n=\phi(R_{j-1}^n)+S_j^n-S_{j-1}^n$, the uniform input convergence, the Riemann sum error for the continuous drift along $R$ and the discrete Grönwall inequality give uniform convergence to $R$. One may fix the random bounded state interval on each coupled path. The second expansion gives uniform convergence of the derivative products. Since each product is at most one and the maximum of Brownian motion in absolute value has Gaussian tails, the convergence of $H_j^n$ to $H(j/n)$ is in every finite moment of the maximal difference. In particular the step function equal to $\eta_i$ on block $i$ converges to $H$ in these norms under the true coupling. The maximum of $|\eta_i|$ has bounded moments of every fixed order under $Q$ and $C\,dQ$ as well, by the density bounds or the zero-drift version of the same argument.

Consequently the deterministic step function with values $(\mathbb E_C\eta_i^2)^{1/2}$ converges uniformly to $(\mathbb E H(t)^2)^{1/2}$. For this statement the expectation can be changed to the true law at a uniform cost $o(1)$ before taking the square root by Cauchy–Schwarz with $A-C$. The expectations of polynomially bounded continuous functions of the random weight paths used below likewise have the same limit under both laws.

## The spectral tail

In an unprojected block of length $B$, the last row and column of $K/B$ vanish. Its remaining part equals $4/B^2$ times the inverse of the tridiagonal matrix with diagonal two and neighboring entries negative one, by applying a second difference. Its nonzero eigenvalues are
$$
 \frac{1}{B^2\sin^2(\pi j/(2B))},\qquad j=1,\ldots,B-1
$$
by the discrete sine vectors. Compression to the complement of the two summaries places the $j$th eigenvalue of $D_i$ between the original ones at $j$ and $j+2$ by the subspace argument above. In particular these eigenvalues are at most $1/j^2$.

For nonnegative weights $w_i$ consider all eigenvalues of the blocks $c h_i^2 w_i D_i$ together, in decreasing order $\mu_j$. For any $k/d\to1$, and bounded weights with $\sum_i h_i\sqrt{w_i}\to L$,
$$
 d^3\sum_{j>k}\mu_j^2\ \longrightarrow\
 \frac{\kappa^2 q^2}{3\pi^4} L^4 . \tag{6}
$$
To see it, let $N_d(s)$ count values with $d^2\mu_j>s$ for fixed $s>0$. Before the rank-two compression, the count in each block is, up to $O(1)$ rounding,
$$
 \frac{2 B_i}{\pi}\arcsin\left(\frac{d}{n}\sqrt{\frac{c w_i}{s}}\right)
$$
for all large $d$. The argument goes to zero uniformly. Compression changes each count by at most two. As $m/d\to0$, the total divided by $d$ thus converges to $\sqrt{\kappa q}\,L/(\pi\sqrt s)$. The elementary upper bound $N_d(s)/d\le\sqrt{c/s}\sum_i h_i\sqrt{w_i}$ follows from $1/j^2$. Integrating the counting function gives
$$
 d^3\sum_{j>k}\mu_j^2=
 \int_0^\infty 2s\left(N_d(s)/d-k/d\right)_+\,ds.
$$
The integrand vanishes above a fixed cutoff and has an integrable bound near zero. Integration of the limiting expression gives (6). The same upper bound shows the left hand side is at most a constant times $(\max_i w_i)^2$ for $k/d\ge1/2$.

Apply (6) to $w_i=(\mathbb E_C\eta_i^2)^{1/2}$ for the fixed-direction optimum, $w_i=|\eta_i|$ for the magnitude construction, and separately to $(\eta_i)_+,(-\eta_i)_+$ for the adaptive bounds. For random weights one can pass to an almost surely uniformly convergent subsequence from any subsequence under the true coupling. The maximal moment bounds give uniform integrability, so the conclusions hold for expectations on the full sequence. Switching expectations of these scaled tails back to $C\,dQ$ costs $o(1)$ by the same bound and $\|A-C\|_2=o(1)$. The factor of two in (4) and (5) gives the claimed constants.

## Interpretation

The construction measures the entire record in the first batch. It can then make one or two further passes. Its constant concerns the number of linear observations at exact precision. It supplies neither a streaming implementation with that memory nor a latency guarantee. The [full sequential filter and exact matrix product](evidence.md#a-scalar-filter-and-an-exact-parallel-control) exploit nonlinear processing of individual readings. Neither has to compress the raw record linearly. Even for linear measurements, the number of coarse blocks in the proof converges slowly relative to the budget. Finite designs and a test of the predicted constants need separate checks.

### Nearby results and boundaries

* The [terminal SDE analysis by Müller-Gronbach](https://arxiv.org/pdf/math/0503531) constructs asymptotically optimal adaptive procedures based on point evaluations of the Brownian motion. The present measurements may mix arbitrary times. After a small preliminary measurement set, the leading residual here is a quadratic with both signs.
* [Dickinson](https://doi.org/10.1080/07362990701540592) considers the second iterated integral of two-dimensional Brownian motion under Gaussian Hilbert space observations. [Foster and Habermann](https://doi.org/10.1017/S096354832200030X) analyze Brownian bridge expansions for Lévy area. Spectral truncation of a Gaussian quadratic is an important precedent. The result above derives the signed, random coefficients for a particular filtering problem and explicitly allows directions to depend on earlier measurements.
* Average-case [multilinear complexity](https://www.researchgate.net/publication/223127724_Complexity_of_multilinear_problems_in_the_average_case_setting) also concerns benefits of adaptive information. Both arguments of the quadratic in (3) are the **same** Gaussian vector. The mixed directions are important here. The elementary subspace proof specifies the permitted measurements directly. The scope of existing results should be compared in more detail before a claim of priority.
