# The leading price of using a linear memory

15 December 2026 UTC. The [interaction bound](order_filter.md) separates the powers of signal strength at each fixed degree. The [short-grid enumeration](order_check.md) suggests that a simple Taylor approximation can be noticeably worse than the true optimum even at small amplitude. We can compute the leading risk of the optimal linear rule and exhibit the missing correction. Throughout, linearity is conditional on the unsigned readings. The optimization is over all such heads with no norm constraint. The proof is an internal derivation.

## Result

Let $\sigma^2=\mathbb E f(X)^2$, $\lambda=e^{-\kappa/n}$ and take the limits $a\downarrow0$ and $n\to\infty$ in any order. Put
$$
 C_n(\kappa,w)=\frac{4\sigma^6}{n^3}
 \sum_{1\le i<j<k\le n}\lambda^{2(n+k-i-j)}w(k/n)^2.
$$
In the notation of the [known system](order_filter.md#known-system), with $w_\kappa(t)=1-e^{-2\kappa(1-t)}$ and $\mathbf1$ the constant function, the infima for degree 1 (also degree 2) obey
$$
 \begin{aligned}
 R_{\tanh}&=a^6 C_n(\kappa,w_\kappa)+O(\kappa^2 a^8),\\
 R_{\rm direct}&=a^6 C_n(\kappa,\mathbf1)+O(a^8).
 \end{aligned} \tag{1}
$$
The errors are uniform over all $n$ and bounded rates and sensors. For fixed $\kappa$, the limiting coefficient is
$$
 C(\kappa,w)=2\sigma^6\int_0^1
 e^{-2\kappa(1-t)}w(t)^2
 \left(\frac{1-e^{-2\kappa t}}{2\kappa}\right)^2dt
$$
with the fraction interpreted as $t$ at zero. The sum is a Riemann approximation over ordered triples. For fixed $t=k/n$, integrate $e^{-2\kappa(t-u)}$ over each earlier coordinate and divide the square by two for ordering. After dividing $C_n(\kappa,w_\kappa)$ by $\kappa^2$ the convergence is still uniform down to zero, by the continuous extension of $w_\kappa/\kappa$ and uniform derivative bounds. Thus in the joint limit $n\to\infty$, $\kappa\downarrow0$ and $a\downarrow0$ through positive values,
$$
 R_{\tanh}/(\kappa^2 a^6)\longrightarrow 4\sigma^6/15,
 \qquad R_{\rm direct}/a^6\longrightarrow 2\sigma^6/3.
$$
The coefficients for larger $\kappa$ need not increase with the switching rate. The small-signal statement compares best possible answers. It does not assume a trained model knows the coefficients.

## Why the first omitted products determine the exact leading risk

Here is a more general version. Fix $d$ and the next odd order $q>d$. Let $U_j$ denote the $j$th Taylor coefficient in $a$ of the terminal logit $z$ for the first class or the terminal posterior $y$ for the direct class. Put $\gamma=\kappa$ for the logit and $\gamma=1$ for the direct answer. Under the reference, for each $X$ project functions of the fair keys onto key degree at most $d$. Write $\Pi$ for this conditional orthogonal projection. Then
$$
 R=a^{2q}\mathbb E_{\rm ref}\big[(U_q-\Pi U_q)^2\big]
       +O(\gamma^2 a^{2q+2}). \tag{2}
$$
Only degree $q$ remains in the displayed residual. Powers of repeated bits collapse by $S_i^2=1$, and every other degree has the same odd parity. The candidate
$$
 P_*=\sum_{j<q}a^j U_j+a^q\Pi U_q
$$
attains the leading coefficient. In particular, discarding the entire $q$th-order term can waste signal even when the predicted power of $a$ is right.

**Moments.** Condition on $X$ and take norms under independent fair keys. All estimates are uniform in these coordinates. Write $F$ for the target before the final activation in the respective class and $P_0=\sum_{j<q}a^j U_j$. The [path derivative argument](order_filter.md#upper-bounds) to order $q+2$ gives
$$
 \|F\|_4+\|P_0\|_4=O(a),\qquad
 \|U_q\|_4=O(\gamma),\qquad
 \|F-P_0-a^q U_q\|_4=O(\gamma a^{q+2}).
$$
The marginal likelihood $H$ conditional on $X$ has mean one. It is at least $e^{-Ca^2}$ by Jensen. Moreover $\|H-1\|_2=O(a^2)$. Indeed take two independent copies $\theta,\theta'$ of the hidden path. The second moment is
$$
 \mathbb E_{\theta,\theta'}\prod_{i=1}^n
 (1+\theta_i\theta'_i\tanh^2(a f(X_i)/\sqrt n)).
$$
Every term with just one factor from the expansion has zero expectation by symmetry. The sum of absolute values at orders two and higher is at most $e^{Ca^2}-1-Ca^2$ by the elementary symmetric sum bound.

Use the [fourth-moment inequality for a Boolean polynomial](https://www.cs.cmu.edu/~odonnell/boolean-analysis/lecture16.pdf) of degree $d$, $\|P\|_4\le3^{d/2}\|P\|_2$. For a quick proof split $P=A+S_n B$ with the two degrees at most $d,d-1$. Expanding the fourth power and applying Cauchy–Schwarz gives $\|P\|_4^2\le\|A\|_4^2+3\|B\|_4^2$. Induct on the number of bits, using orthogonality for second moments and the trivial constant case. Thus $\|\Pi U_q\|_4=O(\gamma)$ by the projection property in second norm. For $P_*$ the squared discrepancy before the final activation is $a^{2q}\|(I-\Pi) U_q\|_2^2+O(\gamma^2 a^{2q+2})$. Its fourth-norm discrepancy is $O(\gamma a^q)$. Weighting by $H$ therefore changes the expected square by at most $O(\gamma^2 a^{2q+2})$. The contraction of tanh proves the upper bound.

**Competitors with large logits.** For the direct class, projection under the reference and $H\ge1-Ca^2$ suffice for the lower bound. With tanh, compare to $P_*$ at each fixed $X$. We only need consider competitors with conditional risk no greater than its risk. Put $\delta=\|P-P_0\|_2$. By the fourth-moment bound, $|P-P_0|\ge\delta/2$ on a set of fixed positive probability by the second moment method. For sufficiently small $a$ at least half this probability also has $|P_0|\le1$. On it the readouts differ by at least $c\min(\delta,1)$, by monotonicity and the derivative on $[-2,2]$. The triangle inequality through the true output, the density lower bound and the risk of $P_0$ imply $\min(\delta,1)\le C\kappa a^q$. Hence $\|P-P_0\|_4=O(\kappa a^q)$ too. This step prevents a rare saturated prediction from changing the leading order.

For real $u,v$, the difference $(u-v)^2-(\tanh u-\tanh v)^2$ lies between zero and $2(u-v)^2(u^2+v^2)$ by integrating $1-\tanh'(x)=\tanh^2 x\le x^2$. Take $u=P,v=F$. The conditional expectation of the upper bound is $O(\kappa^2 a^{2q+2})$ by the fourth norms just proved. Apply $H\ge1-Ca^2$ to the nonnegative output loss and use the orthogonal projection lower bound on $\mathbb E_{\rm ref}[(P-F)^2\mid X]$. This proves (2) after averaging over $X$. The argument does not require the existence of a minimizing competitor.

## The first three-key interaction

Write $w_i=S_i f(X_i)/\sqrt n$. Use the [two Taylor states](order_filter.md#upper-bounds)
$$
 A_m=\sum_{i\le m}\lambda^{m-i} w_i,\qquad
 B_n=-\frac{1-\lambda^2}{3}\sum_{m=1}^{n-1}\lambda^{n-m}A_m^3 .
$$
The state coefficients of degrees one and three are $A_n,B_n$. The direct cubic coefficient is $B_n-A_n^3/3$. For $i<j<k$ the term in $w_iw_jw_k$ in $B_n$ has coefficient
$$
 -2(1-\lambda^2)\sum_{m=k}^{n-1}\lambda^{n+2m-i-j-k}
 =-2\lambda^{n+k-i-j}(1-\lambda^{2(n-k)}).
$$
In the direct coefficient the last parenthesis becomes one. All remaining terms are linear in the keys. Orthogonality of the distinct triple products and independence of readings give (1) from (2). At zero rate the state is already linear, explaining the difference between the two coefficients.

The missing cubic **linear** component also has an inexpensive implementation. Let $c_i=f(X_i)/\sqrt n$, $V_m=\sum_{i\le m}\lambda^{2(m-i)}c_i^2$ and $D_m=\sum_{i\le m}\lambda^{3(m-i)}c_i^3 S_i$. The linear projection of $A_m^3$ is $3V_m A_m-2D_m$, by counting repeated indices. Replace $A_m^3$ by this expression in the recursion for $B$ and in the direct readout to compute $P_*$. One can update $V$ and $D$ by scalar discounted sums. Conditional on the unsigned coordinates this entire correction stays linear in the keys. To capture the remaining three-key interaction the model has to leave that class.
