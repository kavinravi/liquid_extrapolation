# When an identifiable flow is fitted through an inaccurate solver

Working derivation, 15 December 2026 UTC. [General transfer result](flow_transfer.md) · [Parameter-matched simulations](orbit_integrators.md) · [Numerical literature](solver_related.md). This is a calculation for a solvable case of the architecture question. The conclusion concerns the error of an estimator defined by its **population training objective**. It makes no assumption about stochastic optimization.

## A difference between two continuous training designs

Take the flow on the covering plane of a unit torus
$$
 \dot x=1,\qquad\dot y=P'(x),\qquad
 G_t(x,y)=(x+t,y+P(x+t)-P(x)).
$$
The start phase $x$ is uniform. Use unwrapped vertical displacement error. Write $p_j$ for the Fourier coefficient of a real mean-zero function $P$ and assume $\sum_{j\ne0}|j|^{2s}|p_j|^2\le1$, $s\ge1$. One can take smooth trigonometric polynomials and constants uniform over degrees. For $s=1$ the velocity is naturally compared in mean square.

Train with equally weighted durations one and a uniform draw from $[1,1+a]$ where $0<a\le1$ is fixed. Every such law identifies every coefficient. An exact conjugate model in the coordinates $(x,y-P(x))$ implements the flow using a translation. In the physical coordinates use the **same field class** with a trainable primitive $Q$ but compute the transition by $K$ equal explicit midpoint steps per requested interval. Minimize population squared transition error, with no noise, over the coefficients of $Q$. Evaluate either through the trained solver or by integrating the fitted field exactly. No test interval enters this fit.

Let $U$ be the worst squared displacement error over the ball and $t\in[0,1]$, $A$ the worst integrated squared error over $t\in[0,1]$, and $V$ the worst squared instantaneous velocity error. Constants below depend on $a,s$. The rates are asymptotic orders in $K$.

| Deployment and training spread | $U$ | $A$ | $V$ |
| --- | --- | --- | --- |
| Trained midpoint, $0<a<1$ | $K^{-4}+K^{2-2s}$ | $K^{-4}+K^{1-2s}$ | $K^{-4}+K^{2-2s}$ |
| Trained midpoint, $a=1$ | $K^{-4}+K^{-2s}\log^2 K$ | $K^{-4}+K^{-2s}$ | $K^{-4}+K^{2-2s}$ |
| Exact deployment of the midpoint fit, either spread | $K^{-4}+K^{-2s}$ | $K^{-4}+K^{-2s}$ | $K^{-4}+K^{2-2s}$ |
| Midpoint fit with worst-case composition penalty, either spread | $K^{-4}+K^{-2s}$ | $K^{-4}+K^{-2s}$ | See below |

Even for $s=2$ and a continuous distribution of training intervals, changing the upper endpoint can change the worst-case squared-error exponent from two to four, up to a logarithm. This is a property of using **a fixed number of stages per prediction**. The same asymptotics need not apply with a fixed physical step size. The constants need not be uniform as $a$ approaches either endpoint. All the errors are zero for the exactly integrated class when it is both trained and deployed exactly in this population problem.

## A scalar formula for every fitted wave

For $j>0$ define
$$
 T_j(h)=e^{2\pi i jh}-1,\qquad
 H_j(h)=\frac{2\pi i jh}K\sum_{k=0}^{K-1} e^{2\pi i jh(k+1/2)/K}.
$$
The target multiplier is $T_j$, the midpoint multiplier is $H_j$. Away from numerical resonances $jh/K\in\mathbb Z$,
$$
 H_j(h)=R(jh/K) T_j(h),\qquad R(u)=\frac{\pi u}{\sin\pi u}.
$$
At a resonance use the **finite sum**, so $|H_j(h)|=2\pi jh$ while $T_j(h)=0$. At $h=0$ both vanish. Parseval and least squares give the unique fitted coefficients
$$
 q_j=b_jp_j,\qquad b_j=\frac{\mathbb E_\mathrm{train}\overline{H_j}T_j}
                                  {\mathbb E_\mathrm{train}|H_j|^2}.
$$
Each multiplier $b_j$ is real and $|b_j|\le1$ since $|H_j|\ge|T_j|$. The denominator is positive because the continuous component has positive length. The anchor contributes zero to the numerator and penalizes $j$ divisible by $K$ in the denominator. The solution still lies in the original Sobolev ball.

For a finite deployment the error multiplier is $b_j H_j(t)-T_j(t)$. For exact deployment it is $(b_j-1)T_j(t)$, and for velocity it is $2\pi i j(b_j-1)$ with either solver. Squaring, dividing by $j^{2s}$, and maximizing over $j$ gives the worst-case mean square in phase. For $A$, integrate the square **before** maximizing. For $U$, maximize over $j,t$. A single real wave attains any chosen frequency's value.

## Low frequencies and the cost of fitting the velocity

Put $\lambda=j/K$. For $0<\lambda\le1/4$, the elementary bounds on $R$ over $(0,1/2]$ give
$$
 1-C\lambda^2\le b_j\le R(\lambda)^{-1}\le1-c\lambda^2,\qquad
 |b_jR(\lambda t)-1|\le C\lambda^2\quad(0\le t\le1).
$$
Indeed $b_j$ is a weighted mean of inverse ratios at the training durations. For $0\le t\le1/2$ the last difference is bounded below by $c'\lambda^2$, using $R(\lambda/2)/R(\lambda)$. The integral of $|T_j(t)|^2$ on that half interval equals one. These give low-frequency upper bounds and the $K^{-4}$ lower bounds at $j=1$. Choosing $j=\lfloor K/4\rfloor$ gives the lower bounds $K^{-2s}$ for states and $K^{2-2s}$ for velocity. The high-frequency upper bounds for exact deployment and velocity follow from $|b_j|\le1$. This proves those columns for the unregularized estimator.

## A short spread leaves a numerical resonance outside training

Write $F_K(u)=|\sum_{k=0}^{K-1}\exp(2\pi i ku)|^2$. It has period one, maximum $K^2$ and integral $K$ over every period. Then $|H_j(t)|^2=4\pi^2\lambda^2 t^2 F_K(\lambda t)$. For $\lambda\ge1/4$,
$$
 \sup_{0\le t\le1}|H_j(t)|^2\lesssim j^2,\qquad
 \int_0^1 |H_j(t)|^2dt\lesssim j^2/K.
$$
These prove the upper bounds for $0<a<1$.

For sharpness fix **any** $\lambda_0\in(1,2/(1+a))$ and take $j$ the nearest integer to $\lambda_0 K$. The continuous training range for $\lambda h$ stays strictly inside $(1,2)$, with a fixed margin. The anchor contributes nothing as $K$ does not divide $j$. On training times $1/R(\lambda h)$ is negative and bounded away from zero. Hence $b_j$ is negative and bounded away from zero. At the fixed query $t_0=1/\lambda_0$ we have $|jt_0-K|\le1/2$. The geometric sum gives $|H_j(t_0)|\gtrsim K$ and the same bound holds throughout an interval of length $c/K$ around that query. The true multiplier has magnitude at most two. This gives the two missing lower bounds, including a fixed time independent of $K$. For example $a=1/4$, $\lambda_0=4/3$, $t_0=3/4$ and $K$ divisible by three give exact cancellation of the true motion at the probe and a spurious increment proportional to $K$ times the amplitude.

## A full spread suppresses all but a boundary effect

For $1/4\le\lambda<1/2$ the deployment ratio $R(\lambda t)$ is uniformly bounded. For $\lambda\ge1/2$,
$$
 \mathbb E_\mathrm{train}|H_j|^2\ \gtrsim\ \lambda^2 K .
$$
For $\lambda\ge1$ the interval $[\lambda,2\lambda]$ contains $\lfloor\lambda\rfloor$ periods in length. For $1/2\le\lambda<1$ it contains the integer one with at least a quarter of a unit on one side. That side alone contains a fixed fraction of the mass, by $F_K(u)\gtrsim K^2$ within distance $1/(4K)$ of an integer. Cauchy–Schwarz now gives $b_j^2\lesssim1/(\lambda^2 K)$. The integrated upper bound follows from the preceding estimate on $\int|H_j|^2$.

For a pointwise estimate the numerator matters. Since $|T_j|\le2$,
$$
 |\mathbb E_\mathrm{train}\overline H_j T_j|\lesssim \lambda\log(2K).
$$
Use the zero contribution of the anchor and integrate $F_K^{1/2}(u)\le\min(K,1/|\sin\pi u|)$ over periods. Thus $|b_j| j\lesssim \log(2K)$, yielding the claimed uniform upper bound.

To see that the logarithm is real, choose $j=2K+1$ and the **fixed query $t=1/2$**. The anchor again contributes zero to both moments. Apart from a positive bounded factor the numerator equals
$$
 \int_{2+1/K}^{4+2/K} u f_K(u)\,du,\qquad
 f_K(u)=\frac{\sin^2(\pi K u)}{\sin(\pi u)}.
$$
Since $f_K(u+1)=-f_K(u)$, this is $-\int_0^1 f_K(u)\,du+O(1)$ by splitting the two periods. The omitted portions have length at most $2/K$ next to integers and bounded integrals. On $[1/K,1/2]$ comparison with $\sin^2(\pi Ku)/u$ gives order $\log K$ by summing the full oscillations, with the same behavior at the other endpoint. The denominator is of order $K$ by the period estimates above. Consequently $|b_j|\asymp(\log K)/K$, while $|H_j(1/2)|\asymp K$ and $|T_j(1/2)|=2$. This gives the logarithmic lower bound asymptotically. The leading constant can be small and the onset very late. The result does not predict an observable log slope in a modest experiment.

## Recovering the optimal state rate without short labels

For a fitted family of shear maps $F_t$ define the observable consistency error
$$
 C_Q(t)=\int_0^{3-t}\|F_{r+t}-F_r\circ F_t\|_{L^2(x)}^2\,dr.
$$
For any fixed $\eta>0$, add $\eta\sup_{0\le t\le2} C_Q(t)$ to the training objective. Keep the same solver and coefficient class. The result applies to minimizers and any fits with loss within a fixed factor of the infimum. The guarantee assumes a true supremum. A sampled maximum in a neural experiment is an approximation.

The [transfer proof](flow_transfer.md#proof-of-the-upper-bound) gives a constant depending on $a$ and $\eta$ times this objective as a bound on $U$ for each truth, prior to taking its supremum. Here the constant is uniform in the weights. Indeed the two trajectories compared at any one time have the **same horizontal component**, so each shear preserves their vertical difference exactly. Translation of the initial phase preserves measure. The proof uses only the vertical component of the joined path, which is periodic in start phase and requires no bound on the vertical position or on spatial derivatives. A continuous spread has $\inf_{j\ge1}D_j>0$ for every fixed $a>0$.

Use as a feasible competitor $q_j=p_j$ through $\lfloor K/8\rfloor$ with the other coefficients zero. Up to time three the retained modes have $|R(\lambda t)-1|\lesssim\lambda^2$. Thus the squared displacement error is at most $C(K^{-4}+K^{-2s})$ uniformly on that interval. Inserting the exact composable motion in the definition of $C_Q$ gives the same bound on the penalty by the triangle inequality and phase translation. A minimizer inherits this bound. With the mean penalty integrated over query times as well as the training times, the same proof gives the bound on $A$. Including the defect at one is important for the direct application of that proof.

The integrated rate is optimal over **all possible estimates** of the primitive deployed by this fixed midpoint rule. For $j=1$, $R(t/K)$ varies by at least $c/K^2$ between two separated fixed intervals inside $(0,1)$ on which $|T_1|$ is bounded below. No constant coefficient, even complex, can cancel both errors. If its modulus is below $1/2$ the error is already bounded away from zero for large $K$. Otherwise compare the differences between intervals and integrate to get a lower bound $c/K^4$. At $j=\lfloor K/4\rfloor$ the variation is bounded below by a fixed constant and each interval retains a fixed integral of $|T_j|^2$. The same argument with these weights gives $cK^{-2s}$. No other frequency can cancel this error under uniform starts. Since $U\ge A$ the uniform lower bound follows.

For the velocity of a minimizing fit, each frequency separates in the data term. Each squared defect for that frequency is a nonnegative multiple of $|q_j|^2$. No minimizer can have $|q_j|>|p_j|$ since projecting that coefficient onto the disk of radius $|p_j|$ would strictly improve the training loss and could only reduce the penalty. A high-frequency velocity bound follows. For a low frequency $j\le K/8$, the defect multiplier of the unit-amplitude wave is bounded by $C(j/K)^2$ uniformly by the same comparison with the exact wave. Moving its fitted coefficient toward $b_jp_j$ changes the penalty by at most $C\eta(j/K)^4$ times the change in squared coefficient modulus. The training quadratic has curvature bounded below uniformly because the spread is continuous. Comparing the optimum with $q_j=b_jp_j$ at this one frequency yields $|q_j-b_jp_j|\le C_\eta(j/K)^4|p_j|$. The low-frequency upper bound on velocity follows. A minimizer cannot increase $|q_j|$ above $|b_jp_j|$ either, giving the previous lower bounds. Thus the worst-case $V$ for exact minimizers retains the unregularized order. No analogous velocity claim is made here for general constant-factor fits.

This calculation does not imply that explicit midpoint always wastes data. It isolates one way a finite solver can introduce a nonphysical training preference in an otherwise exactly specified model. Averaging the physical Fourier velocity over the known drift or integrating in the straightened coordinates is exact on this family. Both are strong controls. More general learned fields can have other error sources.
