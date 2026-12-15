# One measurement per interval gives a parallel training objective

A fully observed state enables one-step fitting. A sensor returning interval averages looks less helpful because the value at the boundary is never reported. Yet for a scalar contractive flow there is an exact conversion from **the preceding average** to the next starting state under a given model. This gives two training objectives and some precise limits on their interpretation. All results below concern prediction errors on the supplied training sequence. Extrapolation to new sequences is an empirical question.

## Observation and state

For command $i$ the model produces a center $m_i$ and positive coefficients from controls through $i$, independently of the plant state and all measured responses. A causal Transformer is allowed. Hold these coefficients fixed for duration $t_i$. A scalar state $z_i$ enters the interval, the next boundary value is $T_i(z_i)$, and the prediction is $D_i(z_i)$, the time average of the state times a shared gain $c>0$. Start at $z_1=0$. Free simulation uses
$$
 z_{i+1}=T_i(z_i),\qquad f_i=D_i(z_i)-y_i.
$$
The true observations $y_i$ need not obey the model.

Write $e=z-m$, $s=at$, $\rho=e^{-s}$, $\phi=(1-\rho)/s$, $\beta=b/a$. Drop indices within an interval. Two nonlinear rate choices give closed forms.

1. **Absolute**. Under $\dot e=-ae-be|e|$, the endpoint residual is $E=\rho e/[1+\beta(1-\rho)|e|]$. The mean residual is $X=\operatorname{sgn}(e)\log(1+\beta(1-\rho)|e|)/(\beta s)$. Eliminating $e$ gives
$$
 E=\frac{\rho}{\phi}\,X\operatorname{exprel}(-\beta s|X|),
 \qquad \operatorname{exprel}(x)=\frac{e^x-1}{x}.
$$
Use the continuous limit at zero, including the linear case $b=0$. The diagonal experiment uses $a+b m^2$ as its linear rate.
2. **Cubic**. Under $\dot e=-ae-be^3$ with $b>0$ the endpoint residual is $E=\rho e/\sqrt{1+\beta(1-\rho^2)e^2}$. Put $v=\arctan(\sqrt\beta e)$ and $w=\arctan(\sqrt\beta E)$. Separation of variables gives $\sin w=\rho\sin v$ and $v-w=\delta=\sqrt\beta s X$. Therefore
$$
 E=\frac{\rho\sin\delta}{\sqrt\beta(1-\rho\cos\delta)}.
$$
As $e$ ranges over the line, $\delta$ increases from $-\arccos\rho$ to $\arccos\rho$. Clip any proposed angle to these endpoints before applying the formula. This defines a continuously differentiable extension since the angle derivative vanishes there.

Set $R_i(y)=m_i+E_i(y/c-m_i)$ using the preceding expressions for $E$ as a function of $X$. Then $R_i(D_i(z))=T_i(z)$ for every starting value. A zero-duration step has $D(z)=cz$ and $T(z)=z$. The uniform bounds below require a positive minimum duration. [Implementation](../observedfit/__init__.py) and [numerical checks](../tests/test_observedfit.py) include that degenerate case.

### Why the conversion is stable

More generally let the scalar flow have derivative of its vector field in the state at most $-a_i<0$. Assume solutions exist on the full interval for all proposed initial states. Its sensitivity $J(u)$ to the initial state is positive and
$J(t)\le J(u)\exp(-a_i(t-u))$ for $0\le u\le t$. Integration gives
$$
 0<T_i'\le\rho_i,\qquad 0<D_i'\le c\phi_i,\qquad
 0<R_i'=\frac{J(t)}{(c/t)\int_0^t J(u)\,du}
 \le\frac{\rho_i}{c\phi_i}
$$
on the image of $D_i$. Outside that image extend constantly if necessary. The same inequalities with nonnegative left sides hold for secants. Suppose $a_i t_i\ge s_*>0$, write $r=e^{-s_*}<1$, $d=(1-r)/s_*$ and $q=r/d$. Both $\phi(s)$ and $\rho(s)/\phi(s)=s/(e^s-1)$ are decreasing in $s$. We can use the uniform bounds $cd$ and $q/c$ for $D_i$ and $R_i$. Their product is **exactly $r$**.

## Two objectives and their relation to free simulation

The uncorrected estimate uses $w_1=0$, $w_{i+1}=R_i(y_i)$ and loss residual $p_i=D_i(w_i)-y_i$. This needs just parallel elementwise operations after predicting coefficients. For the corrected estimate use one Newton step on the free recurrence initialized at $w$. Put $A_i=T'_i(w_i)$, $\eta_1=0$ and
$$
 \eta_{i+1}=A_i\eta_i+T_i(w_i)-w_{i+1},
 \qquad n_i=D_i(w_i+\eta_i)-y_i.
$$
Compute all offsets by one affine prefix scan, differentiating through every term. The implemented doubling algorithm takes $O(\log L)$ sequential stages and $O(L\log L)$ arithmetic for $L$ tokens. Neither procedure supplies the current observation to its own prediction. Both consume previous observations during fitting. Testing always uses $z$ and no observations.

**Length-independent bounds.** For any normalized $\ell^p$ norm over time, $1\le p\le\infty$,
$$
 (1-r)\|f\|\le \|p\|\le(1+r)\|f\|,\qquad
 (1-r)\|p\|\le \|n\|\le\frac{1}{1-r}\|p\|.
$$
In particular all three have exactly the same zero-loss fits. The losses can order imperfect models differently.

To see the first upper bound use $z_{i+1}-w_{i+1}=R_i(D_i(z_i))-R_i(y_i)$ and then the Lipschitz bound on $D_{i+1}$. Conversely
$$
 T_i(w_i)-w_{i+1}=Q_i p_i,\qquad 0\le Q_i\le q/c
$$
for a secant of $R_i$. Both $z-w$ and $\eta$ solve an affine recurrence with this forcing and coefficient in $[0,r]$, the first by taking secants of $T_i$. Summing a geometric convolution gives the first lower and second upper bounds. For the other direction write $n_i=p_i+G_i\eta_i$ with $0\le G_i\le cd$. Then
$$
 \eta_{i+1}=(A_i-Q_i G_i)\eta_i+Q_i n_i.
$$
The absolute coefficient is at most $r$ since both subtracted quantities belong to $[0,r]$. The same geometric argument gives $\|p\|\le\|n\|/(1-r)$.

For the affine constant-rate case at $s=s_*$ one has $n=f$ exactly, $p_i=f_i-r f_{i-1}$ with $f_0=0$. Constant and alternating errors on long sequences approach the two sharp factors for RMS. When measurements get dense, the pair loss can assign little cost to a long, slowly varying bias. This is a concrete reason to check the full free trajectory even for stable models.

## What one correction buys

Assume $T_i'$ is uniformly $K$-Lipschitz. Taylor's inequality shows that $\Delta=z-w-\eta$ satisfies
$$
 |\Delta_{i+1}|\le r|\Delta_i|+\tfrac12 K|z_i-w_i|^2.
$$
The observation identity already gives $|z_{i+1}-w_{i+1}|\le(q/c)|f_i|$, so
$$
 \boxed{\quad \|n-f\|_p\le
 \frac{K d q^2}{2 c (1-r)}\|f\|_{2p}^2 .\quad}
$$
The difference of the two mean squared losses is $O(\|f\|_3^3+\|f\|_4^4)$ by Hölder. Control of higher moments matters. Small average loss alone does not preclude rare large defects.

For derivatives consider bounded observations and controls, a compact range for rates, centers, positive gain and positive durations, and uniformly bounded parameter sensitivities of the coefficient predictors. Allow constants to depend on those bounds. The two explicit flows have locally Lipschitz first derivatives jointly in state and parameters, uniformly on the bounded region visited. So do the observation conversions with the stated extension. Free-state sensitivities are bounded by geometric summation. Those of $w$ are bounded directly. The forcing of the $\Delta$ recurrence is the Taylor remainder
$$
 T_i(z_i)-T_i(w_i)-A_i(z_i-w_i).
$$
Its parameter derivative is $O(|z_i-w_i|)$ by subtracting the two partial derivatives of $T_i$, collecting $(T_i'(z_i)-A_i)\partial z_i$, and bounding $(\partial A_i)(z_i-w_i)$. Differentiating the recurrence adds $(\partial A_i)\Delta_i$. Geometric summation and bounded residuals therefore give $\|\partial\Delta\|_2=O(\|f\|_2)$. Applying the same derivative comparison to $D_i$ gives $\|\partial(n-f)\|_2=O(\|f\|_2)$. Finally $\|n-f\|_1=O(\|f\|_2^2)$ and $\partial n$ is uniformly bounded. By the product rule, the **mean squared loss gradient gap is $O(\|f\|_2^2)$**. All constants are independent of the sequence length under the stated sensitivity bounds.

These derivative statements apply where derivatives exist, with bounded one-sided derivatives at the absolute-value kink. At an exact fit the two losses have the same quadratic expansion, and the same Hessian wherever twice differentiable. A causal attention encoder does not automatically satisfy a length-uniform parameter sensitivity bound. Near the limit $s_*=0$ the geometric constants also deteriorate.

## Relation to earlier results

[Stable identification](https://arxiv.org/pdf/1009.1670#page=2) and [convex fidelity bounds](https://arxiv.org/pdf/1701.06652) already compare local equation errors and simulation losses. [Encoder-based identification](https://arxiv.org/pdf/2012.07697#page=3) estimates initial states for truncated simulations from input and output histories. Here a single preceding mean suffices because the scalar transition determines the boundary state analytically. The corrected computation is a Newton iteration of the type used by [DEER](https://openreview.net/pdf?id=E34AlVLN0v) and analyzed in the [linear dynamical systems framework](https://arxiv.org/pdf/2509.21716). [GTF-DEER](https://arxiv.org/pdf/2605.12683#page=9) couples teacher forcing with a parallel recurrence solve. [ELK](https://arxiv.org/pdf/2407.19115#page=6) addresses difficult iterations through regularization. Our estimates concern a single correction initialized by the observed interval means and its training gradients. No priority or broad speed claim follows from these calculations.
