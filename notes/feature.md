# Center a learned observation before accumulating it

15 December 2026 UTC. The [raw-channel experiment](feature_pilot.md) removes the known sufficient statistic. There are two different reasons that a learned scalar measurement can fail at a new resolution. Its fluctuations may point in the wrong direction. Even if the direction is right, an arbitrarily small fixed **mean under pure noise** can eventually erase the signal. This note separates the two effects and gives an explicit architectural remedy for the second.

## A zero integral for any weights

Let $x$ denote the two raw coordinates. Under the zero-signal law $P_0$, conditional on each sensor identity these are independent standard normals or uniform coordinates on $[-1,1]$. Let $f:\mathbb R^2\to\mathbb R^2$ be a learnable vector field. With null density $p_0$ define
$$
 \phi(x)=\frac{1}{p_0(x)}\sum_i\partial_i(p_0(x)D_i(x) f_i(x)).
$$
For the Gaussian take $D_i=1$ and for the uniform square take $D_i=1-x_i^2$. The integrand is a total derivative with vanishing boundary terms. Thus $\mathbb E_0\phi=0$ for **every** choice of network parameters. This assumes sufficient differentiability and polynomial growth, satisfied by the one-hidden-layer SiLU network here. With $f=A\,\mathrm{SiLU}(Bx+b)+c$, the derivative $\partial_i f_i$ is the dot product of the activation derivatives with $(A_{ij}B_{ji})_j$. The implementation evaluates it directly, including at inference time. An extra gain depending on the key or on history independent of this observation preserves the conditional centering.

This is a Stein operator. Integration by parts, [Stein's multivariate density method](https://arxiv.org/abs/2101.05079) and [neural control variates](https://arxiv.org/abs/2006.07487) are established tools. Here the target is a temporal update that remains useful under a changing number of observations. Prior knowledge is important. The operator assumes the correct null, and the null differs on the uniform system. Finite precision can also leave a small residual mean.

For example, under the Gaussian null one can represent $uv$ with $f=(-v,0)$, $(u^2-v^2)/2$ with $f=(-u/2,v/2)$, and $(u^2+v^2)/2-1$ with $f=(-u/2,-v/2)$. All are linear vector fields. The identity $\mathrm{SiLU}(z)-\mathrm{SiLU}(-z)=z$ permits exact representation. Under the uniform null, $f=(-\sqrt6\sin(\pi v)/2,0)$ gives $\sqrt6\,u\sin(\pi v)$.

Subtracting the average of a scalar network over the four rotations of the square also forces zero mean under these two nulls. It has zero inner product with **every radial function**. Thus it necessarily discards the leading evidence on the radial law. Exact centering alone does not guarantee useful learning.

## A statistical experiment for the learned measurement

Use $n$ readings in time one. Let $X_i$ now denote the key and raw coordinates together. Given the sign process and with independent keys, conditional observations are independent. Let $P_0$ include the uniform key. For $\theta=\pm1$, write the law of one observation as
$$
 \frac{dP_{\theta,n}}{dP_0}=1+\frac{\theta\,s}{\sqrt n}+O_{L^p(P_0)}(n^{-1}),\qquad
 \ell_n=\tfrac12\log\frac{dP_{+,n}}{dP_{-,n}}
   =\frac{s}{\sqrt n}+O_{L^p(P_0)}(n^{-3/2}). \tag{1}
$$
Use these expansions at every fixed finite moment order for sufficiently large $n$. The score $s$ has zero null mean. In the four experiments $s=g_j\psi$ with the following standardized $\psi$.

| Law | $\psi$ |
| --- | --- |
| Correlation | $uv$ |
| Axes | $(u^2-v^2)/2$ |
| Wave | $\sqrt6\,u\sin(\pi v)$ |
| Radial | $(u^2+v^2)/2-1$ |

Each has variance one by independent normal or uniform moments. The displayed expansion of $\ell_n$ follows from the [exact log evidence](feature_pilot.md#four-observation-models). For each Gaussian law the covariance is smooth around zero signal and equals the identity there. The first two derivatives of the likelihood ratio in the amplitude $a$ are bounded by a fixed polynomial in $\|x\|$ times $\exp(C|a|\|x\|^2)$ for small $a$. This is integrable in any prescribed finite norm once $n$ is sufficiently large. Differentiation at zero gives the displayed score. For Wave, its density relative to the uniform square is $1+\theta\tanh(a\psi)$ and $\psi$ is bounded.

Let $f_1,\ldots,f_r$ be any **fixed** finite collection of scalar learned features of the current observation, with all finite moments under $P_0$. These include sensor gains. The training data may be conditioned on throughout if independent of this test. Write $\langle f,g\rangle=\mathbb E_0 fg$, $I=\|s\|^2$. Unrounded arithmetic and the exact observation model are assumed in these results.

### Why a small intercept eventually dominates

Consider the feedback channel initialized at zero with incoming increment $f(X_i)/\sqrt n$ and exponential transition $e^{-r_i/n}$, where $0<c\le r_i\le C$. If $\mu=\mathbb E_0 f\ne0$, the terminal answer converges in mean square to $\operatorname{sign}\mu$, regardless of the latent sign. Thus the sign loss tends to two and correlation tends to zero.

To see this, take $\mu>0$ by symmetry. After every transition the half log odds are bounded by $\operatorname{atanh}(e^{-c/n})\le C_0+\tfrac12\log n$. Over the last $b=\lceil A\sqrt n\log n\rceil$ observations, replace each increment by $\mu/\sqrt n$. By (1) the aggregate conditional mean discrepancy is $O(b/n)$, and the total conditional variance of the deviations is $O(b/n)$. The maximal absolute cumulative discrepancy tends to zero in second norm by the martingale maximal inequality conditional on the path. The [running sum bound](signal_power.md#why-amplification-can-erase-evidence) applies to the two recursions with the same realized rates, so the terminal states differ by $o(1)$ in probability.

In the deterministic-increment comparison the transition cannot decrease a negative state. On any fixed interval $[0,M]$ the decrease per step is at most $C_M/n$. Until passing $M$ the state therefore rises by at least $\mu/(2\sqrt n)$ per step for sufficiently large $n$. Once above $M$ it stays above $M$ by monotonicity. Taking $A$ large enough gets there from the worst initial value, and $M$ is arbitrary. Applying the terminal hyperbolic tangent proves the claim by boundedness. This is a scalar statement. A changing keyed context that can subtract a bias or multiple channels with other useful features require separate analysis.

### How much useful evidence survives?

Now take every $f_i$ centered under the null. Use the cumulative feature paths $Y^n_f(t)=n^{-1/2}\sum_{j\le nt}f(X_j)$ with linear interpolation. Couple the sign history to a stationary continuous-time sign $\theta(t)$ changing at Poisson rate $\kappa/2$ by taking observations at $j/n$. There are finitely many jumps almost surely. Conditional on this path, all the cumulative features, including $s$, converge jointly in the uniform path topology in distribution to
$$
 Y_f(t)=\langle f,s\rangle \int_0^t \theta(u)\,du+B_f(t),\qquad
 \mathbb E B_f(t) B_g(u)=\min(t,u)\langle f,g\rangle .
$$
The Brownian motions are jointly independent of the sign path, with the stated covariance between coordinates. Indeed (1) gives each conditional mean through order $1/\sqrt n$ and each covariance up to $O(n^{-1/2})$. Uniform fourth moments give Lindeberg's condition for all linear combinations of finitely many increments. For the centered cumulative process these same moments bound the fourth moment of an increment by $C|t-u|^2$, first on the grid by independence and then between grid points by interpolation. This gives tightness. Integrating the conditional limit also gives joint convergence with the final sign. Equation (1) shows that the entire true cumulative log evidence differs from $Y_s^n$ in supremum norm by $O(n^{-1/2})$ in first mean.

For a continuous input $y$ starting at zero write
$$
 U(t)=y(t)-r\int_0^t \sinh U(v)\cosh U(v)\,dv,\qquad
 H_r(y)=\tanh U(1),\qquad r\ge0 .
$$
The discrete transition $\operatorname{atanh}(e^{-r/n}\tanh u)$ is the exact time $1/n$ flow of the integral term. For piecewise constant cumulative input the solution jumps by the increments and flows in between, exactly as in the discrete filter. The terminal convention is to read just after the last jump. The solution stays within $2\|y\|_\infty$ since the drift always points to zero. Also $\|U-\widetilde U\|_\infty\le 2\|y-\widetilde y\|_\infty$ at the same rate. For step inputs this follows from the running sum bound. More generally, the difference solves a linear equation with nonnegative damping given by the divided difference of $\sinh U\cosh U$. Use the integrating factor or uniformly approximate by steps. This also gives existence by uniform approximation. The largest single step tends to zero in probability by fourth moments. Hence the true posterior converges jointly to $H_\kappa(Y_s)$.

For an observation space $E=\mathrm{span}(f_1,\ldots,f_r)$ put $s_E=\operatorname{proj}_E s$ and $J=\|s_E\|^2$. Redundant or zero coordinates are allowed. In the limiting experiment the posterior based on these paths is $H_\kappa(Y_{s_E})$. In fact in an orthonormal basis starting with $s_E/\sqrt J$ only the first coordinate contains signal. For $J=0$ take the posterior to be zero. For $J>0$ the informative input has law $J\int\theta+\sqrt{J} W$. To verify the posterior formula directly, couple its Gaussian grid approximations with sign drift from the right grid endpoint and the same Brownian increments. The input converges uniformly almost surely. Each grid posterior satisfies the conditional expectation identity against any bounded continuous function of the interpolated path. Passing to the limit gives the identity for the continuous paths.

Let $R(J)$ be the resulting optimal mean squared loss for the final sign. **For any fixed bounded continuous decoder of the cumulative paths, the limiting excess loss is at least $R(J)-R(I)$, and equality is attained** by the displayed projected filter. Moreover,
$$
 \boxed{\quad
 e^{-2I}\frac{1-e^{-2\kappa}}{2\kappa}\|s-s_E\|^2
 \ \le\ R(J)-R(I)\ \le\ \|s-s_E\|^2 .
 \quad} \tag{2}
$$
Read the fraction as one at $\kappa=0$. This is a statement about compression followed by a continuous limiting operation. Arbitrary decoders of the finite sequence may recover information from individual microscopic increments, even if that information disappears from the functional limit.

### Proof of the risk bound

For Gaussian observations of intensity $v$ on the $n$-point grid, write $R_n(v)$ for the optimal loss and $C_i$ for the posterior covariance of $\theta_n,\theta_i$ given all observations. Then
$$
 -R_n'(v)=\frac1n\sum_{i=1}^n\mathbb E_v C_i^2.
$$
This is a Gaussian estimation derivative identity. See [Guo, Wu, Shamai and Verdú](https://arxiv.org/abs/1004.3332) for related scalar identities. A direct proof here is short. Append an independent channel $Z_i+\sqrt{\epsilon/n}\,\theta_i$ with standard Gaussian errors. Orthogonally mixing each pair gives a channel of intensity $v+\epsilon$ plus independent noise. Conditional on the old observations, the new posterior minus the old one equals $\sqrt{\epsilon/n}\sum_i C_i Z_i+O_{L^2}(\epsilon)$ at fixed $n$. This is the first Taylor term of the ratio of the exponentially tilted sign averages. Its second derivatives with respect to the tilts are bounded uniformly over sign probabilities since the variables are bounded. Orthogonality of posterior errors gives the right derivative. Continuity in $v$ follows by using the same Gaussian noise and dominated convergence, so this derivative integrates to the risk difference.

For the lower bound take independent standard normal coordinates as reference $Q$, and let $L$ be the full marginal density relative to $Q$. For sign $l=\pm1$ the unnormalized forward mass at $i$ is
$$
 \alpha_{il}=\tfrac12 e^{-vi/(2n)}
 \mathbb E\!\left[\exp\left(\sqrt{v/n}\sum_{j\le i}\theta_j X_j\right)
       \mid\theta_i=l\right].
$$
The expectation averages the prior sign process at fixed data. By sign symmetry and Cauchy–Schwarz, $\alpha_{i+}\alpha_{i-}\ge e^{-vi/n}/4$. The unnormalized joint mass matrix of $\theta_i,\theta_n$ is the diagonal matrix of these two masses times the remaining transition and likelihood factors. Each such step has determinant $e^{-(\kappa+v)/n}$. For a binary sign pair the covariance is four times the determinant of its normalized probability matrix. Consequently
$$
 1\ge C_i\ge L^{-2}e^{-v-\kappa(1-i/n)},\qquad
 \mathbb E_v C_i^2\ge e^{-2v-2\kappa(1-i/n)}\mathbb E_Q L^{-3}
 \ge e^{-2v-2\kappa(1-i/n)} .
$$
The last step uses $\mathbb E_Q L=1$. Integrate the derivative between $J$ and $I$, use $I-J=\|s-s_E\|^2$, and pass to the limit using the Gaussian grid argument. This proves (2).

## What if the filter cannot recalibrate?

Let $f$ be a fixed centered measurement including its learned gain. Use the single input $f(X_i)/\sqrt n+b_n/n$ and constant rate $r\ge0$. The intercept per feature is $b_n/\sqrt n$. Suppose $b_n\to b$ finite and $I>0$. Then the limiting excess loss of the **actual** filter satisfies
$$
 \begin{aligned}
 D(f,b,r)&=\mathbb E\left(H_r(Y_f+b\,\mathrm{id})-H_\kappa(Y_s)\right)^2,\\
 D(f,b,r)&\asymp \min\{1,\ \|f-s\|^2+b^2+(r-\kappa)^2\}. \tag{3}
 \end{aligned}
$$
Here $\mathrm{id}(t)=t$. The constants may depend on $I,\kappa$ and fixed bounds on $\|f\|$ and $r$. In particular a learned score proportional to the correct one can be optimal after recalibration in (2) while incurring positive excess in (3).

The limit follows from posterior orthogonality at each $n$ and joint convergence. Write $a=\langle f,s\rangle/I$, $c=\|f-as\|$. Then
$$
 Y_f=aY_s+cW',\qquad \|f-s\|^2=I(a-1)^2+c^2,
$$
with $W'$ an independent standard Brownian motion. We may use this representation also at $c=0$. This reduces the family to four real parameters $(a,c,b,r)$.

**Uniqueness.** The pair $Y_s,W'$ has full support on pairs of continuous paths starting at zero. Indeed conditional on the sign path the first noise is a nondegenerate Brownian motion plus a fixed continuous path. Positivity of uniform tubes follows also by piecewise linear approximation and independence of the Brownian bridges between mesh points. Exact equality of outputs almost surely therefore gives equality for all path pairs by continuity. Take both paths zero. Constant drift $b$ has a strictly signed response unless $b=0$, since $U'=b-r\sinh U\cosh U$ starts at zero. Varying the second path alone now forces $c=0$. At zero input the first derivative against an absolutely continuous path $z$ is
$$
 L_r(z)=\int_0^1 e^{-r(1-t)} z'(t)\,dt .
$$
Consequently $a L_r=L_\kappa$ implies equality of the continuous kernels, so $a=1$ and $r=\kappa$.

**Local size.** The map from the four parameters to the output in $L^2$ is differentiable at $(1,0,0,\kappa)$, from the allowed side if $\kappa=0$. To justify this, for fixed paths differentiate the integral equation. With $G(u)=\sinh u\cosh u$, the variation $V$ solves
$$
 V(t)=z(t)-\int_0^t rG'(U(v)) V(v)\,dv-\delta r\int_0^t G(U(v))\,dv,
 \qquad z=\delta a\,Y_s+\delta c\, W'+\delta b\,\mathrm{id}.
$$
The output variation is $V(1)\operatorname{sech}^2 U(1)$. This follows by subtraction and convergence of the divided differences on the bounded path range. Nonnegative damping bounds the supremum norm of $V$ by $2\|z\|_\infty+2|\delta r|\sup|G(U)|$. On bounded parameter sets this bound divided by the direction length has finite moments of every order by the Brownian maximum tail. The derivative depends continuously on parameters and paths. Dominated convergence gives the asserted $L^2$ derivative.

This derivative has trivial kernel. A zero variation must vanish for all path pairs as above. Zero paths force $\delta b=0$ and varying only the second forces $\delta c=0$. Evaluate on the first path $\epsilon z$ and take the coefficient of $\epsilon$ as it tends to zero. Linearizing at zero gives
$$
 \int_0^1 e^{-\kappa(1-t)}
 \big(\delta a-(1-t)\delta r\big) z'(t)\,dt=0 .
$$
Taking arbitrary smooth $z'$ gives $\delta a=\delta r=0$. An injective linear map on this finite-dimensional space has a strictly positive minimum norm on the unit sphere. The first-order expansion of the output gives both quadratic bounds locally.

**Global size.** Away from that point on compact sets use uniqueness and continuity. For completeness the answer tends uniformly in probability to $\operatorname{sign} b$ as $|b|\to\infty$ with the other parameters bounded. For the same input and rate two solutions starting with difference $d\ge0$ have difference satisfying $d'\le-r\sinh d$ because $G(u+d)-G(u)\ge\sinh d$. For a noiseless constant drift starting at zero the trajectory tends past any prescribed level by time one, uniformly for bounded rates as $b\to+\infty$. Adding $aY_s+cW'$ shifts its terminal log odds by a tight amount by the path bound. Use symmetry for negative drift. Since the true posterior has mean zero and the estimates are bounded, the limiting squared discrepancy is $1+\mathbb E H_\kappa(Y_s)^2>0$. This proves (3).

**Variable key rates.** Equation (3) also applies when the multiplier before the current observation is $e^{-r_{j_i}/n}$ for bounded nonnegative rates indexed by the current independent key. Use $r$ equal to the key average. In log odds the difference from a constant-rate step at previous state $x$ is
$$
 -(r_{j_i}-r)G(x)/n+O_M(n^{-2}),\qquad |x|\le M .
$$
Stop just before the previous state first exceeds $M$ in magnitude. The centered terms form martingale differences since the new key is independent of the past. Their maximal cumulative sum has second norm $O_M(n^{-1/2})$. Apply the running sum bound with the constant-rate transition and these differences as extra inputs. The probability of reaching the stopping level can be made arbitrarily small by tightness of the cumulative inputs and the path bound for the original transitions. The last transition convention changes nothing. This covers the fitted scalar tables. The vector Transformer has a context-dependent readout and requires separate checks.

### The cost of estimating a mean

For illustration suppose the true score is used, except that a mean estimated from $N$ independent null observations is subtracted from every measurement. Assume $N,n\to\infty$ with $n/N\to\lambda\in[0,\infty)$. Then $b_n$ converges in law to $-\sqrt{I\lambda}\,Z$ for a standard normal $Z$ independent of the evaluation data. Joint convergence and boundedness give the limiting expected excess
$$
 \mathbb E_Z D(s,-\sqrt{I\lambda}\,Z,\kappa)\asymp \min\{1,\lambda\}.
$$
For the lower bound in (3) one may restrict to $1\le|Z|\le2$. This is a bound on the **limiting curve**, not a relative finite-sample error expansion at $\lambda=0$. For $\lambda$ tending to infinity after taking that limit the discrepancy tends to $1+\mathbb E H_\kappa(Y_s)^2$. Analytic centering avoids this particular source of error if the null law is correct. A biased sensor calibration or misspecified null can recreate it.
