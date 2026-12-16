# Identifying a velocity from one late reading per start

15 December 2026 UTC. A second use of variation in the training duration. The [transfer theorem](flow_transfer.md) asks whether accurate learned transitions at observed times force accurate answers at short times. Here we ask how to **fit** a common velocity from endpoint data without observing short steps, differentiating noisy data or taking the logarithm of a matrix. This problem has different assumptions. We observe the initial coordinates and may have only one scalar observation of the endpoint. The initial coordinates vary between records. No trajectory derivative, repeated time series or neighborhood in time of any one trajectory is required.

## A linear equation in the unknown generator

Work on a unit $d$-torus. Let $G_t$ be the lifted flow of a smooth periodic autonomous vector field $v$. At a known start $x$ observe
$$
 Y=g(G_t x)+\eta,\quad t\in[1,2],\qquad g(x)=P x+g_0(x).
$$
Here $P$ is a known constant matrix and $g_0$ is periodic, possibly unknown. This notation permits a periodic sensor with $P=0$ and the full unwrapped position with $P=I$. Take $x,t$ independent uniform and $\mathbb E[\eta\mid x,t]=0$. The integrals below are in the uniform law. A known design with density bounded away from zero permits importance weighting. Put $R(x,t)=g(G_t x)-Px-t b$ for a fixed reference velocity $b$ in sensor coordinates. $R$ is periodic in $x$. A measured centered displacement is simply $R+\eta$.

Choose one or more smooth real time weights $w$ with $w(1)=w(2)=0$, $\int_1^2 w=1$. Define
$$
 A_w=\int wR\,dt,\qquad B_w=b-\int w'R\,dt,\qquad J_w=P+D_x A_w.
$$
The chain rule for $G_t(G_s x)=G_{t+s}x$ at $s=0$ gives
$$
  \partial_t R+b=(P+D_xR)v(x),\qquad \boxed{J_w(x)v(x)=B_w(x).} \tag{1}
$$
This is the backward transport equation for observables. Both sides are linear in the conditional response at each fixed velocity. In particular the unknown vector field is evaluated at a **known** position. A nonlinear function of a noisy endpoint would in general introduce bias.

Write $v_\theta=\sum_j\theta_j u_j$ in a fixed smooth vector dictionary. For each scalar spatial test $\phi$ integrate (1) in space, taking the derivative off $A_w$. Stack sensor components, tests and time weights to get $C\theta=y$ with columns and right hand side
$$
 C_j=\mathbb E[\phi P u_j - w R\,\operatorname{div}(\phi u_j)],\qquad
 y=\mathbb E[\phi b - w'\phi R]. \tag{2}
$$
Only the terms involving $R$ need to be estimated. Known terms can be integrated exactly. The sample system uses one response per draw and is linear in those responses. Use a least squares solution with a conditioning check. We do not assume an invariant distribution of the evolving state. A poor dictionary can leave an appreciable residual even with exact data.

For the unwrapped state use a complex Fourier series $v(x)=\sum_p v_p e^{2\pi i p\cdot x}$. For $\phi=e^{-2\pi i k\cdot x}$ the equation reads
$$
 \boxed{\sum_p\left[\mathbf1_{k=p}I+2\pi i\,\widehat A_w(k-p)(k-p)^\top\right]v_p
  =\widehat B_w(k).} \tag{3}
$$
Fourier coefficients use the negative sign. Keep both signs of every wave and conjugate symmetry. Only finitely many coefficients of the **response** are needed to recover a finite vector field, even when the flow map is not band limited. The small set of spatial tests may need to be larger than the field dictionary. Fourier modes here do not need to be a Koopman invariant space.

## When can this equation be inverted?

1. For direct observation, let $\|Dv\|_\infty\le L$. A nonnegative normalized weight supported on $[a,a+h]\subset[1,2]$ gives
$$
   \sigma_{\min}(J_w(x))\ \ge\ (2-e^{Lh})e^{-La}.
$$
Indeed $D G_t(x)=D G_{t-a}(G_a x)\,D G_a(x)$. The first factor differs from the identity by at most $e^{Lh}-1$ by the variational equation, and the inverse of the second has norm at most $e^{La}$. Average the first factor before taking singular values. A narrow enough late window suffices, without an upper bound on the constant drift. The constants can still be poor. Narrowing a weight increases the cost of estimating its derivative term.
2. For a scalar or lower-dimensional sensor, stack the matrices $J_w$ in rows. If the maps $x\mapsto g(G_{t_i}x)$ at finitely many late times together have Jacobian with least singular value at least $\gamma>0$, continuity on the torus gives a bound of $\gamma/2$ for sufficiently concentrated weights around those times. This is a local rank condition. For two independent translations with the sensor $\cos(2\pi x_1)+\cos(2\pi x_2)$ and distinct positive speeds, four equally spaced observations in $[1,2]$ suffice whenever the four signed phase factors at that spacing are distinct. This follows from the real form of a Vandermonde matrix applied to the two sine-cosine pairs. A sensor insensitive to a coordinate throughout this interval can make (1) singular.
3. If the stacked $J$ has the lower bound $\gamma$ and the $u_j$ are orthonormal in $L^2$, then $\|Jv_\theta\|_2\ge\gamma\|\theta\|$. Project onto increasing sets of Fourier tests. The projection error tends to zero uniformly on the unit sphere of this **finite** dictionary, since the images of the individual basis elements converge. Hence a finite test set has $\sigma_{\min}(C)\ge\gamma/2$ by Parseval. In the band-limited case let the dictionary have bandwidth $K$ in sup norm. A uniform approximation to $J$ of error $\gamma/2$ in operator norm by a trigonometric polynomial of bandwidth $B$ suffices with tests through $K+B$. Its product with each velocity is in that test space, bounding the optimal projection error. Singular values can be poor even with more than enough scalar equations.

This argument also applies to several independent endpoint channels or protocols sharing an initial coordinate convention and the same first evolution. A fixed observed suffix can itself define $g$. This connects to [predictive tests](predictive_transfer.md), which do not require identical learned and physical state coordinates.

## Error and variance reduction

Suppose $C$ has least singular value at least $\lambda$, the true parameter is in a known compact convex ball, and the basis, weights and their first derivatives are bounded. On $\sigma_{\min}(\widehat C)\ge\lambda/2$ project the ordinary least squares estimate onto the ball, otherwise use its center. By the pseudoinverse bound the parameter error on this event is at most $2\|(\widehat C-C)\theta_*-(\widehat y-y)\|/\lambda$. The bad event has probability at most $4\mathbb E\|\widehat C-C\|_F^2/\lambda^2$. With independent draws and bounded conditional noise variance this gives squared error $O(1/n)$ for each fixed problem. A Gaussian subfamily with a constant unknown speed seen directly and fixed positive noise variance gives the matching squared-error order by comparing speeds separated by a small multiple of $1/\sqrt n$. For a fixed bounded forecast horizon and uniformly Lipschitz fields, integration of the velocity error with Grönwall gives the corresponding upper bound on mean squared position error. Numerical error of the final solver is additional.

With a preliminary approximation $U(x,t)$ from independent data, integrate all the terms involving $U$ exactly in (2), then estimate the same functionals on $R+\eta-U$ by averaging the other samples. The equations depend linearly on $R$, so the correction is unbiased even with a poor $U$. Conditional variance is bounded by a constant times $(\mathbb E\|\eta\|^2+\|R-U\|_2^2)/n$. The same expression bounds parameter risk up to constants using the preceding test. The roles of the two halves may be exchanged and their moment estimates averaged. Independence between the two resulting estimates is unnecessary by the squared triangle inequality. Subtracting a fitted constant drift is already a variance reduction. Approximate integration requires controlling its bias. A model included solely as a control for variance need not extrapolate to any short time.

## Iterative correction with no simulator derivatives

There is a useful exact identity when we can simulate a long response from a current parameter. Let
$$
 L_\theta Z=(w'\phi-w\,\operatorname{div}(\phi v_\theta)) Z,
$$
stacked as in (2). Denote the response of the candidate by $R_\theta$ and the true response by $R_*$. The candidate may use **any periodic part of its own sensor**, including one estimated from the same observations. It must use the same linear part $P$, centering $b$ and autonomous dynamics $v_\theta$ throughout the time window. Each candidate satisfies its own weak equation. Subtract it from the equation with the true data and the candidate parameter. We obtain
$$
 \boxed{\mathbb E[L_\theta(R_*-R_\theta)]=C_*(\theta-\theta_*).} \tag{4}
$$
The matrix on the right is the one computed on true data. Thus, in population, one step using its left inverse gives the exact parameter from **any** candidate in the family. This holds for a nonlinear map from parameters to endpoints. The expectation here means the population integral with the proposed coordinates held fixed. It uses exact candidate dynamics and accurate integration. For example if $P=b=0$, even the candidate that reports zero everywhere has zero weak residual under its own dynamics. A good sensor estimate matters for reducing finite-sample variance and predicting future readings. It is unnecessary for this population identity.

For an implementable iteration estimate $\widehat C$ once. From the current $\theta$ subtract $\widehat C^\dagger \mathbb P_n L_\theta(R_*+\eta-R_\theta)$ and project onto the ball. One can reuse the same samples. For the next fixed-point guarantee use the correct fixed sensor. In the noiseless case, assume the model responses have bounded continuous derivatives up to order two in the parameter on this compact ball, uniformly over starts and durations, and use exact simulations. The empirical derivative of the residual in (4) then converges uniformly to $C_*$ almost surely. To see this, apply the strong law on finite nets of mesh $1/m$, $m=1,2,\ldots$, then use the uniform Lipschitz bound and a countable intersection. As $\widehat C\to C_*$, the pre-projection update has derivative norm bounded by
$$
 \|\widehat C^\dagger\|\sup_\theta\|\widehat C-D_\theta\mathbb P_n L_\theta(R_*-R_\theta)\|\ \longrightarrow\ 0.
$$
The projection is nonexpanding. Almost surely for all sufficiently large samples the map is a contraction with fixed point $\theta_*$, even on the reused sample. For independent mean-zero finite-variance noise under the stated conditional assumption, the additional term in the derivative is an empirical average of finitely many integrable, mean-zero random variables. The same contraction argument gives a unique empirical fixed point for large samples. Its distance from the true parameter is bounded by the size of one update at truth divided by one minus the contraction factor, hence $O_p(n^{-1/2})$. This is a fixed-dictionary statement. Uniform control can require far more samples than the number of fitted coefficients. Uniform simulator error $\tau$ in responses incurs an additional error of order $\tau$ per step with fixed constants by comparison with the ideal contraction. A fixed inaccurate simulator need not have a unique fixed point.

### Fitting an unknown sensor at every iteration

For a finite vector of fixed smooth sensor features $f(z)$, take $g_0(z)=f(z)^\top\alpha$ for one channel, repeating the argument for more. At a proposed velocity compute $Z_\theta=G_T^\theta(X)$, form the matrix $S_\theta=\mathbb P_n f(Z_\theta)f(Z_\theta)^\top$ and fit
$$
 \widehat\alpha(\theta)=S_\theta^{-1}\mathbb P_n f(Z_\theta)(Y-PZ_\theta).
$$
Under the same compact, smooth assumptions with uniformly bounded flow and parameter derivatives through order two, suppose the features are linearly independent in spatial $L^2$. For uniform starts the endpoint law has a uniform lower density bound by the Jacobian estimate. Thus the population Gram matrices have eigenvalues bounded away from zero uniformly in $\theta$. Almost surely the empirical matrices share such a bound for large $n$. On the exceptional event one may use any bounded fallback.

The net argument above, now with integrable envelope $C(1+|Y|)$, gives uniform convergence of these empirical moments and their first derivatives. The inverse and product rules give uniform convergence of the fitted sensor and its parameter derivative to the respective population functions. Expand the empirical weak residual into the part independent of $\alpha$ and the columns multiplying $\alpha$. The same uniform convergence holds for all these parts and their derivatives. After multiplication the derivative converges to the derivative of (4), since that identity holds for **each** population choice $\alpha(\theta)$. This yields the same contraction. With no noise and a realizable sensor the empirical least squares solution at truth reproduces every response, so the empirical fixed point is exactly the true parameter. With noise, the error in the sensor coefficients at the true parameter is $O_p(n^{-1/2})$ by ordinary finite-dimensional least squares. Thus a single empirical update at truth is still $O_p(n^{-1/2})$ and so is the fixed-point error.

The velocity consistency argument even allows a misspecified finite sensor span. The uniform derivative argument is unchanged. At truth the population residual vanishes for any chosen sensor, and the finite sample error in it is $O_p(n^{-1/2})$ by finite-dimensional moment estimation and the uniform Gram bound. Exact empirical recovery in the noiseless case may then fail. A misspecified sensor can also give persistent prediction error despite consistent recovery of the field. Rank of the weak system and realizability of the **velocity** are essential throughout.
