# Calibrating an unknown curve by paired pulses

16 December 2026 UTC. Upper bound for the [smooth-curve prediction problem](curves.md). The estimator can choose an exact initial condition and real-valued controls. Test sequences remain independent of training. We first describe the simpler fixed-length result.

## One regressor from the end of a trajectory

Let $\chi(a)=\mathbb E\exp(i a Z)$ for one control coordinate, $q=(1+\chi(1))/2$, $d=\chi'(1)$. The [sphere marginal](mixing_identification.md#a-direct-estimate-from-unstructured-short-data) gives $\chi(1)=8J_2(3)/9$ and $d=-8J_3(3)/3\ne0$. For example the alternating series for $J_3(3)$ starts positive with strictly decreasing terms. Draw a random word of fixed length $L$ as at test time. Let $Y$ be its noisy response. For a proposed moved coordinate $j$ and the other coordinate $i$, consider the vector
$$
 T=\sqrt2\,Y\sin(X_j+\gamma)\,u_1
$$
on examples with initial type $k$ and question $I=j$. Conditional on both starting angles in those examples,
$$
 \mathbb E[T\mid X,k_1=k,I=j]=
 \begin{cases}
 d q^{L-1} v_k(X_i)&\text{if command }k\text{ moves }j,\\
 0&\text{otherwise}.
 \end{cases}
$$
To see this, integrate out the suffix, which multiplies the unit wave by $q$ per command. Integrating $\gamma$ gives $-\sin(u_1^\top v_k)$ when $j$ moved and zero otherwise. Differentiating the radial characteristic function gives the formula. The Gaussian measurement noise has zero conditional mean.

Thus a terminal observation identifies all five components of each curve pointwise almost everywhere. Continuity identifies them everywhere. The two proposed axes are distinguishable since the norm of one regression is fixed and positive and the other vanishes. The constant $q^{L-1}$ can be small. This estimator is only used for fixed $L$.

For completeness, divide by $dq^{L-1}$ and estimate the vector regressions by piecewise polynomials of degree $p-1$ on $K$ equal intervals. Use a fixed orthonormal polynomial basis for the uniform probability on an interval, rescaled from $[0,1]$. Estimate each coefficient by the mean over **all** $N$ examples of the regressor times its polynomial and the indicator of that interval, type and query, multiplied by $8K$. Taylor approximation gives uniform bias $O(K^{-p})$ because this projection has bounded operator norm from bounded functions to bounded functions at fixed $p$. Each coefficient has variance $O(K/N)$. Indeed the scaled single-observation summand has moments of order $h\ge2$ bounded by $h! C^h K^{h-1}$ by Gaussian tails and event probability $1/(8K)$. Exponential Markov bounds on the series of the centered moment generating function give tail at most $2\exp[-c N\min(t^2,t)/K]$ at error $t$. A union bound on $O(K)$ coefficients and $K\asymp(N/\log N)^{1/(2p+1)}$ give sup error
$$
 O_p((\log N/N)^{p/(2p+1)}).
$$
Choose for each type the regression with larger supremum norm, using any balanced assignment on ties or inconsistency. The probability of wrong wiring vanishes uniformly. The phrase "fixed length" matters. Extra dependence of $q^{L-1}$ on $m$ has not been absorbed into the rate.

## Experiment allocation for a growing cap

It suffices to treat $\log N=O(m)$ and $L=O(m)$ in the construction. With target precision capped at $b_0=(\lambda+1)m$, use only $\lceil e^{C m}\rceil$ labels or $\lceil C m\rceil$ commands if more are available, choosing $C$ sufficiently large. Neither truncation lowers $\min(b_{\rm law},b_0)$ up to bounded rounding. Use the resulting $N,L$ below. We need only the case $b_{\rm law}\ge c m$ for fixed $c>0$ because the zero predictor suffices on the lower side of the transition.

Set
$$
 K=\left\lfloor m^{-16}\min\{N,(N s^{2L})^{1/(2p+1)}\}\right\rfloor,\qquad n=N/K.
$$
Use $K$ equally spaced locations, including zero, for each of the four types. They grow exponentially in number and $n\ge m^{16}$. Use at most $C_1 m$ distinct scalar experiments per location, with $R=\lfloor n/(C_1 m)\rfloor$ repeats each, increasing the constant to include all four types. The noises of repeated experiments are independent. Conditional on any preceding history, the mean error of a group has Gaussian standard deviation $\sigma/\sqrt R$. With probability tending uniformly to one all such errors have magnitude at most
$$
 \delta=C_2\sqrt{m/R}=O(m/\sqrt n)
$$
by a union bound over at most exponentially many groups, taking $C_2$ large.

## Establishing coordinates and tangents

At a reset choosing both coordinates zero, try each unit basis vector as a control, and observe each coordinate through $\sqrt2\sin(x_j)$ at the end. The unchanged coordinate stays zero. On the moving coordinate invert sine on $[-1,1]$ after clipping the estimated sine to this image. The five results must have norm within $O(\delta)$ of one. This identifies the wiring on the good noise event. At each grid location reset the held angle to that location and the moving one to zero. Repeat the basis measurements just for the moved angle. Normalize to obtain a unit estimate with error at most $C_3\delta$. Repeat at a distance $m^{-2}$ in the held angle to form a forward difference. Lipschitz derivatives give an estimated tangent within $C(m^{-2}+m^2\delta)$ of the true tangent. This is $O(m^{-2})$. All calibration costs are included in $C_1$.

At each subsequent stage project the same estimated tangent perpendicular to the **current** estimated value and normalize. Denote the result by $\widehat w$. If the maximum error of all current values is $E$, then
$$
 \|\widehat w-v'_k(x)\|\le C(m^{-2}+E)
$$
at each of the calibrated points. This follows from the true orthogonality $v_k^\top v'_k=0$ and the unit lengths. Outside the good event all missing or degenerate directions can be filled arbitrarily.

## A contrast that removes the unknown background motion

Work at one grid location for type $k$, with reset $z$ at that location on $i$ and zero on $j$. Use an orthonormal basis of the four-dimensional space perpendicular to the current unit value estimate $\widehat v$. For each basis vector $e$ make two length-$\ell$ experiments.

1. Start with command $k$ and control $+Ae$ or $-Ae$.
2. From step 2 alternate axes, first holding $j$. On axis $j$ use one fixed type calibrated at zero. On axis $i$ use $k$. Set every control to $A\widehat w$ at its respective **reset** location. The two suffixes are identical.
3. For the last moved coordinate $b$, observe $\sqrt2\sin(x_b-z_b)$ via the choice of query angle. Subtract the two means. No observation during either trajectory is required.

Let $h_0=0,h_1=1,h_t=A h_{t-1}+h_{t-2}$ and note that
$$
 h_t=\frac{s^t-(-1/s)^t}{s+s^{-1}} .
$$
The nominal difference in the last moved coordinate is $2Ah_\ell\,e^\top v_k(z_i)$. The two trajectories have exactly the same background error sources on the suffix. Their **difference** therefore admits a relative error estimate even when the desired component is arbitrarily close to zero.

More precisely, suppose $s^\ell E\le c_0$ with $c_0$ small. On both experiments the displacement at every reset location is at most $A E$ when evaluated at the reset itself. The step maps are $s$-Lipschitz on lifts. Both paths consequently remain within $C E s^t$ of the reset at step $t$. The slope in the difference update, by integrating the derivative between the two previous angles, is between
$$
 A[1-C(m^{-4}+E^2s^{2t})]\quad\text{and}\quad A.
$$
Indeed both the normalized measured tangent and the true tangent at each intervening point have unit length. Their dot product differs from one by half their squared distance. The slopes are positive for sufficiently small $c_0$. The output of the alternating difference recurrence is a polynomial in these slopes with nonnegative coefficients and each slope having degree at most one. Its ratio to the nominal value, for nonzero first difference, lies between the product of the lower relative bounds and one. If the first difference vanishes, every later difference vanishes. Taking the sine in the final query incurs another relative error at most $C E^2s^{2\ell}$. Hence, dividing the mean contrast by $2\sqrt2 A h_\ell$ estimates $e^\top v_k(z_i)$ with absolute error at most
$$
 C\left[(m^{-3}+c_0^2)E+\delta s^{-\ell}\right].
$$
All constants may depend on the fixed cap coefficient in $L\le C m$, on $H$ and on $A$.

Combine the four coordinates into a vector $d$ in the tangent hyperplane. Project to its ball of radius $1/2$ if needed. Replace the center by
$$
 \sqrt{1-\|d\|^2}\,\widehat v+d.
$$
The correct positive branch applies throughout the good event. This update is uniformly Lipschitz in $d$ on that ball and exact on the true four projections. Use previous stage estimates for every experiment in a stage. Taking $c_0$ small enough and then $m$ large enough, the new uniform error is at most $E/(2s)+C_4\delta s^{-\ell}$. Starting at $\ell=1$ with $E\le C_3\delta$, induction gives error $\le C_5\delta s^{-\ell}$ after every stage through $L$, with $C_5\ge \max(C_3,2C_4)$. In particular the small-neighborhood condition for the next stage holds since $s C_5\delta\to0$.

## Extending the estimates to the full circle

Use local polynomial interpolation of degree $p-1$ with a fixed stencil of $p$ consecutive grid nodes on each interval, unwrapping the circle where necessary. Taylor's formula and the bounded norm of this fixed interpolation rule give uniform error at most
$$
 C_6 (K^{-p}+\delta s^{-L})\le\operatorname{poly}(m)\exp(-b_{\rm law}).
$$
The second inequality follows in the first regime by balancing $K^{-p}$ against $\sqrt{K/N}s^{-L}$ before the polynomial reduction of $K$. In the saturated regime $s^L\ge N^p$.

## Computing the confidence test directly from fitted values

Neither interpolant has to obey the norm or speed constraint. It can even have jumps at the cell boundaries. Use it directly in the simulated update. Let $\rho$ bound its uniform error. At a simulated pre-step position $x$ compute the centered difference
$$
 \widehat w_k(x)=\frac{\widehat v_k(x+h)-\widehat v_k(x-h)}{2h},
 \qquad h=m^{-K_0}.
$$
Uniformly in $k,x$ its error relative to the **true tangent at that simulated position** is at most $Hh/2+\rho/h$. This follows by integrating the true tangent on the interval and bounding each of the two evaluation errors. On the event used in this proof $\rho\le\operatorname{poly}(m)e^{-c m}$. Even across joins the second term is smaller than $h$ eventually. Clip the dot product of the estimate and the current control to $[-A,A]$.

In the [memory proof](mixing_memory.md#storing-the-derivative-in-logarithmically-many-bits) let $M_t$ denote the derivative of the true law at the predicted position. This is an auxiliary quantity. The computable matrix differs by at most $O(m^{-K_0})$ in norm. In the product recursion the extra matrix error at stage $t$ therefore costs at most $C m^{-K_0}\|\widetilde P_{t-1}\|_F$, exactly the order already allowed for rounding. Take $K_0$ at least as large as the mesh exponent there. Both the matrix used and its inverse have norm at most $s$. One still needs only a logarithmic number of persistent bits for the diagnostic.

For tracking the state, expand the true field between the two positions. At the predicted position the further change from evaluating the fitted field is at most $A\rho$ per command. This gives the same quadratic remainder estimate with no derivatives of the estimated functions. The current input, table of learned parameters and temporary arithmetic follow the [same conventions](curves.md#proposed-minimax-result) as before. Each field or tangent evaluation reads a bounded number of neighboring coefficients at fixed $p$. No search over the smoothness class is necessary.
