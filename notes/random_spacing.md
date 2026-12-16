# One training design for every finer grid

15 December 2026 UTC. Follow-up to the [unknown detector](unknown_link.md) and its [near-alignment refinement](near_alignment.md). This is a derivation for the idealized model. It separates the **choice of training intervals** from the architecture of the final filter.

## Main result

The two-point design can incur an extra $N^{-2/5}$ term at a fixed fractional translation. A simple alternative is to draw the log interval independently for each short history, uniformly between the same two endpoints. No training interval is shorter than the original minimum. The fitted model works for every finer query. Under the [same assumptions](unknown_link.md#model-and-result) its minimax squared risk is
$$
 R\asymp R_0=
 \min\left\{1,\frac{r^4}{\max(r,\gamma)^2}
               \left(1+\log_+(r/\gamma)\right)^2\right\},\qquad
 r=N^{-1/5},\quad \gamma=(nh_0)^{-1/2}.
 \tag{1}
$$
If the power is known and fixed at one half, omit the logarithm. These bounds hold uniformly for eligible $n$, with $q=\log(nh_0)/D\ge1$. The upper bound is on the expected risk at each query length with a common design. It does not take a maximum over a family of noisy empirical scores. The lower bound holds even for sequentially chosen training durations in this range, provided the interval is chosen **before seeing the next independent coordinates**. The single design attains the best achievable order without knowing the intended test length in advance.

In particular at $n=128,h_0=1/16,D=\log 4$, two endpoints alone have rate $N^{-2/5}$ and this design has rate $N^{-4/5}$. The same rate improvement at 128 is achievable by putting a fixed fraction at $1/8$. Random spacing eliminates the need to anticipate which fractional translation will be evaluated. The possibly large constants and the effect of saturation at near-zero inputs matter in finite data.

## Recovering a coordinate without observing a fractional map

Use a uniform variable $Z\in[0,1]$ and training spacing $h=h_0e^{DZ}$. Write $d=pD$ and
$$
 m_z(x)=f(e^{dz}a(x)),\quad T(x)=\frac{\log a(x)}d,\qquad 0<x\le1 .
$$
The absolute origin of $T$ is irrelevant. The unknown link disappears from a ratio because
$$
 \partial_x m_z(x)=T'(x)\,\partial_z m_z(x).
$$
Choose $w(z)=6z(1-z)$, and define
$$
 A(x)=\int_0^1 w(z)m_z(x)\,dz,\qquad
 B(x)=\int_0^1 -w'(z)m_z(x)\,dz.
$$
Since $w(0)=w(1)=0$, integration by parts gives
$$
 T(v)-T(u)=\int_u^v \frac{dA(x)}{B(x)}. \tag{2}
$$
This holds for any smooth unit-mass weight vanishing at both endpoints. For the stated polynomial both regression labels $w(Z)Y$ and $(12Z-6)Y$ are bounded, using $Y=S\theta$ and folding by the sign of $X$. Both regression functions have Lipschitz derivatives. Also $c\le A'\le C$ and $cx\le B(x)\le Cx$, since $B=\int w\,\partial_z m_z$. The denominator may be small near zero. That degeneracy is the origin of the $\gamma$ dependence in (1).

If a fixed fraction of histories is at each endpoint, and another positive fraction is uniform on the interval in $Z$, an even simpler implementation uses $w=1$, $A(x)=\mathbb E_Z m_Z(x)$ and $B=m_1-m_0$. The boundary term supplies the denominator. The base regression now gives the prediction directly at the transported coordinate. This mixed design also attains (1).

For context, taking $x>0$ puts the problem in the class $H(G(x)+F(z))$. [Jacho-Chávez, Lewbel and Linton](https://www.sciencedirect.com/science/article/pii/S0304407609002978) recover transformed additive models using partial derivatives and integration. Their [Theorem 2.1](https://eprints.lse.ac.uk/4416/1/Identification_and_Nonparametric_Estimation_of_a_Transformed_Additively_Separable_Model.pdf#page=6) integrates in the response coordinate using a conditional average derivative. [Horowitz and Mammen, Annals of Statistics 2007](https://arxiv.org/pdf/0803.2999) give one-dimensional estimation rates for smooth composite regressions with unknown link. The question here is the cost of extrapolating outside the observed duration range with a singular coordinate at zero, using a binary filtered terminal prediction. Equation (2) exploits the known linear form in the log interval. No priority claim about identification of transformed additive models is needed.

## Proof of the upper bound

For the continuous design split independent records into two comparable parts. Use one labelled position per record for the proof. The fixed short length costs only a fixed factor. The sign switching rate has a separate root-$N$ estimate from the empirical average of a pair of consecutive sign products. Invert its expectation $\mathbb E_Z \exp(-\kappa h_0e^{DZ})$ after projecting to its possible range. The derivative magnitude is bounded away from zero. The original terminal reduction applies once the effective responses are controlled.

**First half.** Use the [same piecewise linear estimates](unknown_link.md#learning-whole-iterates) for $A,B$, with mesh $b\asymp r$, forced zero at the origin. With the same exponentially small exception, slopes converge uniformly to within $C\sqrt r$, $\hat A'$ is bounded above and below by positive constants and $\hat B$ is between two fixed positive multiples of $x$. Verify the latter bounds and return zero if they fail. These checks use only class bounds. On the good event $\hat B'$ is bounded. At deterministic points the RMS value errors, with the good-event indicator, satisfy
$$
 \|\hat A(x)-A(x)\|_{\rm rms}+\|\hat B(x)-B(x)\|_{\rm rms}
 \le C\min(r^2,rx).
$$
Estimate $T'$ by $\hat A'/\hat B$ and set $\hat T(1)=0$. When $d$ is given use the exact leading slope $1/(dx)$ below $b$ instead. In both versions $\hat T$ maps $(0,1]$ monotonically onto $(-\infty,0]$ and its derivative with respect to $\log x$ is bounded above and below by positive constants. Cell integrals have a logarithmic formula or a linear formula when the fitted denominator is constant.

For deterministic $0<u<v\le1$, subtract (2) to estimate increment error. Above $b$, write it as
$$
 \left[\frac{\hat A-A}{\hat B}\right]_u^v
 +\int_u^v\frac{(\hat A-A)\hat B'}{\hat B^2}\,dx
 +\int_u^v A'(x)\frac{B-\hat B}{B\hat B}\,dx .
$$
Its RMS is at most $Cr^2/u$. This avoids paying the pointwise error in a differentiated estimate over the whole integration interval. Below $b$, $\hat A'/\hat B$ is a ratio of first slopes divided by $x$. The slope ratio estimates $1/d$ to RMS $O(r)$ since $B'(0)=d A'(0)$. Also $T'(x)=1/(dx)+O(1)$ by the assumed smoothness. Splitting at $b$ when needed proves the bound
$$
 \big\|\hat T(v)-\hat T(u)-T(v)+T(u)\big\|_{\rm rms}
 \le C\frac{r^2}{\max(r,u)}
   \big(1+\log_+(r/u)\big). \tag{3}
$$
With known power the logarithm is absent.

**Transport.** For a test coordinate $x>0$, a label at training location $z$ has the desired expectation at the unique $y_z$ satisfying
$$
 T(y_z)=T(x)-q-z .
$$
In fact $m_z(y_z)=f(e^{-dq}a(x))=m_* (x)$ and $y_z\asymp\gamma x$ uniformly for $0\le z\le1$. Estimate $y_z$ by solving the same equation for $\hat T$ and clip the result to an upper bound $\min(1,C\gamma x)$ known from the class. Both arguments of the fitted equation are nonpositive. The inverse log slope bound and (3) at the **true** coordinate give
$$
 \|\hat y_z-y_z\|_{\rm rms}\le
 C\gamma x\frac{r^2}{\max(r,\gamma x)}
 \big(1+\log_+(r/(\gamma x))\big). \tag{4}
$$
Clipping the estimate from above is useful because the exponential map then has derivative at most $C\gamma x$ between the two log coordinates. When $\gamma\ge r$ the right side is at most $Cr^2$, using boundedness of $t(1+\log(1/t))$ for $0<t<1$. When $\gamma<r$ it is at most $C\gamma r(1+\log(r/\gamma))$.

**Second half.** For each independent label use its observed $Z_i$ to set $u_i=\hat y_{Z_i}$. Write $U_i=|X_i|$ and $V_i=\operatorname{sign}(X_i)Y_i$. For $u\ge b$ let
$$
 K(u,U)=b^{-1}\mathbf1_{\{u-b\le U\le u\}}\left(4-6(u-U)/b\right).
$$
For $u<b$ use $K(u,U)=(u/b)K(b,U)$. Average $K(u_i,U_i)V_i$ to estimate $m_*(x)$. Conditional on the first half and $Z_i$, the bias relative to $m_{Z_i}(u_i)$ is $O(\min(b^2,bu_i))$ by affine reproduction above $b$, and Taylor expansion from zero below $b$. The conditional second moment is at most $Cb^{-1}\min(1,u_i^2/b^2)$. Consequently the averaged smoothing error in RMS is at most $C\min(r^2,r\gamma x)$, since $u_i\le C\gamma x$ and $1/(Nb)\asymp r^4$. One may condition on all the observed durations here. For the remaining bias use (4) for each $Z_i$ and the upper slope bound on $m_z$. Extend by oddness, clip to the same effective range as before, and divide by $\gamma$ in converting to effective score. This gives (1) with the constant upper bound on squared loss. The proof for the mixed design uses independent base labels in the second half and $z=0$ throughout this final step.

**Lower bound.** The local-response bump construction and the two near-zero constructions for known or unknown power in the [original proof](unknown_link.md#why-each-cost-is-necessary) bound the one-label divergence uniformly over all training multipliers in the compact interval $[1,e^d]$. In each bump the coordinate width is $O(r)$ uniformly, and the near-zero perturbations affect at most $O(r)$ mass. These estimates condition on each **chosen duration** and average over the still uniform next coordinate. The sign paths have the same conditional law under the alternatives. The chain rule for relative entropy therefore gives the same bounds for arbitrary such sequential choices. The earlier passage from score risk to the posterior on a new record finishes the lower bound.

This is an information and design result. It assumes the feature coordinate is ideal, the sign supervision is available, and the detector has a single monotone scalar argument. A change in how that coordinate itself is measured can violate the transport equation.
