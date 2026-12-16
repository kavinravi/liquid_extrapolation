# When a smooth motion needs fewer numbers

15 December 2026 UTC. After the [first compression test](broad_storage.md), three averages beat the exact second-degree log on all 16 affine queries at the planned fast test resolution. The order prediction itself passed a time-dilation test on jagged inputs. There is a difference between traversing an entire fixed shape faster and looking at an increasingly short section of a smooth motion.

## An exact small-block result

Let $r\ge 1$ be fixed. Consider controls on $[0,h]$ with $|u|\le1$ and $|u^{(j)}|\le1$ for $1\le j\le r$, using classical derivatives. Arbitrary positive fixed bounds work after rescaling. Use the [same late calibration problem](rotation_memory.md), with scalar output $e_1^\top R(h)e_2$ and a compact set of calibrations containing an open set. The encoder is continuous on each finite-dimensional family used below, as it would be for a map continuous in the sup norm on paths.

**Affine calibration.** A summary of $3r$ reals achieves uniform error $O(h^{2r+1})$. With fewer than $3r$ the worst-case error is at least $c_r h^{2r-1}$. Thus the minimum dimension for $o(h^{2r-1})$ is exactly $3r$. In particular six reals give fifth-order local accuracy and nine give seventh-order accuracy for sufficiently smooth data. In [the rough case](rotation_order.md) six are insufficient even for third order with unknown offset.

For arbitrary encoders and any $\epsilon>0$, the least number of bits at sufficiently small $h$ is
$$
 \sum_{k=0}^{r-1}3\log_2^+(h^{2k+1}/\epsilon)+O_r(1)
 \quad\text{provided }\epsilon\ge C_r h^{2r+1}. \tag{1}
$$
Here $\log^+(x)=\max(0,\log x)$. The lower bound still holds for smaller errors. Constants can depend on the calibration set. One may request the full matrix for the same order and cost. All bounds concern an individual block of known duration.

**No offset, motion in a known direction.** With linear calibration only and $u_1\ge c$ for a fixed $0<c<1$, the threshold is $2r+1$. The same bit formula holds with multiplicities 3 at $k=0$ and 2 at $k\ge 1$. For unrestricted linear calibration and arbitrary motion the two dimension results give lower and upper bounds $2r+1$ and $3r$ respectively. We leave that exact case open.

## Upper bound

Write $P_k$ for the degree-$k$ Legendre polynomial on $[-1,1]$. Store
$$
 a_k=(2k+1)\int_0^1 P_k(2x-1)u(hx)\,dx,\qquad 0\le k<r .
$$
Reconstruct the polynomial $p(t)=\sum_{k<r}a_kP_k(2t/h-1)$ and solve the calibrated equation on this polynomial. The stored numbers merge by affine changes of variable on the two subblocks, because a polynomial test of degree less than $r$ restricts to a polynomial of the same maximum degree. A fixed invertible linear change of coefficients has no effect on the dimension.

Taylor approximation of $u$ to degree $k-1$ and orthogonality give $a_k=O(h^k)$. Consequently the derivatives of $p$ through order $r$ are bounded uniformly in $h$. The residual $u-p$ has sup norm $O(h^r)$ by Taylor approximation through degree $r-1$ and boundedness of this fixed projection in sup norm after rescaling. It integrates to zero against every polynomial of degree less than $r$.

Let $U_u(t,s)$ denote the rotation propagator using amplitude $u$ from $s$ to $t$. With $\dot R=[Wu+b]R$, exact variation of constants gives
$$
 R_u(h)-R_p(h)=\int_0^h U_u(h,t)[W(u(t)-p(t))]U_p(t,0)\,dt .
$$
For each component $i$ the multiplier $U_u(h,t)[We_i]U_p(t,0)$ has bounded derivatives in $t$ through order $r$, uniformly, by differentiating the propagators. Subtract its degree-$(r-1)$ Taylor polynomial, which integrates to zero against the residual. The remaining product is bounded by $O(h^r)O(h^r)$ over a length $h$. This proves the error. In implementation one must also account for integration and sampling error.

The same calculation with $p,\widetilde p$ coming from two admissible controls shows
$$
 \|R_p-R_{\widetilde p}\|_\infty
 \le C\sum_{k<r} h^{k+1}|a_k-\widetilde a_k|. \tag{2}
$$
Use the Taylor polynomial through degree $k-1$ against each mode. For (1), partition each coordinate range $O(h^k)$ into intervals of width $c'\epsilon h^{-k-1}$ for sufficiently small $c'$. Use one admissible representative per occupied cell. This keeps all derivative bounds uniform. The projection errors at the two ends consume at most half the tolerance with sufficiently large $C_r$. Counting the cells proves the upper bound.

In the linear case with positive first component change time to $s(t)=\int_0^t u_1(v)\,dv$. The new controls are $(1,u_2/u_1,u_3/u_1)$ at inverse time. Their first $r$ derivatives are uniformly bounded because $u_1\ge c$. Keep $s(h)$ and the first $r$ coefficients of each of the two varying channels. The new duration lies in $[ch,h]$. This encoding is continuous, for example by writing each moment as an integral in the original time. To count bits, quantize $s(h)$ to order $\epsilon$. On the unit interval the rescaled generator is the duration times the polynomial generator, so changing the duration alone costs $O(\epsilon)$ by the same propagator identity. The two remaining channels use (2). The lower bound below uses this direction condition as well.

## Lower bound with an arbitrary decoder

Use $u_*=\beta e_1$ with $0<\beta<1$ (choose $\beta>c$ if necessary). Perturb it by
$$
 u_v(t)=u_*+\sum_{k=0}^{r-1} h^k P_k(2t/h-1)v_k,\qquad |v|\le\rho.
$$
In the affine case each $v_k$ has three coordinates. In the linear case keep $v_0$ unconstrained in direction and use only coordinates two and three when $k\ge1$. Take $\rho$ small and fixed so all commands obey the bounds. Derivatives of the perturbation through order $r$ are $O(\rho)$, with constants depending on $r$.

Compare $u_v$ and $u_w$ using the same propagator integral as above. First replace both propagators in its kernel by those for $u_*$. For $Y=Wu_*+b$, the resulting term for $\Delta_k=v_k-w_k$ is
$$
 h^{k+1}\exp(h[Y])\int_0^1 P_k(2x-1)
 \,[\exp(-hx[Y])W\Delta_k]\,dx .
$$
By orthogonality, division by $h^{2k+1}$ gives the limit
$$
 \gamma_k[[Y]^k W\Delta_k],\qquad
 \gamma_k=\frac{(-1)^k}{k!}\int_0^1 P_k(2x-1)x^k\,dx\ne0,
$$
where the outer brackets convert a vector to a skew matrix. The remainder after division is uniformly $O(h)|\Delta_k|$ by the exponential series.

The scalar projections of these limits are jointly injective as functions of calibration. Different $k$ give different homogeneous degrees in the entries of $A$. A projection vanishing on an open set would vanish everywhere, and rotation equivariance then forces the vector polynomial itself to vanish. For $k=0$ a nonzero $\Delta_0$ gives a nonzero $W\Delta_0$ for some $W$. For $k\ge1$ we can make $Y$ nonzero and perpendicular to a nonzero $W\Delta_k$. In the affine case choose the offset freely. In the linear case use $W=I$ and $\Delta_k\perp e_1$. Thus the projected linear map is bounded below on its finite-dimensional domain, with the sup norm over the prescribed calibration set.

Replacing the constant propagators by the true pair changes the kernel and its first $r-1$ time derivatives by $O(\rho)$. For the undifferentiated bound apply variation of constants, then differentiate the equations on both endpoints and use the derivative bounds on the controls. Subtracting the Taylor polynomial through degree $k-1$ against each mode shows an error at most $C\rho\sum h^{2k+1}|\Delta_k|$ for this replacement. Choose $\rho$ and then $h$ sufficiently small. We have proved
$$
 \sup_A |F_v(A)-F_w(A)|\ge c'\sum_{k<r}h^{2k+1}|v_k-w_k|.
$$
An antipodal collision on the parameter sphere gives the real-coordinate lower bound. A rectangular grid inside the ball with coordinate spacings $3\epsilon/(c'h^{2k+1})$, using only one point when the spacing exceeds the coordinate range, gives (1) by counting separated inputs.

## What a record can tell us

This is a projection theorem with exact input moments. Errors from sampling the motion can dominate, especially at the smallest scales. If the input is held constant between samples, its high derivatives do not satisfy the smooth theorem. We use the rough result for worst-case interpretation and test the polynomial reconstruction as a separate hypothesis on measured records. Convergence for the polynomial decoder also requires sufficiently accurate integration of its inferred trajectory. The dimension statement allows that cost. It does not promise low latency.
