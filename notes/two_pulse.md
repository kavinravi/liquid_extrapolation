# Learning a clock from two pulse responses at one sampling rate

14 December 2026 UTC. A mathematical follow-up to the [variable transport experiment](volume.md) and [order test](order_reversal.md). This is a restricted identification problem. The learner knows the transport observation, the translation structure of the actuator, its reset and the sign of the gain. It need not be told the shape of the field.

## Setup

A drive $u$ held for $t$ units moves a scalar actuator by $\dot z=g(u-z)$. Take $g(0)=0$ and $0<a\le g'\le L$ on $[-1,1]$. For the finite-data rates also assume $g'$ has Lipschitz constant at most $B$. The speed is $1+c z$ with fixed $0<c<1$. No odd symmetry is assumed. The response is mean outgoing tracer flux through a pipe of unit volume, as in the [definition](volume.md). During calibration use a pipe filled with concentration one, feed the same concentration and reset the actuator to zero. Holding the drive at zero during prefill achieves this. During prediction start with an empty pipe, actuator zero, any signed payloads of magnitude at most one and $|u|\le1/2$. This last restriction keeps all encountered residuals in the calibrated range. Both drive and payload can change after every interval.

A probe sets drive $u\in[-1,1]$ for time $h$, then zero for time $h$. Observe only the **two interval means** of flux. The sampling step $h>0$ is fixed for the entire calibration. Two means are needed per chosen amplitude. Exact recovery below uses the response curves over all amplitudes. The finite experiment uses a grid.

## Identification

Write $\phi_t(r)$ for the solution of $\dot r=-g(r)$ and define
$$
 F(r)=\frac1h\int_0^h\phi_t(r)\,dt,\qquad q(r)=r-\phi_h(r).
$$
In the first command the residual starts at $u$. Its terminal value is $\phi_h(u)$, hence $z(h)=q(u)$. The second command starts with residual $-q(u)$. If $Y_1,Y_2$ are the measured fluxes then
$$
 \frac{Y_1(u)-1}c=u-F(u),\qquad
 \frac{Y_2(u)-1}c=-F(-q(u)).
$$
Define $A(s)=(1-e^{-s})/s$. Since $e^{-Lt}\le\partial_r\phi_t(r)\le e^{-at}$, we have $m=A(Lh)\le F'\le M=A(ah)$. Thus the first measurement curve gives a strictly increasing $F$ and the second gives
$$
 q(u)=-F^{-1}(-(Y_2(u)-1)/c).
$$
The identity $\partial_r\phi_t(r)\,g(r)=g(\phi_t(r))$ follows by differentiating composition at time zero. Integrating it yields the reconstruction
$$
 \boxed{\displaystyle g(r)=\frac{q(r)}{hF'(r)}.}
$$
In coordinate $w=F(r)$ the same system satisfies $\dot w=-q(F^{-1}(w))/h$. These are two ways to implement the step. Below we estimate $g$ explicitly.

Even an unknown gain is identifiable with exact curves. Put $s=h g'(0)>0$. At zero the derivatives of $Y_1$ and $Y_2$ are $c[1-A(s)]$ and $c A(s)(1-e^{-s})$. Their ratio, second divided by first, is
$$
 R(s)=\frac{(1-e^{-s})^2}{s-1+e^{-s}} .
$$
It decreases strictly from two to zero. The derivative has negative sign precisely when $2s e^{-s}<1-e^{-2s}$, or $s<\sinh s$. Recover $s$ from the ratio and then $c$ from the first derivative. Sensitivity of this inversion at finite precision is a separate issue. The remaining results assume **known** $c$.

## A second-order estimator from noisy averages

Use a uniform grid of spacing $\delta=1/k$, $k\ge2$, with $2k+1$ knots including zero. Let the absolute error on each measured flux be at most $\epsilon$ and set $e=\epsilon/c$. All error bounds here are deterministic. Define
$$
 K=Bh e^{-ah},\qquad H=\frac B h \int_0^h t e^{-at}\,dt .
$$
The spatial derivative of the flow is $\exp(-\int_0^t g'(\phi_v(r))\,dv)$. Its Lipschitz constant is bounded by $Bt e^{-at}$ since the flow is nonexpanding. Therefore $q'$ and $F'$ have Lipschitz constants at most $K$ and $H$.

1. Form the sampled $F$ by the first measurement identity. Enforce minimum slope $m$ and the value zero at zero. For a sampled function $f$ with true minimum slope $b$, subtract $br$, take a running maximum from the left and restore $br$. Before this operation anchor the subtracted values at zero, clipping those on the negative side to at most zero and those on the positive side to at least zero. All these operations preserve any uniform error bound relative to the anchored, nondecreasing target. Interpolate linearly. Then $\|\hat F-F\|_\infty\le E_F=e+H\delta^2/8$.
2. Estimate $q$ at each knot using $\hat F^{-1}$, clipping the input to its range. The inverse extended constantly outside that range is $1/m$-Lipschitz. The knot error is at most $E_q=(e+E_F)/m$.
3. Estimate $F'$ with centered differences of $\hat F$, and the second-order one-sided three-point formula at either boundary. Clip the estimate $D_i$ to $[m,M]$. Compute $\hat q_i/(hD_i)$, enforce minimum slope $a$ and zero anchor as above, and interpolate linearly. The resulting piecewise affine function $\hat g$ defines a continuous-time cell.

The derivative need not have second-order accuracy at zero. The **weighted** error does. A centered difference averages $F'$ over two adjacent cells. The right-edge formula averages with weights $3/2,-1/2$ on the last and preceding cell, respectively, and the left edge is symmetric. Each rule integrates constants, cancels the linear term about the target knot $r$, and has absolute second moment at most $5\delta^2/3$. Apply the rule to
$$
 h g(r)F'(v)-q(r)
 =q(v)-q(r)-h F'(v)\left[g(v)-g(r)\right].
$$
After subtracting the linear term, the remainder in magnitude is at most
$(K/2+hMB/2+hHL)|v-r|^2$.
The grid noise perturbs the derivative estimate by at most $4e/\delta$. Clipping toward the range of the true derivative cannot enlarge its error. Dividing by $hD_i$, using $|g(r)|\le L$, and including interpolation gives
$$
 \boxed{\displaystyle
 \|\hat g-g\|_\infty\le D=
 \frac{B\delta^2}{8}
 +\frac{E_q+\frac53\delta^2(K/2+hMB/2+hHL)+4hL e/\delta}{hm}.}
$$
In particular the field error is $O(\delta^2+\epsilon/\delta)$. With at most $N$ pulse pairs use a grid spacing of order $\max(N^{-1},\epsilon^{1/3})$. The rate is $O(N^{-2}+\epsilon^{2/3})$ with constants depending on the stated class. This assumes exact arithmetic after measurement. Extra floating-point error is outside the bound.

## An exact step for the learned field

The segments on either side of the origin can be tabulated separately. Work with magnitude $s=|u-z|$ and the positive field $p(s)=\sigma\hat g(\sigma s)$ for sign $\sigma$. Within a command the sign cannot change. Tabulate the primitives
$$
 T'(s)=1/p(s),\qquad P'(s)=s/p(s)
$$
with $T(\delta)=0$, $P(0)=0$. On any segment $p(s)=b(s-d)$, $b>0$, with left endpoint $l>0$,
$$
 T(s)-T(l)=b^{-1}\log\frac{p(s)}{p(l)},\qquad
 P(s)-P(l)=(s-l)/b+d[T(s)-T(l)] .
$$
The first segment has $d=0$, $T(s)=\log(s/\delta)/b$ and $P(s)=s/b$. The inverse is exponential within each segment. For nonzero initial magnitude $s$, set
$$
 s'=T^{-1}(T(s)-t),\qquad z'=u-\sigma s',\qquad
 \Delta C=t(1+cu)-c\sigma[P(s)-P(s')].
$$
At zero residual simply hold $z=u$. Each command needs interval lookup, regardless of how many knots it crosses. This preserves the measured quantity under subdivision of held inputs in real arithmetic. Closed-form one-dimensional piecewise affine flows are established methods. See [Martinez, Viles and Olaizola, ICML 2022](https://proceedings.mlr.press/v162/martinez22a.html). The volume primitive also propagates the integral along the path.

## Why the accuracy bound does not grow with elapsed time

Both states stay in $[-1/2,1/2]$ from the zero reset. Scalar contraction gives $\sup_t|\hat z(t)-z(t)|\le D/a$ by comparison with $\dot x=-ax+D$. Thus the speed error is at most $\eta=cD/a$ over **any** command history. Use $v_-=1-c/2$ and $v_+=1+c/2$.

Write $C(t)$ for cumulative volume. Let $b(t)$ be the entry time of material exiting at $t$, clipped to zero before the front. Then $C(b(t))=[C(t)-1]_+$. The input interval corresponding to an output interval $[t_0,t_1]$ of duration $t$ has length at most $t v_+/v_-$. The error in integrating a bounded tracer on that same interval under the estimated speed is at most $t\eta v_+/v_-$. For each endpoint $s$,
$$
 \left|\hat C(\hat b(s))-\hat C(b(s))\right|
 \le \eta [s-b(s)]\le\eta/v_- .
$$
Indeed subtract $\hat C(b(s))$ from the projected quantity $[\hat C(s)-1]_+$ and use that the projection fixes every nonnegative number. When $b(s)=0$ use $C(s)\le1$. Only a single pipe volume of travel matters. Moving the two integration limits therefore adds at most $2\eta/v_-$. For every schedule with durations at least $\tau$,
$$
 \boxed{\displaystyle
 \|\hat y-y\|_\infty
 \le\min\left(2v_+,\ \frac{cD}{a v_-}(v_++2/\tau)\right).}
$$
This also bounds root mean squared error over independent fair signs. The [matching lower bound](pulse_limit.md) explains why calibration at one cadence can support genuine resolution extrapolation yet eventually fail at fast enough switching.

## Scope

The reset, all-one calibration tracer, translation dependence and amplitude coverage are information. A model trained on arbitrary passive records may have none of them. [Inverse ODE identification via conjugation](https://www.aimsciences.org/article/doi/10.3934/jcd.2020008) and [sampling through Koopman operators](https://arxiv.org/abs/2204.14021) address related identification problems. This calculation uses two response curves of **averages**, reconstructs the missing terminal state, and bounds future tracer error. No claim of priority.
