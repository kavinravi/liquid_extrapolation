# Why a perfect swap can hide the state dependence of a flow

15 December 2026 UTC. In [the six-coordinate example](shears.md) a two-angle scan predicts the position for every full rotation. Here we change the precision question. Does observing every binary composition at the intended times identify how the flow depends on its state between those times?

The answer for this family is no, even if every boundary state is measured exactly. Small timing changes make a hidden coefficient identifiable at a quantifiable cost. With only position labels, reading halfway through a return can reduce that cost by a factor proportional to the inverse **square** of the training timing variation.

## A family invisible to nominal histories

Use zero phase offsets and keep the two preparation rotations and all transfer steps unchanged. For integer $d\ge1$ and $\lambda\in[0,1]$, define
$$
 G_\lambda(P)=1+\lambda(P-1)^d,\qquad P=|y|^2 .
$$
During the return hold, replace $y$ by $G_\lambda(P)y$ and the conjugated entry accordingly. The norm still stays fixed. At nominal durations $\pi/2$ all letters begin with $|z|=|v|=1,\ w=0$. Thus **all** choices of $d,\lambda$ agree at every instant of every nominal trajectory, including any subdivisions and intermediate measurements. The full-swap parallel algorithm sees no difference.

For a different return duration $t$, write $a=|y|$, $\xi=y/a$, $C=\cos(t a G_\lambda(a^2))$, $S=\sin(t a G_\lambda(a^2))$. One full transfer followed by that return sends the old pair to
$$
 x'=-Cw+S\xi x,\qquad
 w'=Cx+S\bar\xi w,
$$
keeping $y$ fixed. The continuous limit applies at $a=0$.

## Identifying the hidden coefficient from small timing changes

Fix $d$ and a maximum of $J\ge2$ letters, independent of the experiment size. For $0<\varepsilon\le1/2$ allow return durations in $[\arccos\varepsilon,\pi/2]$ during training. One label per reset is $\operatorname{Re}(zv)$ plus independent zero-mean Gaussian noise with standard deviation $\sigma>0$. Allow arbitrary preparation angles and adaptive design. The endpoint design observes at the end of any letter. In the second design a measurement at any interior time of the current return is also allowed, leaving the scheduled interval unchanged. No quadrature state, auxiliary variable or future control is provided as a label.

Use a fixed extrapolation target at angles zero, word 01, first return $\arccos(1/2)$ and second return $\pi/2$. For $N$ labels, sufficiently small $\varepsilon$ and fixed $d,J$, the minimax squared error at that target has order
$$
\begin{array}{c|c}
 \text{Allowed timing of the measurement} & \text{Risk}\\ \hline
 \text{End} & \min(1,\sigma^2/(N\varepsilon^{4d+2}))\\
 \text{Including the interior} & \min(1,\sigma^2/(N\varepsilon^{4d}))
\end{array}
$$
The same orders hold for estimating $\lambda$ itself. All rate constants may depend on $d,J$. At $\varepsilon=0$ even interior measurements never identify the coefficient. The risk stays positive for that test.

### Proof of the achievable rates

Start at $z=v=1$. Use word 01 with first return $\arccos\varepsilon$. After that letter $z=r=\sqrt{1-\varepsilon^2}$ and $w=\varepsilon$. At time $t$ in the second return the observed signal is
$$
 H_t(\varepsilon,\lambda)=r(\sin\theta-\varepsilon\cos\theta),\quad
 \theta=tr[1+\lambda(-\varepsilon^2)^d].
$$
Thus
$$
 \partial_\lambda H_t=tr^2(-\varepsilon^2)^d(\cos\theta+\varepsilon\sin\theta).
$$
At $t=\pi/2$, the bracket has order $\varepsilon$ uniformly. For $d$ odd, $\theta$ approaches $\pi/2$ from below. For even $d\ge2$, $r(1+\varepsilon^4)\le1$ on the range, since $r\le1-\varepsilon^2/2$. In either case $\cos\theta=O(\varepsilon^2)$ and the sine stays bounded below. At $t=\pi/4$ the bracket is bounded above and below by positive constants. At the test $\varepsilon=1/2$, the derivative at the endpoint is bounded away from zero in absolute value for each fixed $d$.

Average $N$ independent replicates of this one scalar, clamp the result to the possible signal interval and invert the monotone function. The inverse Lipschitz bound and the variance of the mean give the two rates. Projecting into $[0,1]$ bounds the error. The test response is a Lipschitz function of the estimate.

### Proof against adaptive alternatives

Uniformly for a bounded number of letters, $|w|=O(\varepsilon)$ and $|z|,|v|=1+O(\varepsilon^2)$ at boundaries. To see this, at entry to the return the argument of the sine is within $O(\varepsilon)$ of $\pi/2$, so $C=O(\varepsilon)$ and $S=1+O(\varepsilon^2)$. Substitute in the update, starting with $w=0$.

Inductively the derivatives of $z,v$ with respect to $\lambda$ are $O(\varepsilon^{2d+1})$, while that of $w$ is $O(\varepsilon^{2d})$. The initial derivatives vanish. At an update the derivatives of $a,\xi$ are $O(\varepsilon^{2d+1})$ since $a$ is bounded below. By the product rule the derivative of the angle is $O(\varepsilon^{2d})$, using $|a^2-1|=O(\varepsilon^2)$ for its explicit parameter term. Hence the derivative of $C$ is $O(\varepsilon^{2d})$ and that of $S$ is $O(\varepsilon^{2d+1})$. In $x'$ the derivative of $C$ multiplies $w$ and the derivative of $w$ multiplies $C$. These extra factors give the needed power. In $w'$ no extra power is required. This proves the induction for either letter. Consequently the observed product has derivative $O(\varepsilon^{2d+1})$ at an endpoint. Inside the return the upper bound is $O(\varepsilon^{2d})$, since $C$ need no longer be small.

For two coefficients separated by $h$ the chain rule for Gaussian likelihoods now bounds the relative entropy by $C N h^2 \varepsilon^{2p}/\sigma^2$ for $p=2d+1$ or $2d$ respectively. Each next choice is fixed conditional on the same past. Use $h$ a sufficiently small constant times $\min(1,\sigma/(\sqrt N\varepsilon^p))$. The two transcript laws have total variation bounded away from one. The test positions are separated by at least a constant times $h$, so a nearest-target test gives the claimed lower bound on squared error.

The sample complexity here comes from the geometry of the **sensor and schedule**. A learner that matches all nominal outputs can still miss the effect of an altered timing. The argument is for a fixed maximum training length. The constants need not stay small if arbitrarily long training words are allowed.
