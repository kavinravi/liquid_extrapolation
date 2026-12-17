# How many fixed rates would match one changing rate?

17 December 2026 UTC · [Computation](../scripts/rate_cone.py) · [Independent linear programs](../tests/test_rate_cone.py) · [Single rate](rate_floor.md#four-readings-at-nonuniform-times) · [Experiment](charge_pilot.md)

A long command can move a device from a slow region into a fast one. Even very many fast and slow relaxations in parallel can fail to match that change. Here is a sharp test using **four observed positions**. We allow different rates, amplitudes and an unrestricted intercept for each history. The only common constraints are that the rates stay fixed during a command and all contributions move the output in the same direction.

After a time shift and rescaling, take times $0,1,i,j$ with $1<i<j$. They need not be integers in the proof. Write $a,b,c,d$ for the four nondecreasing readings, negating a decreasing response. The comparison class is

$$
 f(t)=A-\sum_{k=1}^m B_k e^{-\lambda_k t},\qquad
 B_k\ge0,\quad\lambda_k>0.
$$

There is **no limit on $m$**. Let $L$ be the infimum of the maximum absolute error on the four samples. The following formulas are exact. No search over model sizes is needed. The infimum can always be approached with at most two channels.

## Formula

Let $u=b-a$, $v=c-b$, $w=d-c$ and set

$$
 p=(u+v)/i,\qquad q=(v+w)/(j-1),\qquad s=(u+v+w)/j.
$$

If $q<p$ and $q>0$, solve for $0<z<1$ in

$$
 \frac{z-z^j}{1-z^i}=\frac{v+w}{u+v}.
$$

Define $E=\tfrac12((u+v)(1-z)/(1-z^i)-u)$ and $R=\tfrac12((i-1)q-v)$. Then

$$
 \boxed{L=\max(0,E,R)}.
$$

One freely fitted exponential with an intercept has minimum error $|E|$. **When $E$ is positive it already matches the best possible bank.** A negative $E$ can leave room for a dramatic improvement. For example at times 0, 1, 2, 3 a curve $2-(7/8)^t-(2/7)^t$ has zero bank error and strictly positive one-rate error. The term $R$ checks whether the final slope is larger than the middle slope.

The other cases require no root.

* If $q=0$, take $L=0$.
* If $q\ge p$ and $q\le u$, take $L=((i-1)q-v)/2$.
* If $q\ge p$, $q>u$ and $p\ge s$, take $L=(p-u)/2$.
* If $q\ge p$, $q>u$ and $p<s$, take $L=\max(s-u,i(s-p))/2$.

## Proof by the geometry of three increments

For one exponential write $z=e^{-\lambda}$. Divide the three increments by the first. The result is $(1,U,W)$ with

$$
 U=\frac{z-z^i}{1-z},\qquad W=\frac{z^i-z^j}{1-z}.
$$

As $z$ increases from zero to one, $U$ increases from zero to $I=i-1$, and $W=F(U)$ is strictly convex. For integer times this follows from the separated power ranges in $U=z+\cdots+z^{i-1}$ and $W=z^i+\cdots+z^{j-1}$. For the general case put $\theta=\log z$. Let $D_0,D_1,D_2$ be the integrals of $e^{\theta t}$ over the three successive time intervals. Then $U=D_1/D_0$ and $W=D_2/D_0$. The derivative $U'$ is positive by ordering of the first two intervals. The determinant with columns $(D_k,D_k',D_k'')^\top$ equals $D_0^3(U'W''-W'U'')$. Expanding by multilinearity gives the integral of a positive weight times the Vandermonde product $(t_1-t_0)(t_2-t_0)(t_2-t_1)$ for one point in each interval. This proves strict convexity. The ratio $(U+F(U))/(1+U)$ increases strictly from zero to $(j-1)/i$, by convexity and $F(0)=0$. This proves existence and uniqueness in the root case.

With several exponentials the two ratios are averages of $(U,F(U))$ with weights proportional to $B_k(1-z_k)$. Set $K=(j-i)/(i-1)$. For $u>0$ the closed set of possible ratios is precisely

$$
 0\le v/u\le I,\qquad F(v/u)\le w/u\le K v/u .
$$

Indeed the convex curve lies below its endpoint chord. Conversely, any point in the region lies on a line segment from the origin to the curve, since $F(U)/U$ increases continuously. These two nodes suffice. The origin is a limiting instant step. The other endpoint is a straight line obtained as $\lambda\downarrow0$ with a rescaled amplitude and intercept. This use of limits explains the infimum.

### When a single clock attains the bank optimum

For the equalizing node $z$, the increments $(u+2E,v-2E,w+2E)$ are proportional to $(1,U,W)$. Thus the four fitted positions $(a-E,b+E,c-E,d+E)$ lie on a single exponential. Its errors alternate. A strictly better single exponential would need at least three intersections with it, which is impossible because the derivative of their difference has at most one zero unless the difference is constant.

Write the tangent at this point as $W=D U-H$. Here $D,H\ge0$. Every bank satisfies $D v-Hu-w\le0$ on its own increments. The observed violation is $2E(D+H+1)$ because the single exponential lies on this tangent. As a functional of the four positions the coefficients are $(H,-D-H,D+1,-1)$ with absolute sum $2(D+H+1)$. Hence no bank can reduce the maximum error below $E$ when it is positive. The exhibited fit attains it.

### When multiple clocks help

If $E\le0$ then $u>0$ and $v/u\le U<I$. Monotonicity of $(U+F(U))/(1+U)$ implies $w/u\ge F(v/u)$. It remains to check the chord. If $w\le Kv$ the answer is already feasible in the closure. Otherwise every fit incurs error at least $R=(w-Kv)/(2(1+K))$ from the linear inequality $w-Kv\le0$. Set the fitted positions to $(a-R,b-R,c+R,d-R)$. Their increments are $u,Iq,(j-i)q$. Since $q<p\le u$, the ratios lie exactly on the chord. This attains the lower bound in the limit.

### When there is no interior node

If $q=0$ a single step suffices in the limit. Otherwise take $q\ge p$. All banks are concave. Any observation below the chord of two others forces at least half the vertical deficit as maximum error, since changing each endpoint by at most $\epsilon$ changes the interpolated value by at most $\epsilon$.

* If $q\le u$, join the first two observations then continue at slope $q$ to the last one. The deficit at time $i$ is $Iq-v\ge0$. This interpolating shape at the four times is a line of slope $q$ plus a step of size $u-q$. Shift down by half the deficit.
* If $q>u$ and $p\ge s$, take the line through the first and third readings. Its excess at the second is $p-u$. Its excess at the last lies in $[0,p-u]$, using $s\le p\le q$. Shift down by $(p-u)/2$.
* Otherwise use the line connecting the first and last observations. The middle two deficits are $s-u$ and $i(s-p)$. Shift down by half the larger one.

These constructions attain the concavity lower bounds in the closure. Constant curves are also covered.


## Why the restriction matters

Each channel can start wherever a Transformer places it. Its effective signed contribution is the readout coefficient times the movement from that start to its fixed target. Those products must all be nonnegative after choosing the response direction. Arbitrary coupling or arbitrary signs escape this argument. Even a symmetric positive definite matrix $M$ gives a positive mixture for the collocated response $A-b^\top e^{-Mt} b$, by orthogonal diagonalization. Different left and right vectors can violate positivity.

A quantitative version allows a small contrary movement. If the total absolute change contributed by opposite-sign channels from the first to the last observation is $N$, center that contrary part about the midpoint of its range and absorb the midpoint into the free intercept. Removing the centered remainder costs at most $N/2$ in maximum error. Hence a signed model with error $\epsilon<L$ must have $N\ge2(L-\epsilon)$. There is no lower bound here for unrestricted signed mixtures. A nonlinear duration decoder is outside the class too. Changing each observed value by at most $\delta$ changes the infimum by at most $\delta$ by the triangle inequality.

This is a finite comparison for the [circuit experiment](charge_pilot.md). Keep its original one-rate endpoint and add a secondary, stricter comparison with this family. For each direction count a success on a qualified fit only when maximum error plus .00001 is smaller than the lower enclosure of $L$. Report both directions separately and the share of all devices on which **at least one** direction succeeds. Also report how often either direction even permits a crossing with this margin. Keep zero-floor devices in the denominator. A physical average of independent positive clocks starting at the same voltage and moving toward the same source is covered. A learned signed readout of the parallel bank is unrestricted. Evaluate both.

## Checks and precedents

The [integer calculation](../scripts/rate_cone.py) uses rational arithmetic and 48 bisections. Independent [linear programs](../tests/test_rate_cone.py) compare with 1,001 possible rates including the two limits, for 108 cases on four grids. These numerical checks bound implementation mistakes. The proof supplies the result for an unconstrained number of rates. For illustration, take times 0, 1, 4, 64 and add alternating errors $+.005,-.005,+.005,-.005$ to $1-(7/8)^t$. The best bank error is .005. Reverse the four signs and the bank infimum falls to zero while the single-rate error stays .005.

Approximation by positive exponential sums has a substantial history. See [Chebyshev Approximation to Data by Positive Sums of Exponentials](https://academic.oup.com/imajna/article-abstract/10/4/569/697718) for the data fitting problem with an unknown number of terms and [Kammler](https://epubs.siam.org/doi/10.1137/0713062) for alternating approximants of completely monotone functions on intervals. We derived the four-position calculation here to restrict a competing neural memory class. Priority for the formula has not been established.
