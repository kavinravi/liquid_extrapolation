# What the sensor distinguishes

15 December 2026. A population calculation for the ten [late-reading tasks](readout_pilot.md) and their replication. It addresses the [local rank assumption](endpoint_sensor.md) separately from the conditioning of the fitted finite system.

## Turning a shear into a translation

Write $u$ for the constant-speed coordinate of one command and $v$ for the other coordinate. The equations are $\dot u=a\ne0,\ \dot v=b+q(u)$ where $q$ is a zero-mean trigonometric polynomial. Choose a periodic antiderivative $Q'=q/a$. In coordinates $(u,z)=(u,v-Q(u))$ the motion is a translation of velocity $(a,b)$. The reading has the form
$$
 h(u,z)=\Re\left[\alpha e^{2\pi i u}
        +e^{2\pi i z}e^{2\pi i Q(u)}(\beta+\chi e^{2\pi i u})\right].
$$
Here $\alpha,\beta,\chi$ encode the two single-coordinate modes and the mixed mode in that order. Full, Weak, Slow, Linear, Cross and Ripple all have $\alpha,\beta\ne0$. For Blind A only $\alpha$ is nonzero. For Blind B only $\beta$ is nonzero and $q$ has a nonzero first harmonic.

Assume $2b/a\notin\mathbb Z$. Temporal frequencies $ka+jb$ for $k\in\mathbb Z$ and $j\in\{-1,0,1\}$ are all distinct. These are all possible frequencies since the nonlinear coordinate change affected only the first coordinate in the Fourier series. For every start the waveform is real analytic in time. If two waveforms or their directional derivatives agree on any open interval, they agree for all real times. Their individual Fourier coefficients then agree. Indeed one can time average against each frequency on longer intervals, since the spatial series and its first derivatives converge absolutely.

* With $\alpha,\beta\ne0$, the Fourier support includes $(1,0)$ and at least one $(k,1)$. Recovery of those complex phases determines the start modulo the integer lattice. A direction annihilating both is zero. Thus the gradient of the reading over any open time interval spans both directions at every start.
* For Blind B, equality at two starts implies $z+Q(u+a r)-z'-Q(u'+a r)$ is a constant integer for every $r$, by equality of all the $j=1$ coefficients. Its derivative in $r$ forces $q$ to have period $u-u'$, which is an integer by its nonzero first harmonic. This recovers both coordinates on the torus. A direction $(l,m)$ invisible to every time must have $m+l Q'(u+a r)=0$ for every $r$, hence $l=m=0$.
* For Blind A the waveform does not depend on $v$ at all. In particular the sign or magnitude of its speed in that coordinate cannot be learned, even from arbitrarily many noiseless data at arbitrary times. B by itself contains no information on the speed of A. A then B can use that speed.

For either positive case take any nonempty open late interval. At each start choose two times giving rank two. The same pair works with a positive lower bound on a neighborhood of that start. A finite subcover supplies finitely many times, then narrow smooth averages retain uniform rank by continuity. This proves existence of weights in (1) of the [sensor bound](endpoint_sensor.md). The same weights can be taken for any finite set of systems by concatenation. A particular numerical choice of eight polynomial weights need not satisfy the bound. The proof is about exact continuum responses. Stored labels and inputs have finite precision.

## Exact check on frequencies

For the six families above with nonzero $\alpha,\beta$ this argument requires neither irrational frequencies nor a dense orbit. For each of 25 draws (50991 and 51101 through 51124), ten tasks and two commands, convert the binary64 drift coefficients individually to rational numbers, take their ratio in the indicated order and compute $|b/a-\operatorname{round}(2b/a)/2|$. The minimum of 500 distances is .0041367871 on A of draw 51116, with tied systems sharing the same absolute speeds. See [executable checks](../tests/test_readout_rank.py). This distance alone does not bound the conditioning. For example in Weak and Full A the gradient in the second direction has magnitude at most $2\pi\rho$. For fixed speeds, phases and weights supporting rank at $\rho=1$, scaling that column by $\rho\le1$ also gives a lower bound proportional to $\rho$. This motivates a controlled degradation in the presence of measurement noise.
