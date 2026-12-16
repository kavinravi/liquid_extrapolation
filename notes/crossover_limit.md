# How well can any fixed linear action score do?

16 December 2026 UTC · [Frozen experiment](crossover_transfer.md) · [Calculation](../scripts/crossover_limit.py) · [Independent checks](../tests/test_crossover_limit.py)

This diagnostic was developed after an exploration of the [early-only training problem](early_transfer.md), before opening either frozen cohort. It gives a numerical interval for the minimum integrated decision error on each conditional set of device draws. It adds no significance tests.

The frozen encoder receives the control paths. Given a horizon, taking the difference of the two predicted outputs gives a scalar $w^\top x$, where $x$ contains the two calibration readings. Neither the encoder's depth nor its nonlinear recurrence changes this linear dependence on $x$. Allow an oracle to choose *any* fixed two-vector $w$ after seeing the noiseless test distribution. The oracle gets a separate choice for each training draw, horizon and panel, including a pooled choice shared across the four laws. It may not observe the hidden type or parameters of the particular item to choose its score. A free additive bias is outside the class.

For unit direction $v=(\cos\theta,\sin\theta)$ and $z$ the two noise-free observations multiplied by the target sign and divided by noise standard deviation, the conditional probability of a wrong action is $\Phi(-v^\top z)$. The opposite assignment negates both the readings and target, leaving $z$ unchanged. Nonzero positive rescaling of the score does not affect the decision. The zero vector costs .5, also the average of errors for any two opposite directions.

Write $q=v^\top z$. With $\phi$ the standard normal density, the second derivative of the conditional loss is

$$
 q\phi(q)(1+(q')^2).
$$

Its absolute value is at most $(1+\|z\|^2)/\sqrt{2\pi e}$ by maximizing $|q|\phi(q)$ and using the unit norm of the derivative of $v$. Let $M$ be the mean of these bounds. Evaluate the mean loss on 2,048 equally spaced angles, using the complement for the opposite direction. If the lowest grid value is $u$ and the grid spacing is $h$, then

$$
 \max(0,u-Mh^2/8)\ \le\ \min_\theta\mathrm{error}(\theta)\ \le\ u.
$$

Indeed the line joining neighboring grid values is at least $u$, and its maximum absolute interpolation error on that interval is at most $Mh^2/8$. The endpoints and curvature bound are evaluated in double precision. This controls angular discretization, with ordinary floating point roundoff still possible. On Transport the exact Long value is .5 since the two orders have identical observations. On this construction the Long, Far and Split signs are identical.

Report all 32 draws on the four individual laws and the pooled panel. Check every two-reading prediction against the lower endpoint on its own draw. Include initialized encoders and nonneural linear controls. The resulting gaps include the angular uncertainty. A small gap to the lower endpoint limits the room for a better linear readout. The [early training test](early_transfer.md) instead measures empirical error on a finite sample of *noisy* observations, for which the optimum over linear rules can be calculated exactly.
