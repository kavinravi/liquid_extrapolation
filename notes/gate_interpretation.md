# What the time change isolates

The [gate experiment](time_gates.md) asks an identification question. Can a direct elapsed-time multiplier explain an apparent advantage of a liquid sublayer if we leave the GRU proposal, reset, parameter count, initialization and training schedule alone? This is a controlled use of established mathematics. No priority claim for the gating formula.

## The scalar constraint

Freeze the proposal $n$ and the GRU retention logit $z$ for a single coordinate. Require each map to move toward $n$ with retention $r(t)$ in $[0,1]$. At time zero let it leave the state unchanged, and for one time unit let it match PyTorch GRU with retention $q=\sigma(z)$ in $(0,1)$. Composing two steps yields

$$
H_t(h)=n+r(t)(h-n),\quad H_s(H_t(h))=n+r(s)r(t)(h-n).
$$

Exact composition for every starting state is equivalent to $r(t+s)=r(t)r(s)$. This makes $r$ nonincreasing because the factors are bounded by one. For any positive integer $m$, $r(1/m)^m=q$ implies $r(1/m)=q^{1/m}$. Products give $r(t)=q^t$ on nonnegative rationals. Monotonicity extends the result to all nonnegative reals by sandwiching each time between rational approximations. Thus the only such proposal weight is

$$
g(t)=1-\exp[-t\,\mathrm{softplus}(-z)].
$$

No assertion about a general semigroup of attention models follows. Under a new token the proposal can change through the predicted observation, position-dependent attention, the token's own duration and every GRU gate. Even for a constant command, a different state makes the gate a different scalar. With actual second-step pair $(r_2,n_2)$, compare the refined endpoint to frozen pair $(r_*,n_*)$ evaluated for the **same second duration**, starting from the same intermediate $h_1$. Subtraction gives the exact coordinatewise error

$$
(r_2-r_*)(h_1-n_*) + (1-r_2)(n_2-n_*).
$$

An update law can eliminate the fixed-coefficient error while leaving both drift terms large. With separate duration-dependent inputs at the coarse and fine steps there is also drift on the first substep. Compare endpoint accuracy and actual order sensitivity alongside any frozen-gate analysis.

## Relationship to prior work

- [Tallec and Ollivier, ICLR 2018, section 2](https://arxiv.org/pdf/1804.11188) connect time reparameterization to a learned interpolation gate and discuss the approximation introduced by discretization. Here duration is supplied and all compared GRUs agree at the reference duration.
- [De Brouwer et al., NeurIPS 2019, equations 2–3](https://papers.neurips.cc/paper/8957-gru-ode-bayes-continuous-modeling-of-sporadically-observed-time-series.pdf) use the GRU difference to define a continuous vector field with coefficient $1-q$. Its single explicit Euler step under this convention gives the linear rule. Our experiment has no observation-update network. The exponential rule instead selects the rate $-\log q$ so that the exact frozen solution agrees with the discrete gate at one time unit.
- [Gu and Dao, Mamba, theorem 1 and appendix C](https://arxiv.org/pdf/2312.00752) derive the exact correspondence between a scalar zero-order-hold state-space update with a softplus time step and a sigmoid gate. The logit and proposal in our GRU can depend on the previous hidden state. This prevents direct application of the usual input-only affine parallel scan.
- [A 2026 survey of retention laws, equation 27](https://www.mdpi.com/1424-8220/26/15/4868) includes a general inverse-power family. The odds comparator has retention $1/(1+t e^{-z})$, an instance with exponent one. In this repository *power* refers to raising a learned **retention** to the duration, which is exponential decay in time.
