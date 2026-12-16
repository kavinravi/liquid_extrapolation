# Extrapolation on freshly drawn observation functions

15 December 2026 UTC. The [six signed systems](signed_replication.md) gave a mean of .1922 terminal RMSE on Weak with the original scalar parameterization and .0465 when written at the geometric midpoint. The simple sign likelihood fit averaged about .0154. These development results motivate testing whether the reference effect survives different laws, a different representation of the score and a parameterization that holds the evidence energy fixed when changing the power.

## Generating new systems

One independently drawn system per seed. The scalar labels, seven inputs, training durations, lengths, uneven spacings, ID gate, primary endpoint, optimization and splits are as in the [signed pilot](signed_pilot.md). Each test at another duration uses the actual continuous power. Use $h_0=1/16$ and $G=1.5$. Let $P_3(v)=(5v^3-3v)/2$ and
$$
 \tilde\psi(u,v)=
 \sin(\pi b v)\cos(\pi a u+c v^2+d)
    + e v+f uP_3(v).
$$
Use $\psi=\tilde\psi/\|\tilde\psi\|_2$ normalized under uniform independent coordinates using order-64 tensor Gauss–Legendre weights. The response is odd in $v$. It almost surely lies outside the 36-dimensional polynomial basis. Check the normalization independently at order 96. The rate, power and all sensor parameters are independent. In code order draw eight uniform variates from NumPy default_rng([36000,seed]). The parameters in order are $a\in[.45,1.4]$, $b\in[.5,1.5]$, $c\in[-1.5,1.5]$, $d\in[-\pi,\pi]$, $e,f\in[-.5,.5]$, $\log\kappa\in[\log .4,\log 4]$ and $p\in[.44,.56]$, using uniform interpolation. Use default_rng([36017,seed,split index]) for observations. Retain all uniforms and regeneration checks. No model sees these parameters. A seed identifies one set of functions, one training bank, a shared collection of evaluation examples and the common initialization seed for each compatible group of models. All arms are retrained for each draw. This tests a method across systems. It does not test zero-shot parameter transfer.

## Alternatives

Keep four early Transformer arms (SwiGLU, GRU, liquid and Feedback) and late Feedback, GRU and liquid. Use the same [score and scalar recurrence](signed_pilot.md#architecture) and the reference choices from the [anchor experiment](signed_replication.md). Besides the original lower duration, midpoint, upper duration, fixed power, linear and learned strength, and faster midpoint, test two further choices.

* **Two thirds.** At $p=.5$, two equal pools at $h_0,2h_0$ put two thirds of the squared evidence at the longer spacing for a fixed score. Use $\beta=2/3$.
* **RMS.** Multiply the score at $h_0$ by $\sqrt{3/(1+2^{2\widehat p})}$. The sum of squared increments at the two training spacings for the same coordinates is then independent of $\widehat p$. Thus the two-component vector of increments is orthogonal to its derivative in $\widehat p$. At initialization this has the same value and first derivative as Two thirds. Compare also RMS with linear memory, learned strength and fourfold coefficient multiplier. Equal squared evidence does not imply equal gradients under the sign loss.

To test dependence on the sensor representation, give five scalar models an MLP score $[F(u,v)-F(u,-v)]/2$. Use two hidden layers at width 32 with SiLU activations, a bias-free output and inputs multiplied by 3. Compare lower, midpoint, fixed and RMS at true strength and linear memory at the midpoint. Preserve identical initial functions across references within each representation. Every scalar arm learns the rate and all unfixed parameters by the same sign loss. The true strength is an architectural prior.

## Development test

First use seed 35999, excluded from all subsequent data, with 128 evaluation histories per grid and the full training budget of 768 updates of 32 records each. Check all adapters before training, equality of initial functions and the RMS identity, the posterior against path enumeration and independence across draws. Allow eight minutes each for fitting and audit with one low-priority CPU thread and GPUs disabled. Retain any failures. Define subsequent comparisons before data collection on other seeds.
