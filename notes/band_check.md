# Numerical stress test of the lower construction

14 December 2026 UTC. Deterministic illustration of the [hidden-band argument](pulse_limit.md). The proof works for adaptive queries. This concrete calculation uses equally spaced amplitudes only. The comparison between two candidate plants is an information limit, independent of the choice of learner.

Use $h=1/8$, $c=.6$, $\alpha=1/8$. Let the number of calibration pairs be $2k+1$ for $k=4,8,16,32,64$. Put the band in the middle half of the largest gap among linear residual endpoints inside $[1/4,3/8]$. Require exactly equal two-pulse arrays in binary64. For uniform prediction grids choose $J$ equal to the ceiling of $8/\ell$, $32/\ell$ or $1/\ell^2$. Solve
$$
 Js(2+c r_*(1-e^{-2s}))=1.
$$
This is the one-volume constraint because the linear actuator completes a period at its initial state, so its integrated state equals its integrated drive. Use $8J$ full periods. Check the exact conditional sign RMSE and the uniform sign witness against the actual two tracer operators. Score all intervals, including the empty start. Retain both complete histories. For a separate measurement-precision diagnostic center the band at $5/16$ with lengths $2^{-4}$ through $2^{-9}$ and compare both pulse readings at 65,537 uniformly spaced amplitudes. That grid gives a sampled difference and cannot certify the continuum maximum.

For implementation set $x=2(r-r_*)/\ell$, $W=(1-x^2)_+$, $J_0=xW^4$ and $J_1=xJ_0+W^5/10$. These vanish outside the band and their derivatives in $x$ equal $\psi$ and $x\psi$ respectively. The changes to the two primitives of $1/g$ and $r/g$ are $-\alpha\ell^3J_0/2$ and $-\alpha\ell^3(r_*J_0+\ell J_1/2)/2$. Solve the small correction to the exponential flow by fixed-point iteration. Check against an independent adaptive integrator in the band. Compute the sparse tracer operator by merging source and outgoing material boundaries. Compare it with the dense formula on small paths. Use one low-priority CPU thread and 2 GiB or less of stored results. No GPU is needed.
