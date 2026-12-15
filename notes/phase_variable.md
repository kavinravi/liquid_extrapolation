# Testing the phase correction when every duration changes

15 December 2026 UTC. The [two-scan construction](phase_correct.md) has passed algebra checks against a scalar complex implementation, differentiation of the rate inputs and an order check with constant coefficients at length nine. A separate high-precision study on an alternating string with a single shortened pulse confirmed the predicted transition in pass count of the ordinary iteration. This check asks whether two scans are still useful with arbitrary time-varying coefficients and all pulses changed. No learned weights or adaptation here.

Use 16 independent blocks with seeds 21001 through 21016. In each block generate 16 examples per configuration. Each coefficient triple is uniform on $[-.75,.75]^3$ independently at each step. Each return has cosine uniform on $[.2e,e]$ for the given scale $e$. Provide the duration in quarter turns in binary64 and treat the represented number as the actual command. Set the sensor at the end of each step.

1. Fixed length 8. Draw arbitrary uniform initial angles on the circle and independent fair bits. Use $e=2^{-j}$ for $j=3,\ldots,9$. Match all underlying draws across scales. Compare endpoint forecasts as well as gradients of the last position with respect to all the supplied triples. Use the nonlinear sequential PyTorch recurrence as the gradient reference. Measure the order over the two smallest scales. Verify a subset by independent finite differences.
2. Growing length $n=13,19,\ldots,61$. Use $e=\phi^{-n/3}$ to probe the same horizon as the earlier one-pulse test. Use both alternating bits with a random starting bit and independent equi-probable bits with the same starting bit. Use the same coefficients, angles and durations on both words. Here choose both angles independently and uniformly on multiples of $\pi/4$ modulo a turn. This makes the nominal angle products exact through length 61 in double precision with the phases in quarter turns. Reduce angles before taking trigonometric functions. Evaluate the reference at 80 or more decimal digits using complex rotations and the actual supplied binary64 angles, times and coefficients. Compare a subset at higher precision.

For each condition report terminal RMS deviations from the full feedback model, individual errors and the standard error of block MSE. Save all input sequences, coefficients, per-token forecasts, reference signals, phase trajectories from the correction, and gradient arrays where computed. Compare these five predictions.

* Nominal phases alone.
* Two iterations using the preceding estimate of the complex spectator as in [the earlier scan](interference_passes.md), with a nominal phase initialization reduced modulo one turn.
* The phase scan retaining only the first auxiliary term and quadratic phase change. Set the second term $c$ to zero by supplying $(-1/2,0,0)$.
* The cubic method with zero learned coefficients. It keeps the known speed factor from the held coordinate.
* The full cubic phase correction with all supplied coefficients.

The test concerns accuracy in a shrinking time interval around a full return and distinguishes derivative quality from predictive accuracy. A [different study](phase_correct.md) can examine the behavior of fitted controllers at fixed timing shifts. Allow 80 minutes on one low-priority CPU thread with CUDA hidden and 3 GiB private data.
