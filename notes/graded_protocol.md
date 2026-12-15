# Numerical checks of the three resolution regimes

14 December 2026 UTC. Follow-up after [the proof](graded_pulses.md) and [uniform-grid results](sweeps.md#what-two-measurements-per-drive-can-identify). A first calculation with 201 uniformly spaced residuals on four laws found endpoint and mean errors falling about eightfold per doubling on the nonlinear fields. A ten-test CPU suite already checked the linear plant, held inputs and agreement of the inverse time and area calculation with adaptive quadrature. The runs here test behavior at different residuals, fast switching, noise, deliberately rough curvature and the lower examples. They are deterministic numerical checks.

## Recovery

Use $M=2,4,8,16,32,64$ panels on each half, $4M+1$ probes, quadratic interpolation for both $F$ and $q$, with panel boundaries $(i/M)^{3/2}$ or $i/M$. Each panel includes its arithmetic midpoint. The first is the proposed grid. The second changes only placement of measurements. Use all [previous fields](two_pulse_protocol.md) and one added field
$$
 g(r)=3.5r+.4r^2\sin(2\log|r|),\qquad g(0)=0.
$$
Its derivative at zero is 3.5. Elsewhere the first derivative differs from 3.5 by at most $0.8\sqrt 2$ on $[-1,1]$, and the second derivative has magnitude at most $0.8\sqrt{10}$. The derivative is Lipschitz across zero. Rapid changes of curvature near zero make this a test of **where** pulses are placed. Use known $c=.6$ and $h=1/8$ for all plants.

Measure sup errors on the union of 16,385 equally spaced residuals and 2,049 logarithmically spaced magnitudes from $10^{-7}$ to one, with both signs. Record the field, endpoint and mean errors on this grid. Check durations $1/8,1/32,1$ by an independent adaptive solver. These are sampled maxima. The [implementation](../graded/__init__.py) integrates $h\hat F'/\hat q$ and $hr\hat F'/\hat q$ panel by panel with order-16 Gauss–Legendre quadrature, removing the known logarithmic term at the origin before quadrature. Use Newton inversion on the known panel, in logarithmic coordinates on the first. Compare order 32 on a subset. Retain any failures.

Use the same [32 drive schedules per rate](../scripts/pulse_scores.py) for 8, 16, 32, 64 and 128 commands per time unit over three time units. Compare the speed, signed flux, exact conditional fair-sign RMSE and uniform sign witness. Match the two-pulse test's four original saved plants to the actual stored arrays. For the added field solve the trajectories independently. Test the 8-rate schedules again after splitting each into 16 identical pieces.

Repeat conditional RMS at rate 64 with pulse errors $10^{-7}$, $10^{-5}$ and $10^{-3}$, using the previous bounded alternating perturbation and 12 independent draws per level. Use $M=32,8,2$ respectively, fixed before checking noisy behavior, a deliberately conservative count of panels. Compare both layouts. Keep all results. No statistical selection. Use one low-priority CPU thread and up to 5 GiB.

## Distinguishing the lower examples

Re-use the [hidden bands](band_check.md) at 9, 17, 33, 65 and 129 calibration amplitudes. Start each positive leg a sixteenth of a band width above center, adjust the corresponding negative leg, and recompute the exact period condition. Use $J=1,2,4,8,16,32,64,128,256,512,1024$ periods per unit volume, plus $\lceil 1/\ell^2\rceil$. At the first three widths also use $\lceil 16/\ell^2\rceil$ and $\lceil 128/\ell^2\rceil$ to probe saturation. Keep each distinct count once. Independently check the single-command duration-two construction on all five pairs. Report both sign criteria, full schedules, volume transfer checks and the ratio to the rate expression evaluated with the *band width* as the small parameter. This tests scaling in an explicit instance and does not estimate the worst possible constants. Use one low-priority CPU thread and up to 3 GiB.
