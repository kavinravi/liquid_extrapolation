# How similar must the sensor mixtures be?

16 December 2026 UTC · [Parent experiment and assumptions](wiring.md) · [Input matrices](../results/sweeps/wiring_grams.npz)

This is a **secondary calculation** prompted by two observed results. The two-stage Transformer passed the common wiring test against both the blind floor and the 180 filters, on all four systems in all 32 draws. If the orientation varied freely by program, the two-stage model lost that guarantee. The calculation below locates the boundary on these data. No new training, samples, tests of significance or independent confirmation.

Allow the sensor weight direction on each program to deviate by at most $h$ degrees from one common axis, keeping the same weights in both hidden settings. Signs can be reversed together because every loss is quadratic. The common axis can be either unknown and adversarial, or the known difference direction $-45°$. The gain for each pair can independently be between one and $G$, where $G$ is one or two. Use the same model and normalized margins as the original test. For the two-stage graft compare the blind floor, one quarter signal power, the 180 filters, the known-prior reference and all nine other learned encoders. Compute the largest tolerance up to 90 degrees for each draw. At zero report failures explicitly. If the optimal margin at 90 is strictly positive, report success on the full circle. Otherwise bracket the first zero by bisection to within .001 degree. The smallest safe radius over draws protects **all 32 panels**, which is stronger than a positive mean margin. Distinguish a change in angle from a change in the relative gains of the devices.

## Exact minimization for each proposed tolerance

Let $D_j$ be the reference minus model squared-error matrix for program $j$, divided by the fixed scale from the parent experiment. For the doubled angle $x=2\theta$ (in radians) and a unit direction, the improvement is
$$
q_j(x)=a_j-b_j\cos(x-m_j),\qquad
a_j=(D_{11}+D_{22})/2,\quad b_j=\mathrm{hypot}((D_{11}-D_{22})/2,D_{12}).
$$
Take $m_j$ to be the polar angle of $((D_{22}-D_{11})/2,-D_{12})$. Any angle works for an isotropic matrix. Let $r=2h$ in radians. If $x$ denotes the doubled central angle and $d$ the shortest circular distance from $x$ to $m_j$, the least possible contribution at unit gain is $a_j-b_j\cos(\max(0,d-r))$. Choose gain $G$ precisely on negative contributions. The problem reduces to averaging these functions and minimizing over one circle. The value is continuous and nonincreasing as the radius grows. At zero, with unknown center and $G=1$, it equals Common. At 90 degrees it equals Variable or Double.

For unknown center, partition each term into a flat arc $[m_j-r,m_j+r]$ and two side arcs meeting at $m_j+\pi$ modulo $2\pi$. On the right side the cosine is centered at $m_j+r$, and on the left at $m_j-r$. Split each side by sign if needed. The negative part extends to distance $\min(\pi,r+\arccos(\mathrm{clip}(a_j/b_j,-1,1)))$ when $b_j>0$. For $b_j=0$ use the sign of $a_j$. On every resulting arc the contribution is a constant plus a cosine and sine of $x$. Sort all boundary changes, maintain the three sums and check both the boundaries and any interior minimum of the sum. This takes $O(n\log n)$ operations per radius for $n$ programs. Verify the minimizing angle by evaluating all the original terms there. Use direct evaluation at $x=-\pi/2$ for the differential instrument.

The calculation is exact in real arithmetic up to the stated bisection tolerance. Store the actual float64 margins at the bracket endpoints and check them against the original tests and a separate direct computation. No assertion about unrecorded devices, physically likely weights or all floating-point implementations follows.

## How much variation retained the advantage?

[Every computed bracket](../results/sweeps/wiring_tolerance.csv) · [Solver](../scripts/wiring_tolerance.py) · [Independent checks](../tests/test_wiring_tolerance.py)

The table reports the smallest angle of first failure across all three delayed systems and all 32 draws, rounded to two decimals. Gain is fixed at one. The comparator must lose in average squared error across the entire panel. These are computed thresholds for the recorded forecasts, separate from the effect-size tests.

| Comparator | Unknown center | Centered on subtraction |
|---|---:|---:|
| Any predictor denied the readings, via the paired lower bound | 34.29° | 72.22° |
| 180 filters | 7.30° | 16.62° |
| Timed GRU | 22.99° | 27.62° |
| Affine relaxation | 6.11° | 23.46° |
| Liquid feedback | 24.85° | 27.18° |
| Standalone liquid network | Fails at zero | 3.47° |
| Ordinary SwiGLU or ordinary GRU | Full circle | Full circle |

**Against the filters**, every evaluated panel stayed positive for any common center with up to 7° variation on each pair. Center the mixture on the difference between sensors and this grows to 16°. The latter permits relative magnitudes up to about 1.80 to 1 with opposite signs and a fixed sum of squared weights. This says nothing about any one pair by itself. On Lag draw 84228, the filters can win at 7.31° around 2.5623°, or at 16.63° around subtraction. If the gain can vary twofold, some panels fail against the filters with no angle variation at all.

As a separate check, minimize each quadratic on its permitted arc using the eigenvector and both endpoints. For an unknown central angle, the spectral gap bounds the absolute derivative of a unit-direction quadratic in radians. Minimizing over the allowed offsets preserves this Lipschitz bound, so the mean gap times half the grid spacing bounds how far the true minimum can fall below the sampled one. This independent test confirms both lower bounds and evaluates the two losing examples directly.
