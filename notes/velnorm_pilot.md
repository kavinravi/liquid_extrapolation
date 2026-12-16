# Which restriction prevents the velocity head from failing?

16 December 2026 UTC. Companion to the [three-curve pilot](curves_pilot.md) with the same draw 61092. [Interventions](../velnorm/__init__.py) · [Tests](../tests/test_velnorm.py) · [Configuration](../configs/velnorm_pilot.json)

The original 126 cases gave 113 successful fits and 13 failures at the batch shape probe even in double precision. All 13 were at Strong. Among the 12 Strong Series hybrids all nine with recurrent sublayers failed that probe. The three with SwiGLU also had poor descriptive RMSE, with zero short passes. By contrast the small Cross7 model transferred to length 16 with RMSE .77, .64 and .62 on Circle, Ripple and Loops.

Keep **all** the data, optimizer, time limit per fit, weight initialization, output dimensions and parameters of Series. Change three factors in a full factorial comparison on all six tasks and all four cells. Repeat no existing cell of the design. The four original Series architectures supply the unchanged cases.

* **Cross** zeroes the terms in either velocity that depend on that coordinate itself. The constant terms are retained. This gives the correct coupling pattern without specifying which coordinate each command moves. The computed dense rows have the original size. The masked outputs receive no gradient.
* **Slow** divides the emitted coefficients by eight before use, reducing the effective scale of the last layer while keeping the optimizer fixed.
* **Cap** rescales each individual coefficient tensor, after any masking and division, to keep both its root mean squared field norm and its root mean squared spatial derivative norm at most one. The conditional matrix can still change with the command history.

For a fixed history and position in the word write the two-by-five velocity matrix as
$$
 B(z)=B_0+\sum_{i=1}^2\sum_{h=1}^7\frac{C_{ih}\cos(hz_i)+S_{ih}\sin(hz_i)}{h}.
$$
The squared Frobenius norms of the value and derivative, averaged over uniform positions, are exactly
$$
 a=\|B_0\|^2+\tfrac12\sum_{ih}(\|C_{ih}\|^2+\|S_{ih}\|^2)/h^2,\qquad
 d=\tfrac12\sum_{ih}(\|C_{ih}\|^2+\|S_{ih}\|^2).
$$
Cap divides the whole tensor by $\sqrt{\max(1,a,d)}$. Both moments are exactly one for the true field. This is a radial normalization. It can leave a large pointwise derivative. The tests check both integrals by exact trigonometric quadrature with automatic differentiation and verify that the unchanged version agrees with the original network.

Apply the original short gates and record the numerical failures separately. Count all failures as rejected, preserve the weights and use any supplementary scores for diagnosis alone. No inference from the pilot. Preflight all 168 new combinations. The parent took about 90 s with two workers. Allow two low-priority single-thread CPU workers at most ten minutes each and up to ten minutes for checks and replay, 1 GiB privately. No GPU.
