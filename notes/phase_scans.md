# Depth needed by successive estimates of angular velocity

14 December 2026 UTC. The [matched-coefficient comparison](phase_identify.md) saw a two-scan model solve a single release, then lose phase after a second displacement. Is two the right depth?

Let $z_0=0$ and let each control rotate the state about a real center $c_i$ by angle $t_i f(|z_{i-1}-c_i|^2)$ for strictly positive, injective $f$. A run is a maximal stretch with exactly the same center. Durations within it can vary. Write $z^*_i$ for the exact response. Define the zeroth path to be identically zero and for $k\ge1$ use
$$
z^{k}_0=0,\qquad a_i^k=\exp\big(\mathrm i t_i f(|z^{k-1}_{i-1}-c_i|^2)\big),
\qquad z^k_i=a_i^k z^k_{i-1}+(1-a_i^k)c_i,
$$
where $\mathrm i=\sqrt{-1}$. With the previous path given, this is a prefix scan of affine maps. It is also a Picard-style iteration in the phase coefficients.

**Exact for the first $k$ runs.** Every stage preserves the radius of its own state about a held center, so the coefficient's *angular speed* is constant through the run, even if the preceding path is wrong. This includes the zeroth path. Merging every run to one token changes no endpoint. On these merged tokens the first stage gets the first token right. If stage $k-1$ is correct through token $k-1$, stage $k$ gets the correct angular velocities through token $k$. This proves the result by induction. It is independent of the value of $f$ away from the observed energies.

**Sharp for this iteration.** Suppose the first center is nonzero, adjacent centers differ and the durations have a joint density on a positive box. For almost every choice of durations stage $k$ has a wrong terminal *position* on run $k+1$. Work with merged tokens. At the first run the zeroth position differs from the true one except for a discrete set of hold lengths. On run $k+1$ the radius squared supplied by stage $k-1$ differs from the true one by exactly
$$
2(c_k-c_{k+1})\,\mathrm{Re}(z^{k-1}_k-z^*_k).
$$
Indeed, the two states were equidistant from $c_k$. At $k=1$ this is because the initial state is zero and remains zero on the zeroth path. Later it follows from agreement at the **start** of run $k$ and preservation of radius by both rotations. Expand the squares after changing center. By induction and injectivity, the two new rates differ almost surely. Exact states at the end of each run lie off the real axis almost surely by the rotation formula and the density of durations, so the new radius is nonzero. Stage $k$ and the truth start run $k+1$ from the same state. Their two real rotations at unequal positive rates are distinct analytic functions of the last duration. They agree only on a null set. Applying Fubini gives the claim.

If the final duration is instead extended uniformly from zero to $T$ with any such prefix fixed, the limiting mean square gap at that first wrong run is the squared radius $|z^*_k-c_{k+1}|^2$. The two rotating terms each contribute half the squared radius and the mixed product has a vanishing average. Even a small nonzero frequency gap causes complete loss of correlation for long enough queries. The next pass removes this error altogether with exact coefficients. Finite parameter error can remain.

This is a depth threshold for one specified algorithm. It gives no lower bound on the number of scans for unrestricted architectures. It counts passes through the input. It does not count serial work inside a pass as free.


## Numerical test fixed before running

Take the two nonconstant circular rates estimated in the [pilot reference](../results/sweeps/phase_identify/scores.csv). Reproduce both release and change on the same inputs and evaluate 1–4 passes. On separate test inputs generate 128 new histories each for 2, 3, 4, 6, 8, 12 and 16 runs. Alternate a displaced command and center zero, starting on a displaced command. Use a uniformly signed displacement of magnitude .25 to .55, duration uniform on [.5,1] on every prefix run and [32,64] on the last run. Evaluate all stages through the exact depth in binary64. Test the rate identity and the first unsupported position. Check invariance when each run is split into four. Compare every result to sequential use of the **same** coefficients, and separately score against the true law. Record every stage and state, and report any error amplification at many switches. The extension targets mechanics and has no seed-level inference. Allow 10 CPU minutes, one thread, and half a GiB.
