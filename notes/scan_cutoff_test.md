# Checking the number of passes needed to predict a rotation

15 December 2026 UTC. Test the analytical [scan transition](scan_cutoff.md). Use $n=6\times 2^j+1$ for $j=1,\ldots,9$, from 13 to 3,073 commands. Use the prescribed fixed angles, $b=1$, and $\lambda=0,1/2,1$. No fitting. The only non-nominal return is the first, with cosine $\phi^{-n/3}$.

For each setting run every depth from one pass through $n$ and save all terminal angles relative to the nominal sum, magnitudes and sensor readings. Also save the full nonlinear trajectory. Use variables measured relative to the exactly known nominal phases, propagate power differences from one, and keep small deviations from right angles explicitly. Use extended precision with at least 63 mantissa bits and minimum binary exponent at most −4096. Independent checks use direct complex rotations with arbitrary precision, carrying enough decimal digits to resolve the final phase after amplification. Compare all reference endpoints and selected complete iterations on the shorter words. Test the finite coefficients by exact integer path counts independently of the physical evolution.

Compute all of the following quantities.

* Absolute error against the nonlinear signal at 2, 4 and 8 passes, and at the two-scan prediction using nominal propagation with additive angle corrections. Report the first depth after which the signal error remains below .01. Compare to the exactness guarantee of one pass per run.
* The ratio of the angular perturbation at each pass to the true terminal perturbation. Report the largest discrepancy from the normal CDF across all passes and from the exact finite path weights. Retain every point of both predicted curves. Check the approach to the predicted limiting angle and the location of the 50% crossing.
* Treat the iterative and two-scan predictions as numerical approximations to a specified nonlinear map. The comparison assumes the exact model coefficient. No prediction given a training sample or computational speedup is inferred.

Allow one low-priority CPU thread, CUDA hidden, up to 80 minutes, and 2 GiB of private output. Emit the complete terminal curve and summaries publicly with the study, and verify the simulation before using the table.
