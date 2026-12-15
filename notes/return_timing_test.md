# Moving a label into the return interval

15 December 2026 UTC. Test the orders in [the identifiability calculation](return_timing.md) on its prescribed two-letter experiment 01. Fix the two starting angles at zero. Allow $d=1,2,3$ and $\varepsilon=2^{-j}$ for $1\le j\le14$. Use additive independent Gaussian noise with standard deviation .05 at the end or middle of the second return. The actual duration of the second return stays $\pi/2$. Each trial gets **one** scalar position.

## Two possible laws

Calculate the minimum integer number of independent labels needed for 90% accuracy when $\lambda$ is 0 or 1 with equal probability, for each of the two designs. The optimal test compares the sample mean to the midpoint. Its accuracy is $\Phi(\sqrt N|\Delta H|/(2\sigma))$. Use 180 decimal digits and report every gap and count. These counts are calculated requirements. No large training sets are materialized.

## Continuous coefficient

Draw 2,048 uniform coefficients in each of 16 blocks with seeds 18201 through 18216. Couple them across settings, and couple the standard normal errors of the sufficient statistics within each block. For each design independently take its count above divided or multiplied by powers of two with exponents $-6,-3,0,3,6$, rounding up to at least one. Simulate the exact Gaussian **sample mean** with variance $\sigma^2/N$. Store it centered at the known $\lambda=0$ response. Project it onto the allowed response interval and invert, including the sign for odd $d$. Save every fitted coefficient, the individual extrapolation errors and all inputs. Report coefficient MSE and MSE at the fixed endpoint with first return $\arccos(1/2)$, with standard errors over blocks. This checks the constructive estimator. It cannot verify the lower bound against arbitrary adaptive designs.

Test against independent integration, direct high-precision arithmetic, inverse consistency and the exact normal probability at the two adjacent integer counts. Use one low-priority local CPU thread with CUDA disabled. Allow 15 minutes and 1 GiB.
