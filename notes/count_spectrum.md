# Checking the conditioning of a length design

15 December 2026. A deterministic calculation for [the design theorem](count_design.md), with a single command, arbitrary periodic reading and equal velocities for the two competing models. Rates therefore cancel. This test isolates only the per-token shift ambiguity. The extrapolated prediction is tested on every positive length through 16.

## Formula

Write $w_j$ for the weights of distinct training lengths $k_j$. Put $\mu=\sum w_j e^{2\pi i k_j t}$. For a difference of $t$ turns per step, maximize the discrepancy ratio over the two complex sensor coefficients. The denominator is the quadratic form with diagonal 1 and off-diagonal entries $-\mu,-\bar\mu$, with orientation depending on the coefficient convention. The numerator at length $h$ is rank one. Inverting the denominator gives

$$
 \frac{2-2\Re(\mu e^{-2\pi i ht})}{1-|\mu|^2}
 = \frac{\sum_j w_j S_{h-k_j}(x)}
         {\sum_{i<j}w_i w_j S_{k_i-k_j}(x)},
 \qquad
 x=\cos(2\pi t),\quad
 S_n(x)=\left|\frac{\sin(n\pi t)}{\sin(\pi t)}\right|^2.
$$

Use the continuous extension $S_n(1)=n^2$. Complex coefficients are realized by conjugate harmonics of real sensors. The same formula follows by maximizing the phase quotient of the theorem. With all length differences of greatest common divisor one, the denominator on the right is positive on the entire interval. At $x=1$ the value is the limiting local sensitivity and gives a lower bound on the global supremum. If the differences have gcd greater than one or every length agrees, the worst query among $1,\dots,16$ is nonidentifiable.

## Test

Enumerate all 255 nonempty subsets of training lengths one through eight at equal mass. For each identifiable design and test length, bracket the **squared** supremum to width $1/1024$ using exact integer arithmetic. Use
$S_n=|n|+2\sum_{j=1}^{|n|-1}(|n|-j)\mathcal T_j(x)$ with $\mathcal T_j$ the Chebyshev polynomial of the first kind. Pass from powers in $x$ to Bernstein coefficients on $[-1,1]$. On a smaller interval where all denominator coefficients are positive, the rational function is a convex combination of coefficient ratios. Thus the largest ratio bounds its supremum, and either endpoint gives a lower bound. If denominator coefficients lack a positive lower bound, bisect before using ratios. Use dyadic de Casteljau subdivision with a common integer multiplier on numerator and denominator. The calculation is exhaustive for these budgets. It neither optimizes continuous weights nor estimates a noise distribution. Allow one low-priority CPU worker, 15 minutes and 100 MiB. No GPU.

## Results

[All designs](../results/sweeps/count_designs.csv) · [Exact rational bounds by query](../results/sweeps/count_bounds.csv) · [Calculation](../scripts/count_spectrum.py) · [Tests](../tests/test_count_spectrum.py)

214 supports identified all queries, leaving 41 with exact ambiguity. The 3,424 finite calculations used 25,216 interval visits. Every optimum below is separated from every other support of that size by the certified bounds. Entries are amplification of RMS error.

| Number of lengths | Optimal equal-weight support | Worst amplification |
| --- | --- | ---: |
| 2 | 7, 8 | 17.0294 |
| 3 | 2, 7, 8 | 4.39946–4.39958 |
| 4 | **1, 2, 7, 8** | **3.9112** |
| 5 | 1, 2, 6, 7, 8 | 4.1431 |
| 6 | 1, 2, 3, 6, 7, 8 | 4.4856 |
| 7 | 1, 2, 3, 5, 6, 7, 8 | 4.7873 |
| 8 | 1 through 8 | 5.1177 |

The best support has squared constant $566/37$, compared with $550/21$ for sampling every length equally. Adding a length here **redistributes** weight away from every old length. There is no contradiction with optimizing over a budget of *at most* a given number of lengths.

The local calculation alone selects 1, 7 and 8 with apparent constant $\sqrt{555/43}\approx3.593$. Its actual worst amplification lies between 5.15096 and 5.15100. Seven identified designs have a certified lower bound strictly larger than the local calculation. Independent evaluations checked the sine identity, exact subdivision, every pair of lengths and a dense phase grid for 1, 7 and 8. This is a sensitivity comparison in a specified function class, with no training seeds or fit claims.

## If we can choose fractions of the training data

[Integer calculation](../scripts/count_weights.py) · [Masses and coordinate bounds](../results/sweeps/count_weights.csv) · [Worst cases by query](../results/sweeps/count_weight_bounds.csv) · [Adversary](../results/sweeps/count_weight_adversary.csv) · [Independent formula checks](../tests/test_count_weights.py)

Distributing the measurements unequally changes the answer. **Every optimal distribution needs all eight lengths.** Approximately 86% of the mass goes to the two extremes. The small allocations in between control remote phase ambiguities.

| Length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fraction | .296289 | .021139 | .022187 | .022347 | .024646 | .024090 | .024643 | .564658 |

These are rounded values of a feasible witness. Each true optimal coordinate is within $0.000003$ of the corresponding **unrounded** fraction. The optimal squared amplification over arbitrary allocations is between **12.07915139768 and 12.07915139770**, for RMS amplification about **3.47551**. The criterion still fixes equal rates in the two candidate systems. Bounds apply to population fractions. Rounding an allocation to a discrete number of starts changes the criterion.

### Why a finite adversary can prove the result

Let $c(w)$ be the reciprocal of the worst squared amplification for a distribution $w$. We maximize $c$. For a proposed phase difference $t$ per token, let $\psi$ be the sensor phase difference at the test length $h$ in radians divided by two. Divide the squared training discrepancy at $k$ by the squared test discrepancy. For $n=h-k>0$ the result is
$$
 R_n(x,L)=(\cos(n\pi t)-\cot\psi\sin(n\pi t))^2
 =\frac{1+\mathcal T_n(x)}2-L\,\mathcal U_{n-1}(x)
   + L^2\frac{1-\mathcal T_n(x)}{2(1-x^2)} ,
$$
where $\mathcal U$ is the Chebyshev polynomial of the second kind, $x=\cos(2\pi t)$ and $L=\cot\psi\sin(2\pi t)$. At $x=1$ take the one-sided limit with $L$ fixed, giving $(1-nL/2)^2$. Every such test with $8<h\le16$ and $-1<x\le1$ implies
$c(w)\le\sum_k w_k R_{h-k}(x,L)$.

For any probability mixture of these tests, the maximum over $k$ of its average rewards therefore bounds the optimal $c$ from above. The four rational tests in the file have lengths 16, 11, 13, 16. The first is a local limit and the others are genuinely separated phases. Conversely, use dyadic subdivision on **every** test length at the displayed feasible distribution. This time use unequal weights in both polynomials and a tolerance of $10^{-12}$ for the squared supremum. Inverting the largest upper bound gives a feasible lower bound on $c$. Together these prove the bracket. A maximizer exists because $c$ is an infimum of continuous linear functions on a compact simplex.

The witnesses were found by successively adding worst phase pairs to a linear program, then solving the active value, stationarity and dual equalization equations in floating point. The proof uses only the recorded integers. **Even if the search missed other active phases**, subdivision bounds the entire interval and each dual test is valid on its own.

### Why no length can be dropped

Write $l,u$ for the certified lower and upper bounds on the optimal $c$. For any distribution with $c(w)\ge l$, the average reward of each of the four tests of mass $p$ lies in $[l,l+(u-l)/p]$. This follows by summing the four nonnegative slacks above $l$. Varying $L$ alone in that test gives a quadratic with minimum at least $l$. Its slope at the recorded $L$ has magnitude at most $2\sqrt{B(u-l)/p}$, where $B$ is the largest quadratic coefficient among the eight lengths for that test.

Apply these linear constraints to the difference between any optimal distribution and the feasible witness. Stack the four reward and four derivative rows into an eight-by-eight matrix $M$. Each reward difference is bounded by $(u-l)/p$ and each derivative difference by twice its slope bound. Call these bounds $e$. Exact elimination verifies that $M$ is invertible. The coordinatewise radius $|M^{-1}| e$, rounding square roots and final radii **up**, is less than .000003 throughout. This proves the support assertion without assuming uniqueness.
