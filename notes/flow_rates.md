# Finite-budget check of the sampling formulas

15 December 2026 UTC. This checks the [deterministic](flow_design.md) and [statistical](flow_statistics.md) calculations separately. First evaluate their finite spectral quantities and exact regression risks. Then check the calculations on simulated noisy experiments and move to less specialized architectures. No trial of a fitted neural network enters the exact calculation.

## Designs

Fix two derivatives, $s=2$, and record results for $s=3$ as a second smoothness class. For $N=6\cdot 2^b$, $b=7,\ldots,30$, use the following additional durations after the shared unit-duration measurement. $N$ is the budget for the extra group. In population calculations use $\epsilon=1/N$ simply as a range of accuracy targets. This substitution does not predict the population error of a learned model.

* One fixed time at $1+1/2$ or $1+(\sqrt5-1)/2$, and three times at $1+k/4$ for $k=1,2,3$.
* A fine spread with one time per label at $1+(i+.5)/N$ for $0\le i<N$. On all frequencies used in the statistical calculation its moments are exactly the continuous uniform moments.
* For $m=1,2,3$ and each objective take the [equal group construction](flow_design.md#a-deterministic-choice-with-equal-group-sizes) with $q=\lceil(2K)^{1/m}\rceil$. Use $K=\epsilon^{-m/(2(sm+1))}$ or $\epsilon^{-1/(2s)}$ for states or velocities in the population check. Use $K=K_R$ or $K_V$ for the noisy label calculation. The one-dimensional equation defining $K_R$ is monotone.
* Use a separate continuous uniform design in the population calculation with $D_j=1/2$ for every $j$. The fine spread is only for the statistical calculation.

Use all designs for both losses in their respective setting. Equal weights within designs. Compute rational denominators by integer remainders, with exact zeros for invisible frequencies. For each population design find the maximum of $a_j$ and $j^2a_j$ as in the proof of the [joint frontier](flow_design.md#proof-of-necessity). Stop only when the smoothness upper bound on every remaining frequency is too small to beat either maximum. Log both maximizing indices. These are the spectral quantities, with equivalence constants to actual worst-case loss. Using the chordal or Euclidean norm changes constants.

## Exact risks for a fitted Fourier model

Use the [statistical model](flow_statistics.md#experiment-and-objectives) with known zero drift and unit Gaussian noise. No unknown constant term has to be estimated. The resulting submodel retains all the lower bounds. Use the unregularized empirical Fourier estimator there with each possible finite cutoff $J$. Report half the integrated transition MSE and velocity MSE divided by $4\pi^2$, so weights are $w_j=1$ and $w_j=j^2$, respectively. Time averages are over $[0,1]$, below the observed intervals. The model is an exact flow by construction even when its coefficients are wrong.

Here is an exact finite risk calculation for this estimator. In the orthonormal real basis of cosines and sines write $A_j=2|p_j|^2$ for squared coefficient norm at $j>0$. Let
$$
 B_{ij}=4\sin^2(\pi jh_i),\quad b_j=N^{-1}\sum_i B_{ij},\qquad C_{jl}=N^{-1}\sum_i B_{ij}B_{il}.
$$
At an included frequency with $b_j>0$ the expected squared coefficient error is
$$
 u_j+\sum_l g_{jl} A_l,\quad
 u_j=\frac{2}{N b_j},\qquad
 g_{jl}=\frac{(2-\mathbf1_{j=l})C_{jl}}{N b_j^2}.
$$
To derive it, the complex empirical Fourier term $e^{-2\pi\mathrm i jX_i}Y_i$ has second absolute moment $1+\sum_l B_{il} A_l$ and squared mean magnitude $B_{ij} A_j/2$. Weight its variance by $B_{ij}$, sum, divide by $(Nb_j)^2$ and multiply by two for both real coefficients. The second term is sampling noise from the unobserved Fourier components at a random start phase. Ignoring it would give a different finite optimum.

Consequently the exact worst-case expected normalized error over $\sum l^{2s}A_l\le1$ is
$$
 U_J+\max_{l\ge1}\frac{\mathbf1_{l>J}w_l+\sum_{j\le J}w_j g_{jl}}{l^{2s}},
 \qquad U_J=\sum_{j\le J} w_j u_j .
$$
This is the noise floor plus the largest coefficient of a linear objective on a simplex, attained by a single wave. Exclude cutoffs that include a blind frequency. A cutoff cannot improve the current best once its noise floor alone exceeds it. More generally, cutoffs beyond the computed list are excluded only if a blind frequency intervenes or the final floor dominates the minimum for each objective. For waves above a truncation $L>J$, $C_{jl}\le4 b_j$ gives a tail bound $(w_{L+1}+4U_J)/(L+1)^{2s}$ on the maximum term. Require both checks. Use $C_{jl}=4+2\mathbf1_{j=l}$ and $b_j=2$ for the fine spread up to the computed limit, checking $2L<N$. When using the tail bound beyond this limit, only $B_{il}\le4$ is needed.

Save the two normalized errors, their irreducible noise terms at this cutoff and each maximizing wave for every evaluated cutoff. Report the minima as well as the cross-errors using the very same fitted model cutoff. These are minima over a particular class of common, consecutive cutoffs. No finite minimax constants for all estimators are claimed. The large values of $N$ require evaluating moment sums only. Never count these as collected labels, training runs or simulated trials.
