# Unknown frequency and a third training interval

15 December 2026 UTC. Test of the [two-frequency design calculation](frequency_design.md). The argument chooses a duration by an exact local criterion. The question is whether that choice is effective when fitting an actual oscillation of finite size, with unknown frequency and phase, noisy signs, an estimated transition rate and an unseen posterior target.

## Data

Use the exact periodic family in the calculation. The test predictor knows the common sensor amplitude .4, sign symmetry, half power, duration coordinates and candidate frequency dictionary. This tests the specific ambiguity with the remaining sensor structure given. No candidate sees the generating frequency, phase, amplitude of the deformation, transition rate or query labels during training. Fixed-frequency fits assume one candidate a priori. The two-frequency predictor faces a third, absent frequency in a stress test. A separate three-frequency predictor has all candidates available. Include a flat world with no oscillation, which may favor the zero-deformation prior.

Per draw use NumPy default_rng([42101, seed]) to sample the deformation radius uniform on [.12,.18], direction uniform on $[0,2\pi]$, and log transition rate uniform from $\log .4$ to $\log4$. Use the same pair $\eta$ and rate for separate worlds with $j=1,2,3$ and a control with $\eta=0$. The radius here measures the angular displacement before translation, rather than the amplitude of a log multiplier. The $j=3$ world still satisfies the slope restriction. The shape extends continuously to zero, with no cutoff. Fit conditional mean $\mathbb E[S\theta_{\rm sign}\mid X]$ with the hidden signs revealed at training positions.

Use 786,432 sign labels in records of length 16. Train on 262,144 each at $z=0,1$, shared across designs. The extra 262,144 positions are at an interval drawn once per short record. Compare these designs.

| Name | Additional log duration $z$ |
| --- | --- |
| Ends | Half at each original endpoint |
| Midpoint | $1/2$ |
| Third | $1/3$ |
| Two thirds | $2/3$ |
| Golden | $(\sqrt5-1)/2$ |
| Spread | Uniform on $[0,1]$ |
| Upper spread | Uniform on $[.5,1]$ |

Use default_rng([42103, seed]) and generate the three full arrays of flips, coordinate uniforms and polarity uniforms, followed by the additional group's duration uniforms. Reuse the same uniforms across designs and laws. Estimate the switching rate from the shared base group. This estimate is unchanged under all observation and design alternatives. Store all training arrays, durations, signs and observations. In particular check identical training data for each flat and unobservable alternative.

Use the twelve distinct held-out lengths $n=\operatorname{round}(64\cdot4^{i/12})$ for $0\le i<12$ to cover a period of test phases, then $256,512,2048$. Each query spans one unit and uses 64 independent paths. The first twelve lengths weight the different fractions roughly evenly. A test at half-integers alone would miss frequency two. Use default_rng([42107, seed, n]) for the same three arrays in the same order, shared across arms.

## Estimation

All information about the oscillation lies in the new group. Bin its folded coordinates in 384 equal cells and log durations into 48 equal intervals. Use the average coordinate and duration per occupied cell, preserving fixed durations exactly. Keep the number and sum of folded responses per cell. The fitted cost is the negative binary log likelihood evaluated at these cell means plus a half squared norm penalty on $\eta$ scaled by .13. Constrain each component to $[-.18,.18]$ and initialize at zero. The full expression of the likelihood is $\sum[\tfrac12 n_i\log(1-m_i^2)+y_i\operatorname{atanh}(m_i)]$ up to the data constant. Use the implicit derivative in the [joint model](conjugate_model.md), with $jz,b/j,j\eta$ replacing $z,d,c$. At durations with $jz$ an integer take the exact dilation, zero gain and the prior minimizer. Use L-BFGS-B up to 100 iterations. Save every objective evaluation, gradient and coefficient, the final score and optimizer status. Check against finite differences. Recompute predictions with the fitted map on a 4,097-point grid and interpolate for individual test coordinates. In addition check the interpolation error against exact evaluation.

Compare six rules on every bank. Flat always predicts zero deformation. Three rules always use their respective single fitted frequencies. Either uses the larger penalized improvement among the first two frequencies if it exceeds **3** natural log units, otherwise Flat. All applies the same rule to all three. Use first occurrence to break exact ties. This fixed threshold is a regularizer, with no statistical testing interpretation. It was chosen before the pilot. Model selection never observes any held-out label. All rules use the same posterior recursion. Save all individual test histories, predictions, ultimate posterior and sign squared errors and the scaled response discrepancy. The known generating frequency indexes one of the three single-frequency controls for analysis only.

Use excluded seed 41991 first. Verify label counts, likelihood gradients, the local information calculation, rational blind spots and equality at aligned queries. Allow a single low-priority CPU thread and hide all GPUs.
