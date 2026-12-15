# A training-only calibration reference and the price of an unknown control law

15 December 2026 UTC. This specifies the two separate checks in [the timing replication](exchange_replication.md). Only CPU fit throughput, the single-seed pilot and terminal scores displayed by active workers have been inspected. Use all 96 new banks plus three pilot banks. No changes to the architecture tests.

## Two fitted phases and a gain

Assume the motion equations with $\kappa=0$. Write $\alpha,\beta$ for the initial angles of the selected and held coordinates of the first letter. Let $u$ be the generator phase offset for its bit, $v$ the one for the opposite bit, $m=1$ if the second letter differs and zero otherwise, $e$ be the cosine of the first return time, $r$ its sine, $a=r$ on a switch and 1 otherwise. Let $t$ be the **measurement time** during the second return. Define
$$
 U=\alpha+2\beta+u,\qquad V=(1+m)\alpha+3\beta+2u+mv,\qquad
 W=(1+m)\alpha+\beta+mu,\qquad
 A=ta[1+g(a^2-1)].
$$
Direct multiplication of the complex coordinates gives the first position $r\cos U$ and the second
$$
 r\sin A\cos V - ea\cos A\cos W.
$$
Only the first two letters are used. The derivative in $g$ is $ta(a^2-1)(r\cos A\cos V+ea\sin A\cos W)$. For independent uniform angles the two frequencies are orthogonal. The other derivatives use sines, so the gain is orthogonal in expected information to both offsets. With equally likely switches the per-history gain information under the line model is
$$
 \mathcal I_g(t)=\frac{t^2}{4\sigma^2}
  \mathbb E\!\left[r^4 e^4\left(\cos^2 A+e^2\sin^2 A\right)\,\middle|\, m=1\right].
$$
For a small interval scaled down at fixed shape, the end gets information of order $\mathbb E e^6$. An interior observation gets order $\mathbb E e^4$. At leading order the best fixed interior time maximizes $t^2\cos^2 t$. It satisfies $t\tan t=1$, near .8603, slightly after the halfway point. This result is for random angles and a given first duration distribution. Deliberately chosen angles constitute another statistical design.

Initialize both offsets and $g$ to zero. Fit the positions directly by least squares with the analytical Jacobian, bounds $[-.5,.5]$ for the offsets and $[-1,1]$ for the gain. Use the same estimates for all test conditions, and fix $g=0$ under nominal calibration where the loss is constant in it. Preserve the full sequence of proposals and training errors. Infer a local standard error from the final Jacobian conditional on the known Gaussian noise level. This is a scale diagnostic. Bounds on the parameter and the extra saturation in soft can make it a poor description of sampling error.

## Price of ambiguity

Under each law and training schedule the three possible sources of $R$ generate exactly the same training distribution. For each task draw and test split, let $Y_j$ be the vector of noiseless terminal positions on the fixed test commands if law $j$ is true. Give the estimator the true continuous parameters and all commands. Even this estimator must make the same forecast under each law, conditional on the same training data. In the norm $\|u\|^2=\sum u_i^2/n$, the exact minimum expected MSE for a uniform prior is the average squared distance to the centroid. This follows from expanding about the mean.

The exact minimum of the worst of the three MSEs is the squared radius of the smallest ball containing the three target vectors. Randomization, including dependence on the common noisy training bank, cannot improve either objective by convexity. For an obtuse or right triangle use the midpoint of the longest side. Otherwise use the circumcenter in the affine span. This center belongs to the convex hull of the active points. For those barycentric weights the average squared distance to any other prediction equals the radius squared plus the squared distance to the center. This proves optimality including collinear points. These are floors conditional on the test set for uncertainty over these three worlds. The risk on any *single known* world may be much lower.

Check analytical predictions and derivatives against direct motion and finite differences, including both bits and repeated commands. Check information by integration and both ambiguity calculations against explicit finite examples. Regenerate all data and verify the full trial identifiers, including the original input and label file hashes, before scoring. Save the target vectors, centers, forecasts and fit traces. One CPU thread with CUDA hidden, up to 30 minutes and 1 GiB.
