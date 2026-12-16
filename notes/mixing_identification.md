# Calibrating a trajectory from one reading per reset

15 December 2026. [Test bank](mixing_pilot.md) · [Fitting code](../scripts/mixing_fit.py) · [Scoring](../scripts/mixing_identification.py) · [Why monitor the derivative](mixing_memory.md)

## A direct estimate from unstructured short data

The random training commands can be informative even without designing any special inputs. Let $\phi=8J_2(A)/A^2$ and $d=-8J_3(A)/A$, respectively the value at one of the characteristic function of one control component and its derivative there. These follow by integrating the sphere marginal, or matching its even moments with the power series. Averaging one token multiplies Fourier mode $k$ by
$$
 \tfrac12[\chi(k_1)+\chi(k_2)],\qquad
 \chi(z)=8J_2(Az)/(Az)^2,\quad \chi(0)=1.
$$
Indeed the displacement conditioned on the current angles has a symmetric law independent of them.

In a word of length $\ell$, mark a token at zero-based time $t$ with held axis $i$, moving axis $j$ and channel $c$. Use only marks with terminal question $I=j$. Form
$$
 Z_t=\sqrt2 y\sin(X_j+\gamma)
 (u_t\sin X_i+v_t\cos X_i,\ u_t\cos X_i-v_t\sin X_i).
$$
Here $X$ is the starting point. Conditional on the type of the marked token and the queried axis,
$$
 \mathbb E Z_t=w_t(\cos\theta_{ic},\sin\theta_{ic}),
 \qquad w_t=d\,\phi^t ((1+\phi)/2)^{\ell-1-t}.
$$
To see this, average the suffix first, acting on the terminal mode. For the marked token differentiate the characteristic function with respect to its two input coefficients. Their contributions before the outer factor are proportional to $d\sin(x_j+\gamma)(\sin(x_i+\theta_{ic}),\cos(x_i+\theta_{ic}))$. Both harmonics have frequencies $(\pm1,\pm1)$ and thus gain a factor $\phi$ for each averaged prefix token. Contract with the initial features and average the independent query phase. The observation noise has zero conditional mean.

Sum $w_t Z_t$ and divide by the sum of $w_t^2$ over the qualifying marks for each type. Take the argument of each two-vector. Although marks in a word can be dependent, words are independent. Each ratio converges at rate $N^{-1/2}$ for fixed $\ell$ and amplitudes here. A large $\ell$ can make the weights extremely small. This is an initialization for short words.

## Fits and predictions

Use exactly the two stored 59091 training banks and nested test prefixes. Verify every competing fit has the same bank per amplitude and compare the test targets against recomputation. Three of five estimates fit all four phases jointly by Gauss–Newton with at most eight accepted updates. Log the objective, gradient of half squared error, approximate Hessian and parameters of every proposal. **Cold** starts at zero, **Warm** at the moment estimate, and **Refined** at the direction of each pair of coefficients learned by Tied. **Moment** and **Projected** are those last two initial values without refinement. Include the archived native Tied predictions on the same inputs.

Return the fitted physical prediction at every queried length. For Warm estimate $C=\sigma^2(J^\top J)^{-1}$ with $J$ the training response Jacobian and known noise scale. This is a local approximation. Compare three ways of using it without seeing any test outcomes.

* **Gate** predicts zero if the Frobenius norm of the derivative of the position with respect to its start times $\sqrt{\lambda_{\max}(C)}$ is at least one. This fixed cutoff is a finite-sample variant of the theorem. Its performance at the lengths here must be measured.
* **Soft** multiplies the point prediction by $\exp(-g^\top C g/2)$, where $g$ is the phase gradient of the queried angle. This integrates the cosine over a Gaussian perturbation of a linearized angle.
* **Ensemble** evaluates the full nonlinear model at 16 Gaussian offsets with covariance $C$ and at their negatives and averages all 32 forecasts. Draw the standard normal coordinates once per seed independently of the system and reuse across test cases.

The phase Jacobian also gives the start derivative. If both channels of each axis receive the same shift $\Delta_i$, the map becomes $F(x+\Delta)-\Delta$. Thus the sum of the two parameter derivatives for one axis plus the corresponding identity column is the start derivative.

Use MSE as the primary risk measure and report RMSE as well. Retain the ID rule on RMSE and score every forecast, including those set to zero. Track all coverage fractions. The normalized errors of Tied may also reflect changed precision when projecting its fitted coefficients. Treat the center and covariance approximations as hypotheses. No hypothesis tests for the pilot. Use one low-priority CPU worker for at most 5 minutes including replay and no more than .1 GiB private storage. Tests on unrelated simulated inputs checked the moment equation, direct recovery, derivative matrices, determinant and ensemble samples. Timing checks at 59085 used unrelated random labels.
