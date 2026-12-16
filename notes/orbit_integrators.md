# Same instantaneous dynamics, different integration coordinates

15 December 2026 UTC. [Initial pilot](orbit_pilot.md), seed 43991. On the matched Moving system the 28-parameter Joint chart gave Short RMSE .00000864. On Two it gave .03198 and failed ID. The neural vector field reached .01834 and .02087. The fitted unit-period model had ID error .00030 in both ambiguous worlds but Short errors .01539 and .01556. These cases are for development only.

## A parameter-matched experiment

Can a choice of integration coordinates change transfer even when **every instantaneous vector field** in the two architectures is identical? Keep the invertible transformation $\Psi=V_c H_b V_a$ and periodic basis of the pilot. Drop the specific rate and speed equations and the number of attracting circles. In the learned coordinates use
$$
 (\dot u,\dot v)=(1,0)+q(v),\qquad
 q(v)=q_0+\sum_{j=1}^4 [q_{cj}\cos(2\pi jv)+q_{sj}\sin(2\pi jv)] .
$$
The coefficients of $q$ are two-vectors. The three shears use eight coefficients each. Together this gives 42 parameters. Every nonconstant coefficient in the functions is its stored value divided by $j$. Initialize all parameters at zero. Use the same examples, minibatches, optimiser and seeds. Compare these two realizations at matched counts of explicit midpoint stages.

* **Learned coordinates.** Apply $\Psi$ once. Integrate $q$ plus the horizontal unit velocity for the requested duration with $M$ equal steps. Apply $\Psi^{-1}$ once. Use the same stable differences as in the pilot.
* **Physical coordinates.** At each evaluation compute $U,V=(1,0)+q(v)$ after mapping the point by $\Psi$. Use the inverse chain rule $Y_1=V-c'(u)U$, $X=U-b'(y_1)Y_1$, $Y=Y_1-a'(x)X$. Apply the same midpoint rule directly to $(X,Y)$.

These are numerically different solvers of the **same learned ODE**. A change in their fitted velocities is an optimization effect, since training uses finite steps. Evaluating a frozen set of weights in both solvers provides a separate check. On a fixed command, the learned coordinates can factor a full turn out of the integral. In the physical solver the same turn can alias periodic changes in velocity. The cost of a stage differs between implementations.

## An unrestricted physical field with explicit averaging

Let the perturbation $f(x,y)$ of unit horizontal velocity be a two-dimensional Fourier series on the torus with frequencies in $[-K,K]^2$. Use one vector from each nonzero pair $\ell,-\ell$ with both a sine and a cosine and include the two constant coefficients. This gives 50 parameters for $K=2$, or 162 for $K=4$. Divide nonconstant coefficients by the maximum absolute component of the frequency. Initialize at zero.

One control applies ordinary explicit midpoint. A second takes advantage of the known mean motion. For a Fourier mode at frequency $\ell$, along the reference $z+\tau e_1$ its exact average on $0\le\tau\le h$ is the mode at $z+h e_1/2$ times $\operatorname{sinc}(h\ell_1)$ using normalized sinc. Call the resulting average perturbation $A_h(z)$. For each substep $h$, predict $d=h A_{h/2}(z)/2$ and take
$$
 z'=z+h e_1+h A_h(z+d).
$$
Both methods require two field evaluations per substep. The second also evaluates the sinc windows. In either method $h$ is held fixed when feeding the result into the next substep of the same command. For a pure shear $(0,f(x))$ the averaged scheme is exact at every step count. On a general smooth field it is second order, since $A_h(z)=f(z)+\tfrac12 h\partial_x f(z)+O(h^2)$ and $d=\tfrac12 h f(z)+O(h^2)$. This is a control exploiting the unit drift present in every system. It may fail if the learned paths differ substantially from that reference.

## Pilot

Reuse excluded seed 43991 and the same four tasks with 512 updates. Fit the learned and physical implementations with 2 and 4 midpoint steps, a 50-parameter physical field with both rules at 4 steps, and the 162-parameter fields with both rules at 2 and 4 steps. Keep the original data, scoring and diagnostics. Test derivative agreement by differentiating the inverse chart and feeding both through a high-accuracy adaptive solver. Test same initial outputs, finite first gradients, shared parameter names and equality on a pure shear under averaging. Check for numerical instability at initialization and after fitting. Use at most 30 minutes on one low-priority CPU thread, GPUs hidden, with at most 2 GiB of private data. Training protocols for new seeds will be fixed after seeing this pilot.
