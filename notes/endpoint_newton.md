# Direct nonlinear least squares and a check on precision

15 December 2026 UTC. The [residual pilot](endpoint_correction.md) motivates a nonlinear least squares comparison on the same development seed 45991. The straight-trajectory approximation at the fitted drift can be inaccurate on nonlinear motions. Compare Gauss–Newton with an updated derivative, starting either at that fitted drift or at the pilot bandwidth-four estimate. Also check the magnitude of the reference error at the scale of the best results so far.

## Tangent equation

Write $X(s)$ for the solution at $st$, with initial state $x$ and $J(s)$ for its spatial Jacobian. Integrate the four variational entries by $J'=t\,Dv(X)J$ with $J(0)=I$ together with the state from $s=0$ to $s=1$. For an additive velocity perturbation $u$ the linearized endpoint is
$$
 \delta X(1)= t\int_0^1 J(1)J(s)^{-1}u(X(s))\,ds .
$$
Use 40 Gauss–Legendre nodes and the adaptive solution through them. Form this derivative on both coordinates and all waves of the original bandwidth-four velocity. Validate against closed-form results and central finite differences. Solve a linear least squares problem for the displacement residual, with singular value cutoff $10^{-9}$ times the largest singular value. A real field has conjugate-symmetric coefficients, so this is equivalent to fitting real sine and cosine features with their corresponding norm convention.

Use a subset of the 8,192 correction records, taking zero-based index seven from each consecutive group of 16 in time order. This gives 512 training observations and 1,024 scalar equations for 162 real unknowns. At each step try the full correction, then successively halve it through 1/32. Use the first strictly improving training sum of squares and keep the proposal unchanged if none improves it. Project velocity perturbations around unit horizontal translation onto the unit ball as before. Keep all step sizes tried, singular values, coefficients, data keys and forecasts. Evaluate four updates per initialization.

## Precision

Recompute the four endpoint panels for all eight tasks with the [independent ground truth](../torus/__init__.py) at tighter tolerance $2\times10^{-12}$, using the analytic expression on Shear. Compare the same candidate on both integrator tolerances. For the projected correction in the prior run, and both nonlinear fits here, compare archived scores with the corresponding scores against the tight reference. Inspect errors in instantaneous velocity as an additional direct test unaffected by the deployment integrator.

Two single-thread CPU passes including exact replay, GPUs disabled, 20 minutes and 3 GiB private storage. All outcomes are development evidence.
 
The original dense reference already uses relative tolerance $2\times10^{-12}$ on the full time range. The changed calculation at this same tolerance rescales each trajectory to integrate exactly to its endpoint instead of using dense output. In addition compare with a [different expression for the velocity](../scripts/torus_scores.py) at $5\times10^{-13}$. Use the analytic shear and that latter independent reference for the tightened scores. For the fitted candidates the relative tolerance changes from $2\times10^{-10}$ to $2\times10^{-12}$.

**Change before the pilot.** At 15:05:45 UTC the 40-node rule failed the required finite-difference check on a separate randomly generated field. The maximum directional discrepancy was 1.10e-6. With 64 nodes it fell to 8.24e-10, with 96 to 7.55e-11 and with 192 to 7.52e-11. At 96 nodes the maximum entry change from the 192-node matrix was 3.36e-11 or smaller. Use **96 nodes throughout**. Keep the original finite-difference tolerance. No outcome from any fitted model entered this decision.
