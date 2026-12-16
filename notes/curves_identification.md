# Inferring the direction and shape of a velocity from an endpoint

16 December 2026 UTC. [Neural experiment](curves_pilot.md) · [Adaptive and fixed-length theory](curves_adaptive.md) · [Estimation](../scripts/curves_fit.py) · [Experiment](../scripts/curves_identification.py)

Use exactly the 32,768 noisy scalar answers to four-command words in each of the six pilot tasks. No trajectory measurements. The unknowns include a balanced assignment of held axes and an unknown five-component function for each command. Assume a shear update and unit norm of the true function. Use the same seven-frequency limit as the original Series models. Never provide the true frequencies, basis, law names, axes or phases to an estimator. Recreate each input bank independently and check exact equality before working with it.

## An initialization from conditional moments

Write $a_k$ for the fixed coordinate, $j=I$ for the queried coordinate and $i$ for the other coordinate. Condition on the starts $X$, query $j,\gamma$, command types and lengths $R_t=\|u_t\|$. The directions $d_t=u_t/R_t$ are independently uniform on the sphere in **five** dimensions. In the continuous design the characteristic function of one direction coordinate is
$$
 C(r)=\int_{-1}^1 e^{irz}\tfrac34(1-z^2)\,dz
     =\frac{3(\sin r-r\cos r)}{r^3},\qquad C(0)=1.
$$
This is different from the unconditional marginal of the original controls. Use the hypergeometric representation and its derivative to avoid cancellation at small $r$. Let $J$ be the indices moving $j$ and $D$ those moving $i$. Since the actual field has norm one, each increment given all preceding states has the same distribution as $R_t$ times the direction coordinate. Thus the conditional prediction without any directions is
$$
 B=\sqrt2\cos(X_j+\gamma)\prod_{t\in J} C(R_t).
$$
Choose among the six balanced assignments by minimum mean squared training error of $B$. The remaining calculations use this one choice. Count errors in that choice.

For a mark $t\in J$ moving $j$, the conditional expectation of $(Y-B)d_t$ is
$$
 \sqrt2\sin(X_j+\gamma) C'(R_t)
 \prod_{s\in J,\ s\ne t} C(R_s)\ 
 \mathbb E\left[v_{k_t}\left(X_i+\sum_{s<t,\ s\in D}\Delta_s\right)\right].
$$
Here $\Delta_s$ are independent increments with the conditional laws just given. To prove this, average the suffix first, then integrate the one marked direction using the radial derivative of $C$. The earlier increments to $i$ and $j$ are independent once the types and radii are fixed. The term involving $B$ integrates to zero and is used to reduce variance. These identities use the correct wiring. With estimated wiring the moment estimator can have additional error.

Expand $v$ in the orthonormal real basis of one, $\sqrt2\cos(hx)$ and $\sqrt2\sin(hx)$. Each previous increment to $i$ multiplies the mark's coefficient at frequency $h$ by $C(hR_s)$. Call the product of these factors and the preceding scalar prefactor $w_{th}$. Use zero off $J$. For each type and basis function $f_h$ divide the sum of $w_{th}(Y-B)d_t f_h(X_i)$ over the corresponding marks in all examples by the sum of $w_{th}^2$. Orthogonality over $X_i$ gives the population coefficients. Marks on the same example are dependent. Do not treat them as independent replicates. The formula describes the ideal distribution before floating-point input rounding.

**First** uses the first mark only, **Moment** uses all positions, and **Filtered** projects the latter estimates onto the ball where mean squared speed is at most one, separately by type. The projection divides frequency $h$ by $1+\mu h^2$, choosing the nonnegative multiplier $\mu$ by bisection with the constant left unchanged. The true truncated coefficients lie in the ball by Parseval.

## Refinements and measurements

Fit directly to terminal squared error using the derivative of the entire trajectory and [the earlier Gauss–Newton routine](../scripts/mixing_fit.py) with 12 steps, allowing eight trials per step. All four initializations use the same estimated assignment.

* **Low** uses Filtered through frequency one, including the constant. It fits 60 coefficients.
* **Cold**, **Warm** and **Smooth** start from zero, Moment and Filtered respectively. Each fits all 300 coefficients. The derivative bound applies only to the initialization.
* **Select** starts at Smooth and retains whole harmonic groups (five coordinates at zero or ten entries for each sine-cosine pair). Use $\Sigma=\sigma^2(G^\top G)^{-1}$ from the final Jacobian $G$ of the scalar prediction and $\sigma=.2$. For each group $S$ retain it when $v_S^\top \Sigma_{SS}^{-1}v_S > |S|\log n$ for the fitted coefficients $v_S$ and $n$ noisy labels. Refit the retained groups for up to six further steps. The threshold is a heuristic based on a local quadratic approximation. Report the number retained.

Report point forecasts for each procedure. For each refined fit also compute a **Soft** forecast. Multiply by $\exp(-g^\top\Sigma g/2)$ where $g$ differentiates the final queried angle and the covariance is restricted to estimated coefficients. The calculation ignores uncertainty in wiring, support selection, optimization and representation error. Check every test prediction in double and extended precision and score the latter with double-precision covariance contractions. Report maximum discrepancies. Use the same RMSE and replacement response on all nine test conditions. After fitting, estimate RMS field and derivative errors at 2,048 grid points per command. Wrong wiring contributes energy on orthogonal output axes.

Preserve all coefficients, initial scores, attempted updates, sufficient statistics, training predictions and both sets of test predictions. Use timing draw 61990 and separate checks on 61290 and 61993. One Strong Ripple timing run took 16 seconds including evaluation and approximately 32 MiB of arrays. Run on pilot 61092 with one low-priority CPU thread, up to 12 minutes including full replay and 1 GiB private storage. No significance tests or GPUs.
