# Removing context without fitting again

16 December 2026 UTC. [Original training](impact_pilot.md) · [Reduction](../scripts/impact_projection.py) · [Test](../scripts/impact_reduction.py)

On the previous pilot, the Live Transformer using the current position reached .693 RMSE on the Strong IID 16-step test for Liquid. The 64-parameter Live table reached .427. This difference could reflect the history-dependent coefficients, their mean, or both. Test **surgery on the same frozen weights**. No labels or test commands enter construction of the reduced models.

## Averaging, then enforcing structure

For system 60091 use all 36 Live networks, Live tables and Tied models from the 6 panels as parents. Each Live network takes the history of command types and durations and emits a $2\times 2\times 4$ matrix $W$ for the current command. It maps products of two controls and the four features $(\cos z_1,\cos z_2,\sin z_1,\sin z_2)$ to increments of both coordinates. Compute this tensor on the 256 lists of four command types with unit durations. Group by current type. For each of the four types replace the whole network by a fixed tensor.

* **First** uses its first-position value. **Last** averages the 64 last-position values. **Mean** averages the conditional means from all four positions with equal weight. Earlier histories occur repeatedly with exactly their probability. These use only the training type law.
* **Block** starts from Mean. Choose the cross-coordinate block of largest squared Frobenius norm per type, zeroing all other entries. This infers which coordinate moves. **Circle** projects this block onto matrices of the form $((b,a),(a,-b))$ with $a,b$ unconstrained. **Unit** additionally normalizes $(a,b)$ to length one. These use increasingly strong priors. For a Live table start directly from its four arrays. Keep the original Tied prediction as a comparison. Neither the true axes nor the phases enter these projections. Check axis recovery only after estimating.

The two portfolios of controls remain as in the original study. Draw 512 fresh pairs per test amplitude with [the replacement generator](../scripts/mixing_response.py). Use both test amplitudes regardless of training amplitude. Use double precision throughout. Compare all native predictions on 32 input paths with the original networks evaluated in double precision. Check all angular trajectories with a separate extended-precision implementation given the same double coefficients. Record absolute discrepancies, forecasts, test commands, coefficients and target readings. This evaluates numerical error downstream of the learned coefficient arrays. Report RMSE, MSE and response at lengths 4, 8, 16 and 32. Use these as diagnostics with no pilot significance tests.

## One loss that averaging always improves

Let $B_k$ be the correct tensor for command type $k$, and $\overline W_k$ the Mean table. Pick a position uniformly from the four training positions, with all command types and controls drawn as in training. Evaluate the velocity of the fitted law at the **true** pre-step angles. With $\mathbb E$ averaging over positions and types,
$$
 \mathbb E \|\widehat v-v\|^2
 =\frac{A^2}{12}\mathbb E\|W-B_k\|_F^2
 =\frac{A^2}{12}\big(\mathbb E\|W-\overline W_k\|_F^2+
                         \mathbb E\|\overline W_k-B_k\|_F^2\big).
$$
For every preceding word the true dynamics preserve the uniform state. Hence the second moment matrix of the four features is $I/2$. The independent current controls have second moment $A^2 I/6$. The current coefficient tensor uses only type and duration. The second equality is orthogonality of conditional expectation over prefixes and positions. Thus Mean removes exactly the first term, called context variance. If Block selects the correct axis, Block and Circle can only decrease this squared error too, by orthogonal projection. Unit is different because the circle of unit vectors is not convex.

This is a local statement, with no guarantee for a terminal trajectory. For instance, assign correct coefficients except at the last position on a very rare type history of length $m$. On this history make one block error grow inversely to the event probability. The terminal MSE is at most eight times the event probability. The last-position conditional mean acquires a fixed nonzero error for its final type. If one replaces only that last-position rule, the new MSE is positive and independent of $m$ because the true pre-step position is uniform and the fresh controls have a density. For sufficiently rare histories this worsens the prediction despite reducing the local squared error. This example explains the need for direct rollout tests.

## Cost

The timing check on 69015 with unrelated model weights took about one second for the three kinds of parent. Eight tests checked signs, axes, exact collapse, projection identities and all parent factorizations. Allow one low-priority single-thread CPU worker up to eight minutes including full replay and .5 GiB private output. No GPU.
