# Does a change of optimizer erase the effect?

15 December 2026. [Matched pilot](motifs_pilot.md) · [Integral fitting](motifs_recovery.md) · [Curvature calculation](../scripts/motifs_curvature.py)

The two estimation pipelines put very different constraints on training. A fit with a good prior can beat a weak optimizer without implying an advantage over a strong fit by prediction loss. Test this alternative on the same single scalar per record. First use 56991 as a pilot, separate from the 32 paired draws. Keep exactly the same observations, noise draws, test records and qualification rule as the other two pipelines. No selection on the probes. All scores on this draw are descriptive.

## Models and updates

Use the existing Skew (22 parameters) and Full (52 parameters) exponential models. In Direct fit the same 52 entries of the sensor and the three dissipative matrices directly with Euclidean projection. In Full retain the original triangular factorization. Size steps in the physical coordinates, three times the trainable PyTorch entries. Start from the same native initialization for a matched seed. In each proposal enforce the same sensor and generator norm bounds as the integral fit. For the triangular coordinates shrink the skew and damping matrices by a common scale if too large, including at initialization. In Direct use the full Euclidean projection.

Run one pass of 128 consecutive batches of 256 records. On each batch form the residual $e$ and Jacobian $J$ of the scalar output. Solve for
$$
 u = -(J^\top J/256+\lambda I)^{-1} J^\top e/256.
$$
Clip the step length to .5 and apply the feasibility correction. Accept only a strict decrease on the same batch. Start damping at .01 and multiply by .7 for acceptance and three for rejection, clipping to $[10^{-6},10^3]$. Differentiate the matrix exponential by the product rule and a degree 32 series in double precision. The largest training argument has Frobenius norm under 3.26. Independently check against the native PyTorch cell with automatic differentiation and central differences.

## Fits and checks

* **Cold** Skew, Full and Direct use the seed initialization for the single pass. **Twice** runs another Full pass, resetting the damping and reusing all labels in the same order.
* **Warm** Skew and Full start at the corresponding Control Peel integral estimate. Warm Direct starts at the latter too. In all three cases take one refinement pass. In the clean setting also run a single Full refinement of the pre-existing AdamW Full cell, called **Adam**. Restrict that cell to the same bounds before the first step.
* **Copy** the two integral estimates into the unchanged PyTorch Skew and Full classes. A symmetric eigendecomposition and a QR factorization give a triangular square root even on the boundary. Compare every development prediction in double and single precision with the archived integral forecasts. Run the same check on all the new fits against a separate scaled series with squaring. Require double precision agreement within $10^{-10}$ and single precision within $.0002$ in absolute error.
* Score the double precision forecasts and verify the half-difference decomposition, blind equality and command subdivision on each fit. Archive the initial and final coordinates, proposals, raw steps, damping, acceptance flags, current and proposed scalar residuals, trained predictions and all test predictions. Copies reuse the archived training set and predictions. Bind exact data, sources and previous checkpoints to the new manifests. Replay every numerical output excluding elapsed time.

At each of the 18 tasks score 15 fits and four direct copies. Dry runs of a pass took .19 to .25 seconds per model on one CPU thread. Allow 25 minutes for a single low-priority worker with replay and 1 GiB of private space. No GPU or original test holdout.
