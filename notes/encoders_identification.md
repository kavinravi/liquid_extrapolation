# Estimating the hidden coordinates from one final label

15 December 2026. [Pilot and measurements](encoders_pilot.md) · [Feature alignment theorem](switch_encoder.md) · [Implementation](../scripts/encoders_fit.py)

## Question

When some raw-input models struggle on the new orders, do the records carry enough information to learn a representation that will work? Compare a few ways of fitting the same physical model. The learners know the dictionary of fourteen nonlinear features and the latent dimension. They do not receive the latent initial coordinates, physical coefficients or sensor. One privileged diagnostic is described below.

Reuse every original input and label of the 57991 pilot. Pair the clean records with the same additive Gaussian perturbations of standard deviation .1 as in [the known-start experiment](motifs_recovery.md), using the new draw number. Use the same test labels without noise. Forecast every condition, including changed raw inputs. Compare native model predictions with the separate numerical solver. Keep all scores and failures. This pilot is descriptive.

## Two integral estimates

Use the earlier [integrated estimating equations](motifs_recovery.md) with the same time law, generic slopes and suffix tests. Replace every occurrence of the initial state in the empirical moments with its dictionary vector. For each target column in isolation stack the ambient moment columns, including the mean and both blocks at each position. Compute the four leading left singular vectors $U$ and project every empirical block into those coordinates. Fit the constrained dissipative generators and a sensor using the estimated prefix averages. Enforce the earlier norm bounds. Keep both estimates.

* **Raw** uses uncorrected moments.
* **Control** uses the earlier two-fold residual correction. Use time polynomials of total degree at most two so the fitted control has $14\binom{11}{2}=770$ coefficients. Compute the control integrals using the same 16-point rule and dictionary orthonormality. The estimates include finite-sample noise and rounding. No oracle covariance between the unknown coordinates and the given dictionary is used.

## Optimization

Initialize a 52-entry Direct cell and a $14\times4$ dictionary projection. Write $\theta=(g,A_1,A_2,A_3)$ and $z=\prod_i \exp(t_i A_{a_i})g$. For a scalar $h(x)^\top Uz$, the derivative in the projection entries is $h(x) z^\top$. To move only the four-dimensional subspace use $(I-UU^\top)h(x)z^\top$ instead. A rotation within the subspace can be absorbed by changing the axes of the sensor and generators. Take a [damped Gauss–Newton](motifs_gauss.md) step in these 108 entries with a common damping and length cap, returning $U$ to an orthonormal frame by the polar factor at every trial. Use the same 128 batches of 256 examples as before. Accept a trial only on strictly lower batch loss. Fit the following eight models.

1. **Fixed** starts at Control and refines only motion and sensor. Keep the estimated subspace fixed.
2. **Oracle** makes just one change to Fixed. Replace the estimated subspace by the true one, oriented by orthogonal Procrustes against the estimated frame. It still has to fit motion and sensor. This comparison has privileged information and is purely diagnostic.
3. **Warm** starts at Control and refines everything.
4. **Free** starts at Control, uses the full unconstrained projection derivative and permits singular values from zero through two instead of imposing an isometry.
5. **Spectral** starts at the Control frame but uses a random sensor and motion.
6. **Cold** also uses a random frame obtained independently by Gaussian QR. Use identical random motion and sensor parameters for Cold and Spectral. The basis of the spectral estimate is chosen by its SVD.
7. **Warm twice** and **Cold twice** give each corresponding model a second pass through the same records, starting from its last accepted state. Reset the numerical damping.

For all eight report the last state on clean observations. With noise, average the last 64 capped proposals before imposing the constraints. If $U_j^\top U_{\rm last}$ has polar factor $Q_j$, use $U_jQ_j$, $Q_j^\top g_j$ and $Q_j^\top A_{aj} Q_j$ in the average. These rotations preserve the predicted function, even with a free projection. For Fixed and Oracle the frame is unchanged so no alignment is needed. All estimates use the same 108-entry physical family at inference. The integral and iterative estimates differ in work performed during fitting.

## Verification and resources

Reuse the exact harness banks, proving identity of the inputs and matching of blind pairs. Bind every result to the original study and checksums. Keep the original noisy observations, cross-fit coefficients, residuals, empirical tables, singular values, projection matrices, full optimization traces, trained predictions and development forecasts. Identical labels within a design may share a fit and its stored arrays. Report individual and paired errors including the midpoint decomposition as in the original matched orders. Compare the represented function after injecting the parameters into the native cell in double precision and after rounding to float32, with absolute tolerances $10^{-10}$ and $.0002$. Require subdivision error below $10^{-10}$ in the high-precision path.

On an unscored random-label bank at draw 57985 the two moment estimators for twelve target columns together took .81 seconds, one regression .012 seconds and a joint pass .25 seconds. On the pilot request 360 score sets, 120 pair decompositions and complete non-timing replay. Allow one low-priority CPU worker up to 20 minutes and 2 GiB of private storage. No GPU.
