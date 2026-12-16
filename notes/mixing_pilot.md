# How far can a short noisy trajectory teach a model to forecast?

15 December 2026. Development pilot for [random shears](mixing.md). [Implementation](../mixing/__init__.py) · [Models](../mixing/models.py) · [Configuration](../configs/mixing_pilot.json)

## Data

Use draw 59091, with four independent uniform phases shared across all experiments. Every training example starts at an independent uniform pair of angles. Apply four independent controls and ask one terminal question. The axis and channel are fair independent coins. Each control pair is the projection of a uniform draw on the sphere in six real dimensions, with radius .75 for **Mild** and 3 for **Strong**. Use the same underlying Gaussian draws. The problem with radius 3 is the one in the theorem. The smaller radius provides an easier identification check and a separate extrapolation in control strength. A larger amplitude changes the distribution of the commands while keeping the true phases fixed.

The two starting angles appear only on the first token. Each token contains four indicators for the joint choice of held axis and channel, followed by $u,v$. Two indicators ask for one terminal coordinate $I$ and $\gamma$ sets the phase of this question. The three query features are zero elsewhere. The last input is the duration, one except on subdivisions. The target at the last token is $\sqrt2\cos(x_I+\gamma)$. Add Gaussian noise with standard deviation .2 to training answers only. Draw independent training and test trajectories. Compute responses from the supplied float32 inputs. Use extended precision on sequences longer than eight and check against double precision. Recompute any disagreement over $10^{-8}$ using 80 decimal digits before rounding to float32. This is a numerical diagnostic. It supplies no general guarantee of correct rounding.

Evaluate 256 starts at 2, 4 (ID), 8, **16** (primary), 24, 32, 48, 64 and 96 commands by taking prefixes of one independent test draw per start. Hold the terminal question fixed. Also compare one control split into two half steps, all 16 split into 32 half steps (Fine), and the other radius at four (Other) or 16 (Joint) controls. Report RMSE, zero prediction RMSE, peak error and the paired Fine discrepancy. Mask outputs and labels before the terminal question. A model qualifies if ID RMSE is below half of the ID zero RMSE. Report underfitting separately from extrapolation among qualified pairs.

## Models

Every model sees only the history through its prediction. Use the same known scalar projection in all models. The predictions before that projection are two cosine and two sine coordinates, unconstrained for general networks.

* Compare the two-block SwiGLU, GRU, Liquid, CfC, affine relaxation and gated Delta variants and a standalone GRU. Supply sine and cosine of the two starting angles once. The control and time features are shared. Also use the [earlier learned shear](../readouts/models.py) and its translation control inside the same attention trunk. They can condition the learned velocity on context. The control restricts the part of the velocity depending on the previous state.
* **Tied** learns two real numbers $a,b$ per command type. The speed is $a(u\sin x_i+v\cos x_i)+b(u\cos x_i-v\sin x_i)$. **Frozen** always computes the same expression at the starting angle. **Free** learns all four coefficients of the two trigonometric functions crossed with the two inputs. **Second** adds the corresponding second harmonics. **Phase** enforces $(a,b)=(\cos\theta,\sin\theta)$. Initialize the raw coefficients or angle at zero and multiply by four within the model, so AdamW can cover the relevant scale.
* **Tangent** and **Substeps** use the same speed as Tied. They take one or four normalized forward Euler steps on the unit circle, equivalent to moving by $n\arctan(d/n)$ instead of the exact angular displacement $d$.
* **Field** uses one width-32 SiLU hidden layer on the sine and cosine of the held angle, with separate outputs per command type for the coefficients of $u,v$. **Static** uses that network at the initial angle only.

The physical models know which coordinate moves, how time enters, and how to read the result. These priors, capacity, estimator precision and computational cost can differ. Comparisons within the general and physical groups isolate more specific mechanisms.

## Pilot budget

Each of 36 fits gets 512 AdamW steps on batches of 64, no reuse, width 32 where applicable. Use the harness defaults for scheduling, weight decay and clipping. Log every trajectory, trace, prediction and failure and replay from the saved weights. The diagnostic draw 59085 used random training labels for timing, approximately .28–2.09 seconds extrapolated per fit for training. Allow one low-priority CPU worker up to ten minutes for the pilot and ten for verification, with at most 1 GiB private storage. Check all 36 configurations first. No GPU, significance tests or original holdout.
