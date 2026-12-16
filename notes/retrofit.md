# Adding a feedforward branch to an already trained Transformer

16 December 2026 UTC · [Pilot configuration](../configs/retro_pilot.json) · [Model](../retrofits/__init__.py) · [Original training](blend_forecasts.md) · [Weights and input checks](../scripts/retro_verify.py) · [Tests](../tests/test_retrofits.py)

We found that a [change of clock at inference](folding.md) cut errors on long holds by about 40% on three delayed systems. It could not compete with trained recurrent alternatives. Can a small recurrent branch learn a useful rule from the frozen model itself? We test this before considering any more simulator labels. This is an exploratory experiment. Its training seeds are a subset of those already used in both prior studies. These are small Transformers pretrained on calibration of simulated devices.

## What the branch can learn from

Keep all 48,496 original SwiGLU Transformer parameters, its 16 outputs, the prefix calculation and the Ridge solver frozen. Use a separate trained parent for each family and draw. For adaptation, create 12,288 random sequences from namespace 149703 and the original seed. Each sequence contains twelve independent command levels uniform from −1 to 1 and binary modes drawn with fair coins. Each hold lasts .35 to .48, independently. No sensor, system parameter, measured calibration, ground truth response or future target enters this stream.

Run the frozen model on the same commands with each hold split into two identical halves of .175 to .24. Use its sixteen features at the second copy as the teaching signal for each original token. The original model was trained on sequences of twelve commands. A sequence of 24 with identical consecutive copies is already a change. There is no guarantee this teacher is accurate. The student uses twelve tokens, with one invocation of each block per command. The loss is average squared error on the sixteen components. The training-only forward returns the Euclidean norm divided by four. The stored scalar training target is zero. Squaring this residual gives the loss directly. The harness counts one training token and one scalar residual per command. The teacher's two tokens are additional computation reflected in the elapsed time and energy.

At test time combine the learned command features with the **unchanged** prefix features and the original twelve calibration measurements. Use neither the teacher evaluation nor the loss branch. The repeated controls below quantify how well the teacher itself transfers.

## Changing the feedforward calculation

At the normalized input $z$ of a frozen feedforward layer, apply the residual
$$
x' = x + \mathrm{SwiGLU}(z) + \mathbf{1}_{d>.325}\,U\, f(W[z; d/.25]+b,d)
$$
where $x$ has already received its attention update. The new projection $U$ starts at zero. Each new branch has width eight. All trainable functions receive duration, including the fixed-clock feedback control. The latter fixes only the exponential step multiplier. The recurrence visits all query tokens, even ones where the final gate is shut. For a wholly ordinary history the branch makes zero contribution by construction. No future token decides whether a correction applies.

Compare linear (1,568 trainable parameters across the two blocks), SwiGLU (2,416), GRU (2,432), affine relaxation (2,400), feedback relaxation (2,392), fixed-clock feedback (2,392) and two-stage relaxation (2,400). Use the same cells as before. The two new branches use separate parameters. Test the original clock Raw and the changed clock End for all seven branches. Also insert feedback or two stages only at the first or last position with Raw. The single placements use half as many trainable parameters. Use 384 AdamW updates of batch 32 with 24 steps of warmup to .003 and the default decay, clipping and cosine schedule.

Include seven original pretrained controls on these same inputs. Also try End and Smooth without adaptation. End represents a long step by the smallest power of two copies with duration at most .325 each. Smooth instead uses a real-valued count $d/.25$ above .325. In both, divide the embedded duration by the count and use the grouped attention bias in both blocks. Raw has unit counts. All ordinary positions have count one. A change in attention alone can affect later positions even with closed residual gates there.

## Tests and exclusions

Use the first lexicographically balanced subset of eight seeds in blend_a (eight task and seed pairs per worker), and new device and command seed 149501. All 27 methods see the same 128 pairs per family. Test the [ten existing conditions](blend_forecasts.md), including Longer at .56 to .64, and two more intervals of 1.12 to 1.28 and 2.24 to 2.56. Also split those two into four and eight equal parts for direct evaluation. These use 48 and 96 query tokens respectively. Rebuild the original system parameters, verify the twelve original long readings exactly and require the finer references to agree at common endpoints within .000002. Preserve predictions at all intermediate steps. Measure RMSE, its components and the measurement-free bound as in the earlier experiment. Report discrepancy between the two presentations at common endpoints.

Separate three questions. Does a branch alone on Raw beat frozen End? Is an adaptation better than changing the clock alone on End? Does the ranking over branches actually favor timed feedback over pointwise, fixed-clock, affine, GRU and two-stage alternatives? Compare on Longer, the larger holds, the shifted rates and the combined signals. A lower discrepancy does not by itself show a better forecast. Report results for Direct separately. This pilot can nominate methods for testing on the remaining 24 training draws. It cannot establish a family-wide advantage.

Use the retrofits module when planning, running, replaying and reporting. The four original task names retain the checkpoint paths. Retain every attempt. Verify saved state dictionaries against the original files, including every frozen weight, and require nonzero updates to each new output projection. Reconstruct the adaptation inputs independently of the stored bank. Check ordinary predictions on ID and all three sequences of equal pieces against the original for every adaptation and both clock alternatives. Require a maximum absolute difference under .0001 and exact replay.

Use the four available RTX PRO 6000 boards on ML2. Allow 95 minutes per worker, 40 for verification, 36 GiB scratch and 16 GiB compressed. Stop on contention. Only compact measurements and checksums return to the local project.

## Numerical check before loading weights

The first full-size CPU input check exposed five disagreements above tolerance for Valve, with a maximum of .000004292 on one panel. The original ten-point quadrature was designed for shorter steps. For the two new long-step targets only, raise the Gauss–Legendre order to 64 and compare against the original solver applied to actual short holds. Keep the .000002 tolerance. The first ten test conditions, training commands, seed assignments and readouts are unchanged.
