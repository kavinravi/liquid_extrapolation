# Estimating a hidden transport clock

14 December 2026 UTC. Development experiment prompted by the [memory calculation](delay.md) and the [actuator problem](volume.md). The earlier fixed-lag study is ongoing. Its initial full-path results on random signs were seen. The present labels and model scores have not been generated. The decision to use the material volume as an address comes from the problem. This is a test of mechanism under that prior.

## A controlled experiment

Use the three laws in the note, with $\lambda=2$, $c=0.6$, $\beta=0$ on the linear actuator and $\beta=3$ on the absolute and cubic laws. The payload is an independent fair sign. The drive is independent uniform on $[-1,1]$. The model sees the drive, payload and duration at each step and nothing else. No position, volume, speed or previous measurement is supplied. Targets are computed in binary64 on the stored binary32 commands and rounded to binary32. Each example starts with actuator zero and zero initial tracer. Independently verify response with numerical integration and material balance.

Training and ID use 24 commands at durations 12 through 20 ticks, inclusive, independently uniform, with 128 ticks per time unit. Generate controls **once per seed across all laws**. Fit by average squared error on the complete output path. ID qualification requires less than half of the zero predictor's RMSE. The [pilot configuration](../configs/volume_pilot.json) uses one fitting seed and separate evaluation draws. Train with the ordinary harness optimizer. Use a single low priority CPU thread for the pilot. Allow 60 minutes and 4 GiB of storage. Reserve the larger study for the four authorized school GPUs, subject to the existing [global budget](sweep_protocol.md) and measured throughput.

- **Twice and four times as many commands.** Divide each ID duration in two or four equal pieces. Supply new independent drives and payloads on every piece. This preserves each example's elapsed horizon and shortens the time for which an individual command is held. Fourfold is primary.
- **Unchanged controls.** Use the same fourfold subdivision but repeat the original commands instead. Reaggregate flux predictions to each original interval by averaging the four values, then compare to the coarse prediction and to the truth.
- **Longer intervals.** Double the duration of each ID command without changing the drive, payload or count.
- **Persistent drive.** At the training cadence draw one independent binary drive per six commands and keep that sign throughout each six-command block. Keep the original ID payloads and durations.
- **Longer path.** Run 96 commands at the training cadence. Match the first 24 to ID. No resets when scoring.

## Architecture controls

Use the [same two-block token model](../extension/flow.py) to compare direct prediction with SwiGLU, GRU, CfC and feedback. The other architectures estimate a positive speed, hence a cumulative volume. They share **exactly the same** shift by one volume unit and [overlap readout](../delay/__init__.py) on a history of payload commands. The time-to-volume computation is independent of that payload. The known delay, positivity, tracer linearity and access to the whole history favor this family. Its tests are conditional on those assumptions.

1. Estimate volume with an ordinary two-block Transformer built on drive and elapsed time only. Replace only the final sublayer with SwiGLU, GRU, CfC, input-conditioned affine or feedback relaxation. Apply $1+0.8\tanh$ to the scalar output. Scale the initial speed head by 0.02. Add pointwise GRU and feedback, with no attention path into the clock.
2. A pointwise two-layer SiLU network estimates speed from current drive and duration only. Its volume readout satisfies the restriction in the order test.
3. Fit low-dimensional actuator models with known unit nominal speed and dynamics family, but no observed actuator labels or true rates. Learn the amplitude and a fixed positive rate for the affine model. Allow the log-rate to depend on squared current drive in a three-parameter control. A third coefficient controls the positive strength of hidden feedback for the cubic and absolute-value models. Compare exact cubic integration against a model with the same state evolution, using only the endpoint speed for the whole command. Learn all coefficients by the same training loss. The cubic form on the absolute-value law and conversely test misspecification. Report the true simulator bound, a unit-speed clock, and a fit by direct numerical least squares as privileged checks in any replication.

For held drives, recombining the exact actuator steps preserves elapsed volume and mass. Generic recurrent models need not preserve these properties. All methods see identical sequences. A change in the number of tokens also changes attention and state evolution. The proof about affine readouts applies to the designated scalar controls only. It gives no impossibility guarantee for the full Transformer.

## Checks and interpretation

Before considering a replication, examine the order probes, the finite rank witness, the three analytical flows and gradients, causality, mass balance, full bank digests and successful replay. Exact conditional RMSE and worst tracer errors in the [note](volume.md) condition on a fixed drive and clock. Distinguish them from empirical error over a single tracer draw and from distributional generalization across drives. Report all outcomes including ID failure and the cost of solving a model with the right law. A separate replication design must be recorded before new fits.
