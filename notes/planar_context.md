# Does the controller use the past commands?

15 December 2026. Intervention on all 32 trained Context models from the [pilot](planar_pilot.md). No updates to any trained weights. The networks may supply an offset during fitting even if little variation is needed by the final forward pass.

Use the following four versions of each fitted solver on all nine evaluation conditions. Preserve the reading and velocity coefficients throughout.

* **Full.** Recover the original prediction, including each token's correction. Require exact equality to every saved final reading.
* **Held.** For command $c$ at step $i$, evaluate the original controller as if all commands up to $i$ had been $c$. Preserve the initial state, all durations and token position. Switch just the controller output. Advance the physical model on the true command sequence from its own state. The controller is causal, so one evaluation per command suffices. Verify that held commands give unchanged corrections.
* **Mean.** Compute the duration-weighted mean correction, separately for each command, across all four token positions of the first 2,048 original training inputs. Add it to the two corresponding drift parameters and discard the controller. This takes the predictor back to 106 stored parameters, with the fitting cost of the larger architecture. This average needs no targets.
* **Off.** Discard the controller and keep the original drift.

Use the usual primary Switch RMSE, all other splits, ID gate and discrepancy under token subdivision. Save corrections, outputs, checkpoint hashes and an exact replay. The mean is only a simple test of dependence on state and time. A loss from switching off an internal part cannot be interpreted as a loss from training without it. This is a development diagnostic with no significance tests. Allow one low-priority single-threaded CPU worker for up to 10 minutes total, and 1 GiB of storage.
