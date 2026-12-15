# Testing the sign of the first response

15 December 2026 UTC. The [precision checks](displacement_precision.md) on the [displacement replication](displacement_replication.md) found 54 joint failures of attention and ID. They all had an initially negative first-pulse secant, a positive initial loss derivative in the direction of increasing the true key score, and a negative final secant. A further 102 learned the correct key despite both adverse initial signs. The goal here is to intervene on that association. This exploratory test changes no previous decision.

For a positive initial displacement $c$ from rest, the true position at the end of a pulse is $c(1-\cos\theta)$ for conservative rotation, and $c(1-e^{-dt}\cos\theta)$ with damping. So the first measurement has the command's sign except for the possibility of exact cancellation. At initialization the attention has to learn an unknown permutation from position loss. With a flipped response, that loss can initially push the correct weight down.

Use the 16 existing line systems and exactly the same histories, stages, labels, optimizer and initial seed as before. Use the same six Transformer sublayers. Run the following four conditions. Each has the same parameter count within a sublayer. The originals are fitted again on CPU to control for different floating-point training on ML2.

* **Centered** is the original model.
* **Flip** probes the untrained motion on two pulses, commanding .5 and −.5 for time 4/3 after the four zero-duration entries. Negate just the final linear weight and bias if the positive pulse gives the lower response. No training data or key required. Check that pairs where the sign is unchanged give identical predictions.
* **Zero** initializes that linear head and its bias to zero. This makes the gradient on the read zero on the very first update. It needs no sign information.
* **Skip** adds the retrieved command to every output, both in training and in evaluation. This changes the initial derivative with respect to the learned command explicitly. The terminal command on all releases is zero.

Study 384 fits. The outcomes are ID success, number of correct keys, learned weight on the intended key, first and final secants, and the third short and long errors. Report matched per-trial changes, including harms to any previously successful fit. Check against zero on the final release. The interventions are motivated by known seed outcomes. No confirmatory test on these seeds. Allow 90 CPU minutes for training and 30 more for replay and diagnostics on one low-priority thread with GPU visibility disabled and 4 GiB of storage.
