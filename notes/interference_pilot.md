# Can a change in distant coincidences reveal feedback?

15 December 2026 UTC. A single-seed pilot on [the three-coefficient system](exchange_identification.md). The three additional rate inputs are the squared magnitude of a held coordinate in the model's own motion, a linear power scan that drops interference, and a one-step memory of the most recent pulse at a switch. The rotation itself uses the held coordinate in all structured arms. The coefficients in this pilot are $(.6,.35,-.55)$ in that order. There is no additional phase shift or saturation. Only the simulator sees the coefficients.

## Calibration

Each history begins with six repeats of one bit and ends with its opposite. Choose the first bit uniformly. Give the coordinate first selected angle $\theta/(\pi/2)$ drawn as a uniform number in $[-.7,-.3]$ plus a fair bit, the spectator angle 1 in the same units and auxiliary coordinate zero. Provide these two angles and a start marker at step one, zeros thereafter. Give each bit, read fraction and return time in quarter turns as before. Collect the real part of $zv$ after each return except the last, which is observed at its midpoint. Corrupt every training position independently with Gaussian noise of SD .05. Use fresh noiseless observations at test. All returns are nominal except exactly two of the first six. Both have the same short duration $\arccos e$ with $e$ uniform on $[.12,.18]$.

For general even $k$ the repeated command numbers run from 1 through $k$. Group the histories four at a time. Share bit, angle and pulse magnitude within a group. Independently shuffle each group and hold these shuffles, all random variates and all noise draws constant across the designs.

* **Blind** uses $(1,k),(2,k-1)$ twice each.
* **Cross** uses each blind pair once and $(1,k-1),(2,k)$ once each.
* **Random** samples two different positions uniformly and independently of other histories, even within groups.

Blind and Cross have identical multisets of consecutive input windows at **every offset** through length $k-3$, at fixed values of the conditioning variables. This includes angles, read fractions, times and bits. The short returns cancel for Blind. For half the Cross examples they reinforce. Consequently no history in Blind identifies the state coefficient. In Cross all three coefficients become identifiable. The input matching makes no claim about label equality across designs. The training outputs are precisely what should distinguish them.

## Models

Use three shared rate coefficients, state alone, memory (power scan and local), power scan alone and local alone. A coefficient is four times a free scalar initialized at zero. Also test all five width-32, two-block, four-head Transformer trunks from [the previous pilot](exchange_pilot.md) with the following heads.

* Ordinary direct prediction. Fit all positions from the command history.
* A neural controller emits three coefficients $1.2\tanh(\mathrm{head})$ at every position, with read fraction fixed to 1 as a network input. The actual sensor uses the commanded fraction. Feed the coefficients into the physical update. For the scan control mask only the state coefficient after the head. Keep parameters and initialization fixed for the matched pair. This control can still learn to infer interference from inputs, and the direction in the motion equations is unchanged.

Train every arm on 512 batches of 128 independent histories conditional on their groups, 32 warmup updates. Use AdamW with the harness defaults. All 20 arms see the same histories. The shared equations give a substantial advantage over direct prediction. Primary comparisons within a structured pair remove only the state coefficient. Through the first switch a closed expression speeds up the common calibration calculation, checked against arbitrary schedules and gradients. Use binary64 for the rotations and binary32 for inputs, network, loss and outputs. Blind histories keep the active power exactly one through the switch to avoid a numerical gradient in a direction the design cannot identify.

## Tests

Seed 19601 for training, 984113 for tests. Score 256 histories on each split, including ID, the three designs on fresh cases and Cross with $k=24$. The main generalization task starts two fresh independent angles uniform on the circle and uses **eight fresh independent bits**, every duration independently changed with cosine uniform on $[.28,.48]$. Observe at the end of each return. Use terminal RMSE. Also test lengths 2, 4, 16, milder changes on the calibration interval, all nominal at 16 and a six-repeat command with changed timings, arbitrary angles and the same final probe. Require ordinary harness checks, full replay, and path RMSE below half the target RMS on ID. Separately examine fit to the component away from zero rate coefficients. This is important because a large part of the output is already known in the structured arms.

No comparisons on these 60 fits will be treated as independent tests. Retain all inputs, labels, losses, outputs, failures and fitted weights. Allow one low-priority local CPU thread with CUDA hidden for up to 45 minutes for fitting and 20 for verification, 3 GiB.
