# Can the controls be stored as a few bits?

15 December 2026. [Analysis](mixing_grid.md) · [Pilot code](../scripts/mixing_grid.py) · [Shared scoring protocol](mixing_active.md)

Repeat the 16-command cap from the earlier experiment with 4,096 and 32,768 noisy readings. Again use 1,024 random test words per system through length 192, paired for all methods. Every training policy uses 47,776 or 379,328 command tokens. Every fit has to learn the four unknown phases from noisy scalar labels. There are 26 policies at each budget.

* **Adaptive** and **Spread** reproduce the unrestricted policies in the preceding study on new data.
* **Snap** rounds each component of the evolving phase estimate to a grid of $2^b$ angular centers. Use this estimate throughout a word. Recompute it after each length.
* **Track** simulates the nominal path using the current estimate. At each command round the **sum** of its predicted held angle and the corresponding phase estimate. All commands are fixed before the path runs. The actuator never provides information during the sequence.
* As diagnostics, **Reset** uses the two-bit Snap center and an exact initial position offset. **Prefix** sets that offset in the estimated system using two extra commands with real-valued strengths, counted against the cap. At lengths one and two it uses two-bit Track. The two additional control options might be expensive or impossible in a real system.

For Snap and Track test $b=2,3,4,6,8,12,16,20,24,28,32$. Both use fixed reset zero and command magnitude three after the eight initial unit-strength calibration experiments. Use signed sine or cosine at the terminal angle for all grid treatments, rounding the predicted output angle to the nearest multiple of $\pi/2$ before choosing the sine offset. The continuous policies use just sine. Track and Snap thus differ only in the choice of centers within a word and its downstream consequences, with equal alphabet size. The actuator executes commands precisely. There is no limit on the precision of the sensor report or the controller's stored estimate. The numerical implementation uses double precision for fitting and compares two precisions for forecast loss. This pilot uses all lengths sequentially, without the optional stopping rule in the proof.

At timing seed 59385 and the larger budget, two-bit Track and Snap gave wrapped phase errors of $2.65\times10^{-10}$ and $1.65\times10^{-7}$. The unrestricted Adaptive fit gave $3.59\times10^{-11}$. Record the pilot at 59391 with no statistical tests. Use one low-priority CPU thread for at most five minutes including replay, with .2 GiB of private storage. No GPU. This is a synthetic development study.
