# Where to anchor a learned power

15 December 2026 UTC. Fixed during the [development pilot](signed_pilot.md), after the first four systems. The scalar filter with a freely learned power on Curve fitted .713, .726 and .731 to true values .425, .5 and .575. On its .425 task, fixing the exponent at .5 gave terminal RMSE .0914 on Weak and learning the exponent gave .2241. Mix at .425 gave an exponent estimate of .711. This happened despite supervision at **both** training durations. The pilot is excluded. Test the following explanation on fresh seeds and banks.

## Parameterization experiment

Consider the same evidence law with a different duration $h_*=2^\beta h_0$ used to define the units of the learned coefficients,
$$
 \Delta=S \widetilde\phi \sqrt{h_*}\,(h/h_*)^{\widehat p}
      = S\big[2^{\beta(1/2-\widehat p)}\widetilde\phi\big]\sqrt{h_0}(h/h_0)^{\widehat p}.
$$
Every $\beta$ gives **the same family** of functions and every starting network is identical at $\widehat p=1/2$. The reference duration changes which gradient can update the exponent. Holding $\widetilde\phi$ fixed, the derivative in the power is $\log(h/h_*)\Delta$. With $\beta=0$ only the upper duration contributes. With $\beta=1$ only the lower duration contributes, with the opposite sign. Early in training the model must also increase the norm of its small initial score. The exponent can be used as a surrogate for that norm. Choosing $\beta=1/2$ gives the geometric midpoint, with opposite signs for the two durations. This need not cancel the scale gradient if the conditional losses differ. A second treatment multiplies the effective score coefficients by four and divides their initialization by four, preserving the initial function. This changes their step size in function space and can also change gradient clipping. The optimizer and training examples do not change.

Retain all 16 [pilot arms](signed_pilot.md#architecture). Add ten scalar variants. Pivot and High use $\beta=1/2$ and 1 respectively with feedback strength $c=1$. Fast, Fast Pivot, Fast High and Fast Fixed use the rescaled coefficients with $\beta=0,1/2,1,0$ respectively. Fast Fixed keeps the exponent at .5. At $\beta=1/2$ with the original coefficient scaling, also compare linear memory, soft feedback ($c=.5$), strong feedback ($c=2$) and learned strength with Pivot. All scalar arms have 37 to 39 trainable parameters. Compute measurement errors after converting the scores back to $h_0$. Check the function equivalence on an arbitrary exponent with transformed weights and the vanishing derivative at either endpoint anchor.

## Tests

Use the [six generating laws, same splits and training](signed_pilot.md#six-laws). Do not expose the fitted measurement, anchors or rates of another model to any arm. Measure the ID gate on the ordinary grid. As in the [timing replication](innovation_replication.md#planned-comparisons) test Weak terminal posterior RMSE paired by seed, with Mild as direction guard. Also test each gain in RMSE minus its ID counterpart. Use these directed comparisons per system.

* Pivot against each of the 25 other models.
* Late Feedback against late Linear, Disk, liquid, GRU, fixed scaling and early Feedback and SwiGLU. Late liquid against late GRU (8).
* Direct liquid against GRU. Direct Feedback against liquid, GRU and SwiGLU (4).
* The original scalar with $c=1$ against its linear, soft, strong, learned and fixed-power variants and High (6).
* Fast Pivot against Fast, Fast High and Fast Fixed (3). Each of Fast, Fast High and Fast Fixed against its corresponding slower arm (3).
* Pivot with learned strength against the corresponding soft and linear versions (2).

Use one Holm correction for $6\times51\times2=612$ tests, exact two-sided paired sign randomization and marginal paired 95% Student intervals. Require all 16 first-attempt pairs to pass ID or assign probability one. Require an adjusted probability below .05, positive lower endpoint, gain of at least .01 and at least 10% of mean control error, with nonnegative mean gain at Mild. Require also a positive lower bound, adjusted probability below .05 and gain of at least .01 on the difference for a larger-than-ID effect. Report power, strength, rate, measurement error, sign loss and other grids descriptively. These six tasks vary two laws and three powers. They do not provide six independent tests of a general architecture advantage.

## Runs

Use [the full configuration](../configs/signed_replication.json). NumPy default_rng(202612151) drew groups of 16 distinct seeds from 33000 through 33999 inclusive. Take the first group with 48 task–seed combinations per worker and six through ten per task per worker using the harness hash. This was draw three. Use two low-priority single-thread CPU workers, GPUs disabled, each with 82 minutes for 1,248 fits. Allow 50 minutes further for reporting and replay and 40 minutes for checking regeneration and measurements. Reserve up to 18 GiB in local private storage. Save all attempts, labels, draws, per-token losses, weights, predictions and evaluation checks. Keep the device constant within this panel. The pilot took about 50 seconds per 16 models on one worker.
