# Can short validation histories choose a model for a new duration?

15 December 2026 UTC. Defined while the [neural replication](signed_replication.md) was running and after inspecting the [statistical development panel](signed_reference.md). The latter gave a mean terminal RMSE between .0137 and .0179 for Joint at 256 steps and between .0112 and .0661 for Half. Some individual neural scores are visible. Generate **new** validation and test data. No adjustment to a fitted parameter, test draw, choice of length or candidate roster in response to validation or test outcomes.

## Candidate libraries

Within each of the six signed tasks and each of its 16 seeds, use the 16 scalar recurrent fits trained on sign loss. They have the same basis and at most 39 parameters. As a second library include all six statistical algorithms as well. This tests whether the gain comes simply from making Joint available. Among the six algorithms four share a discontinuous, cellwise measurement. Omit models whose timing depends on an attention context, because the [short validation method](short_validation.md) requires the effective measurement at a supplied duration to be independent of the other readings. Keep the less successful fits. Load all scalar coefficients exactly from the exports. Compare their outputs in binary64 to the corresponding whole trained networks in binary64 and check their score moments, clock and strength. Reuse calibration data only within a validation draw.

## Additional observations

Each bank consists of short labelled records with the same law as training. Independently for each of eight validation repetitions use NumPy default_rng([34041, training seed, system index in code order, repetition]) with repetitions numbered 0 through 7. Use 16,384 records of length 16, alternating the two durations by record, starting with the lower duration. Draw the whole array of flip uniforms first, then the three arrays for $U,V$ and polarity in [pilot order](signed_pilot.md#six-laws). Use binary32 readings as in training. Use nested prefixes with $N=4{,}096,\ 16{,}384,\ 65{,}536,\ 262{,}144$ labels. $N$ counts all validation labels, additional to the 393,216 training labels.

For the terminal tests take $n=16,256,4096,16384$ equally spaced steps over one time unit. Each bank uses 64 histories with independent draws across lengths and seeds. For each bank of 64, use NumPy default_rng([34043, training seed, system index, n]) and the same order of drawing the two sets of uniforms. Use the continuous ideal coordinates in binary64 and no new sensor transformations. The labels and true posterior are for scoring only. The measurements have fixed power through the experiment, with $|(p-.5)\log(nh_0)|\le .52$ on these grids.

## Selection rules

Choose within the relevant library in fixed configuration order. Only the last two rules below use extra knowledge of the true parameters. A third, unattainable reference gives the best single candidate in each test bank as a diagnostic of the selection gap. Ignore test values in each of the five rules.

1. **Short.** Use mean squared error to the sign at all positions over all available validation histories.
2. **Transferred.** In each duration use the first half of its histories to estimate the power by the [weighted equation](weighted_clock.md) with the local projections of the statistical follow-up, and the lower-duration flip rate by the same count method. Use the other half of the lower-duration observations for the validation loss in the [selection argument](short_validation.md#choosing-from-a-library). These are a quarter of the $N$ labels. For a model with measurement $\phi_j$ at base time, power $p_j$, rate $r_j$ and strength $c_j$, set $L=\log(nh_0)$. Minimize
$$
 \operatorname{avg}\left(S\theta-\tanh\!\left(\sqrt{h_0}\exp[(p_v-p_j)L]\phi_j(X)\right)\right)^2
   +\frac{(r_j-\kappa_v)^2}{64}+\frac{(c_j^2-1)^2}{128}.
$$
Use the rate and power estimates $\kappa_v,p_v$. The penalties put parameter changes on the scale of the short-duration response. These fixed constants are a choice for this study. The comparison bound does not set them. Use the [.25,.75] power interval on all grids. For these finite grids one may take the validation projection range wide enough to contain this entire interval.
3. **Assume half.** Same rule with the validation power set to .5. Keep the same rate estimate and held-out group.
4. **Clean short.** Use the exact conditional mean of the sign computed at each short-history query on the same validation inputs. This tests a noiseless ID metric available to the simulator.
5. **Given clock.** As in Transferred with true rate and power. It still has to recognize the best measurement from noisy short labels.

The calibration sample does not use any long histories. The theory motivates a comparison up to constants. Even with known power the short-data criterion need not rank finite-risk candidates correctly.

## Evaluation

Preserve all draws, every short prediction, every score and choice, clock estimates, terminal outputs and targets. Report the mean of the squared terminal posterior error over histories, then repetitions, then 16 model seeds per task. Use paired comparisons of Transferred with every other rule and the test minimum, with ordinary 95% Student intervals over those 16 means. Also give sign loss, choice frequencies, the best fixed arm, the effect of validation size and where errors increase. Report all lengths and tasks. Repetitions do not multiply the number of independent test blocks. This is a diagnostic comparison without selection by significance. Use no feedback from these results to tune the five selectors.

Allow a single low-priority CPU thread with GPUs hidden for up to 85 minutes and 65 GiB of local artifacts. Verify on an outside seed before starting and store content hashes. Keep results of procedures using privileged information separate from the feasible choices.
