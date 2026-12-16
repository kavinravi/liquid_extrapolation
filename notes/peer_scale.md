# Can unrelated short tests resolve an unknown sensor scale?

16 December 2026 UTC · [Matched reversal problem](joint.md) · [Rate and delay shifts](shares.md) · [Algorithm](../scripts/peer_scale.py) · [Checks](../tests/test_peer_scale.py)

On the same noisy pair of responses no method in the second study cleared the four decision criteria when the rates changed. We then tried comparing a device to other measurements. On a design panel of 8,192 triples per law (seed 980432), a threshold near .14 on the absolute differential divided by the common reading minimized mistakes under the usual conditions, compared with .37 for the new rates. Using a median of peer ratios suggested that a single rule could work on both. We tried several conditional medians, taking magnitudes, threshold grids, scale ranges, and estimates of risk with up to 255 reference readings using the empirical distribution on that panel. This motivated a new test and an explicit cost.

## Same two readings per device, a new information budget

Use the five simulation populations Usual, Shift, Delay, Compound and Novel from [the normalized response study](shares.md). Pick a law uniformly in its panel and independent nuisance parameters as before. Stable or switching and the orientation of the differential channel are fair coins. Write $C_s,C_f$ for the noisy common measurement at .40 under stable and switching dynamics, and $D$ for the corresponding noisy differential measurement. Errors have standard deviation .005. We know which channel is common. The early choice at .30 is the orientation. At .80 it reverses precisely for switching systems. The response laws determine this convention. The decision rule is analytical and uses knowledge of this family. We evaluate across continuous rate distributions. The symbols at .30 and .80 refer to deadlines in a separate experiment from rest.

An unknown positive gain $g$ now multiplies **only the common reading**, after measurement noise. The target observer gets $(gC,D)$, without the gain itself or any matched partner. In a batch the same gain applies to every member and may change arbitrarily between batches. This represents a discrepancy in relative instrument scales. A reference device is independent of the target apart from the population and gain. It supplies two early measurements at .40 and **no outcome**, no ID, no order, and no orientation. It costs two trials from rest. We know the peers come from the same population with balanced order *in distribution*. The peers need not be balanced in a particular batch.

## A lower bound for every observer without peers

Give this observer even the exact law, all nuisance parameters, orientation and both noise draws for this target. Keep the stable or switching bit and gain hidden. This reveals the two possible values of the unamplified common reading and fixes the observed $D$ to be the same. Choose a gain independently with $\log g$ uniform on an interval of length $L$. When the two common readings are nonzero and have the same sign, the conditional distributions of $\log|gC|$ are two uniforms of length $L$. The probability of a mistake even for the optimal decision is half their overlap fraction,

$$
 b_L(C_s,C_f) =
 \tfrac12\max(0,1-|\log|C_f|-\log|C_s||/L).
$$

Use zero as a conservative bound for zeros and opposite signs. Averaging the bound over targets gives a lower bound on average late error of **any** single-device decision under this gain prior. The worst-case error over fixed gains is at least this large too. This does not say every gain is equally hard. Even unlimited training or knowledge of this test distribution cannot improve the bound without more information about the particular gain or order. The argument uses continuous gain and exact real observations. It would not justify an assertion about a small public set of discrete gains.

Use the primary range $[1/16,16]$, spanning a factor of 256. Report also span factors 4, 16, 64 and 1024. Report the sign disagreement of the two common readings. Preserve their signs throughout. The [25% additive error floor](joint.md) holds separately for every gain and even after conditioning on peers independent of the target.

## A rule that can ignore the gain

Take the early sign from $D$. Predict a switch if $g C / |D|$ is above the sample median of this same score for **127** reference devices. Break an exact tie toward stable. The arbitrary positive multiplier cancels. Marginal Gaussian noise gives zero probability of an exactly zero differential response. Use an angle to compare ratios without dividing by small values. This uses one scalar per peer after local processing. The direction of comparison uses $C_f>C_s$ at a fixed matched pair. Neither the target's relative rank nor the median is guaranteed to distinguish the classes.

Compare medians from 1, 7, 31 and 63 peers using nested prefixes. Also test 127 peers with only the common measurement and the 127-peer ratio under prevalence changes to one quarter and three quarters switching in the reference population. Keep the target balanced. Report wrong early and late choices, and at least one mistake on stable and switching targets separately. No new long-duration response is available to any decision rule. This changes access to other units and cannot establish an architectural advantage or learning without a prior.

## Evidence before the new draws

Use 131,072 independent trials per population, with RNG namespace 980921 and population index zero through four in the order above. Within each trial average the four matched target alternatives. The same two measurement noise draws and the same independent references serve all four alternatives. A trial has one fresh triple and law for its target and 127 independent peer devices. All five populations and every sensitivity analysis are fixed here. Each outcome per trial lies in $[0,1]$. Use two-sided Hoeffding intervals with radius $\sqrt{\log(2M/.01)/(2n)}$, taking a conservative $M=200$ simultaneous means (five lower bounds, one common sign disagreement, one early error and eight policies times three outcomes per population). No independence across these means is needed.

For a shared capability require in **every** population that the upper confidence limit for late error is below .23 and at least .02 below the lower confidence limit for the single-device bound at the primary range. Require the other three upper limits below .48. Report the smallest tested reference count meeting the same criteria. A result with heterogeneous reference prevalence requires a separate pass. Limit all statements to the specified draws and their underlying synthetic populations. The confidence calculation assumes independent random draws and omits floating-point and pseudorandom-generator error.

Use one CPU thread with GPUs hidden. Keep every input, draw, decision, label and score privately with block digests. Regenerate everything and compare. Allow 60 minutes per pass, 12 GiB private storage. Release only aggregate measurements and digests.
