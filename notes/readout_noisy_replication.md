# Trading the number of terminal changes for their duration

15 December 2026. [Pilot design](readout_noisy.md) · [Information calculation](readout_suffix.md)

Use all 96 new draws 52101 through 52196 with the unchanged pilot procedures. Each draw has one independent set of nuisance parameters, training starts, times, noise and Switch test inputs. The five sensor amplitudes, binary and continuous versions, 19 command designs, two signs and every method reuse the corresponding variables. No repeated case, sign, clock, sensor setting or fitted method is an independent statistical unit. The explicitly excluded pilot (51991) showed that four terminal changes could remove a sign error for binary hypotheses yet leave one continuous speed with the wrong sign. It cannot quantify the frequency of either event.

## Estimands

The main endpoint is mean squared error of the **reading**, against the noiseless response to the Switch schedule. Use speed MSE as the second endpoint. Pool the two signs equally by arithmetic mean **before** taking differences within a draw. For the overall method comparisons use an equally weighted mean over all 95 combinations of terminal design and sensor sensitivity after averaging signs. Keep sign-error rates, worst test cases, Gaussian known-hypothesis probabilities, timing and other conditional results descriptive. The oracle controls know all the nuisance parameters including the sensor.

Use the following 32 comparisons, for both endpoints in one family of 64 tests.

* Profile against Moment and against Oracle for each speed class. For binary speeds also compare Soft against Profile, Half and Bayes. For continuous speeds compare Profile against Rounded. This gives eight method comparisons.
* Use Profile in each speed class for 12 design comparisons. With zero second mode compare each of $(m,b)=(4,1/2),(64,1/8),(1024,1/32)$ against no terminal changes. Denote these three designs by A, B and C in that order. All have $m b^2=1$. Compare B against A, C against A and C against B. Also compare 64 changes of length $1/2$ against four of that length and 1,024 against 64 of that length. Finally compare each of the four positive sensor amplitudes with zero under the unswitched design. The theory gives orders and allows constant factors differing across designs with equal $m b^2$.

Use control minus candidate. For each endpoint report all paired differences, marginal 95% Student interval of their mean and the two-sided exact sign probability conditional on nonties, using probability one on all ties. Apply Holm across 64 tests. Require all draws complete, adjusted probability at most .05, a strict majority of 96 in the indicated direction including ties in the denominator, the marginal interval strictly in that direction, and a mean benefit at least 10% of the larger mean. There is no ID qualification in this estimation experiment. Results here do not establish asymptotic exponents. In particular a lack of detected difference cannot establish equivalence.

Retain all 182,400 fitted or reference scores, 18,240 paired information checks, raw arrays and training-only estimator traces. Regenerate and compare every non-timing quantity exactly. Allow two low-priority single-thread CPU workers for at most 35 minutes each including replay and 3 GiB private space. No GPU or held-out benchmark.
