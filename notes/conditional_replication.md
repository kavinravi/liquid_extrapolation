# Testing a change of setting and duration in the same forecast

15 December 2026 UTC. [Pilot](settings_pilot.md) outcomes known. In the latent quadratic system, the one-seed Quadratic model reached .8213 terminal RMSE on Blind and .1543 on Open. With affine dependence on settings on Slope, Basis reached .0773 and Quadratic .4136. All 75 accepted pilot fits met the full trajectory ID threshold. Five failed a row-order invariance check in single precision. All five replayed the same failure. With stored weights the largest row difference in double precision was below $2.5\times10^{-14}$. Replacing one matrix product by an explicit sum of the 17 basis terms reduced the maximum to zero on all five checks in single precision. Keep all pilot records separately.

## Design

Use the [same measurements and training procedure](settings_pilot.md). Compare the same 20 arms, using the separate reductions in all Gaussian models, plus input-only, two-pass, four-pass and soft-read controls on Quadratic. No change to the evaluator, precision or tolerance. The [configuration](../configs/conditional_replication.json) uses 16 distinct integers sampled by NumPy default_rng(9819893) without replacement from 21000 through 21999. At every seed draw **both** new training examples and 192 independent evaluation histories. Keep all arms paired by seed and share the evaluation bank across settings where defined. Each of the 2,304 fits uses 768 updates on 32 examples of 12 tokens, totaling 679,477,248 tokens. The 44 and 52 law–seed blocks on the two CPU workers were determined from their identifiers before launch. Limit two single-thread low-priority CPU workers with CUDA hidden, 88 minutes each, two additional hours of analysis and replay, and 14 GiB of private records. Preserve failures, observed costs and exact replay. No held-back earlier tests enter the experiment.

Use the four earlier systems and two new functions of $P,c$, preserving the calibration designs. The unknown assignment of query to key is common.

* Tilt uses binary settings and rate $1.15+.29P+.13\sin(3.8P)+c(.31-.19P/(1+P))$.
* Notch uses ternary settings and rate $1.23+.17P-.22\exp(-((P-.8)/.42)^2)+c(.22+.09\sin(3.7P))-.31(c^2-.16)/(1+.4P)$. Opposite reverses the last term and Neutral omits it. For ternary data these are changes to a law that is distinguishable in training.

In addition to all the [pilot splits](settings_pilot.md), use a longer composition with three displacements separated by free holds. Start with the same Outside bank, replacing its eighth post-calibration command with an independent third displacement having the same marginal distribution as the second. Follow with the long or mild free hold as in Joint and Mild. This gives six contiguous constant-center intervals instead of at most four in training. In exact arithmetic at the same weights, four passes match the sequential model throughout training, ID and the original long test. They need not match on the third displacement, even if no more tokens are available at an intermediate center. This is a comparison with a particular iteration and says nothing about minimal depth across all algorithms.

## Comparisons

Use terminal RMSE on Joint with Mild as a guard, except as indicated. Lower is better. The following planned directed comparisons use one adjustment family. For each of the six systems compare these pairs.

* Basis against Pooled, MLP, Line, input-only Basis, two-pass Basis, soft Basis and the Transformer with the energy-dependent rotation (7).
* Quadratic against Basis, MLP, input-only Quadratic, two-pass Quadratic and soft Quadratic (5).
* The Transformer with energy-dependent rotation against the input-only and two-pass versions, SwiGLU, GRU, CfC, exponential affine and exponential feedback (7).
* Exponential feedback against exponential affine, SwiGLU, GRU and CfC (4).
* Basis and Quadratic each against their four-pass versions on **Third** with Third Mild as the guard (2).

For the **training-design** comparisons on the identical Joint and Mild test histories, compare Open against Blind for Quadratic and its four variants, Basis, Line, MLP, rotation Transformer with feedback, GRU, SwiGLU and exponential feedback (12). Verify the paired evaluation inputs and targets across designs. This gives 162 comparisons in total. Give the comparison adjusted significance only if all 16 pairs succeed on first attempts and both meet the evaluator ID threshold on all pairs. Set ineligible probabilities to one for adjustment. For control minus candidate calculate a marginal 95% paired Student interval, mean difference and two-sided sign randomization probability on all $2^{16}$ sign patterns. Use Holm across all 162. Require adjusted probability below .05, positive lower bound, improvement at least .01 and at least 10% of control mean, and no mean reversal at the guard split. Include every comparison even on a mismatch between the model and law. Report the fraction beating the zero predictor as an additional check. Re-evaluate any proposed mechanism using the actual read matrices, exact calibration inputs, subdivision, shorter forecasts, near-training settings and counterfactual signs. An advantage for a specialized model with the correct rotation geometry is a different comparison from a change to a Transformer sublayer.

[Theory](settings.md) isolates the contribution of uncertain system identity in a simpler experiment. Its uniform rates do not specify the RMSE or optimization trajectory of these fitted networks.
