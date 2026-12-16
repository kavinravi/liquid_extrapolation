# When two individually useless measurements can predict a reversal

16 December 2026 UTC · [Generator and sublayers](../joint/__init__.py) · [Numerical controls](../scripts/joint_controls.py) · [Analysis](../scripts/joint_contrasts.py) · [Tests](../tests/test_joint.py)

The first [early response experiment](early_transfer.md) left two problems. An average gain over a straight line could hide systematic failures on switching devices. An affine decision with a bias was only one of many alternatives. Here we change the calibration itself. Instead of measuring one pulse twice, perform **two separate experiments** of duration .40 each, starting from rest each time. Send the same positive drive on both inputs, then in a separate run send opposite drives. Record only each final response. We pay for two trials and a reset. This is a different information budget. A later decision again starts from rest.

## A broad, exact limit

Write $C$ for the common drive response and $D$ for the differential response. On each matched quartet of test cases, including noise, the observations and correct choices at time .80 have this form.

| | Wiring plus | Wiring minus |
|---|---|---|
| Stable | $(C_s,D_+)\to +$ | $(C_s,D_-)\to -$ |
| Switch | $(C_f,D_+)\to -$ | $(C_f,D_-)\to +$ |

Each quarter is equally likely. Even knowing the system rates, knowing just one measurement leaves opposite answers equally likely. This remains true after any individual transformation of that measurement. More strongly, **any decision by the sign of $f(C)+g(D)$ makes at least 25% mistakes**, even with arbitrary functions chosen using the late answers. The two diagonal score sums are identical. All four strict signs cannot be correct. A tied score costs half. Adding a sufficiently small positive or negative constant to the scores, with equal probability, reproduces this tie cost without changing strict signs on the finite panel. Thus ties cannot improve the bound. Monotone postprocessing with a fixed threshold changes nothing. The argument permits arbitrary separate encoders followed by a linear classifier. A nonlinear function of the two encodings together can violate the limit.

This is the familiar exclusive-or obstruction. Earlier work on learned interactions includes [Hessel and Lee, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.62/) and [Liang et al., NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/575286a73f238b6516ce0467d67eadb2-Paper-Conference.pdf). The question here is whether **forecast training before the first reversal** produces such a decision in a delayed system. No novelty claim about exclusive-or, multimodal interactions or additive projections is intended.

## Matched responses

Use the four [earlier step families](crossover_transfer.md#a-matched-first-response), rates and crossings. Keep the gain $g=S(c)/F(c)$ in the switching case. In the stable case match at .40 on all four laws, including transport. Use
$$
(A_f,B_f)=(gF,S),\qquad (A_s,B_s)=(bF,bS),\qquad b={gF(.40)-S(.40)\over F(.40)-S(.40)}.
$$
Before the crossover $0<b<g<1$. The device has unknown wiring $w=\pm1$. Write $L(t)=w[A(t)-B(t)]$. Observe $C=A(.40)+B(.40)+\epsilon_1$ and $D=L(.40)+\epsilon_2$ with independent zero-mean Gaussian noise of standard deviation .005. Errors are shared across the four counterfactual cases only for pairing. Exactly match the differential signal between orders in double precision and copy it before adding noise. Pair both wirings at fixed common reading and noise. With either wiring $L(.30)$ has the same sign as $L(.40)$ and $L(.375)$. Half the devices flip by .80.

Training samples one law, order and wiring uniformly per example. Evaluate 512 independent nuisance triples with all four response laws, two orders and both wirings per draw. Use disjoint namespaces 970111 for training, 970112 for evaluation and 970113 for the rate shift. Compare the original population, both signals and their noise and targets multiplied by .5 or 2, a rate shift with slow [.8,1.1], fast [4.6,5.4] and crossing [.57,.67], and unfamiliar responses. For the latter replace $G_k(x)$ in both channels by $x^k/(1+x^k)$ at positive age and zero otherwise. Recompute both gains. The ratio $S/F=(s/f)^k(1+(f t')^k)/(1+(s t')^k)$ for positive age $t'$ is strictly increasing, so the same matching and sign conclusions hold. The response law, nuisance rates, wiring and order are never supplied.

**Design exploration.** The preceding early and crossover results influenced the choice of two simultaneous drives, matching at .40 and the scaling. On 8,192 separate triples from seed 970102 we inspected noiseless common and differential ranges and ratios at three match times and early slope projections at four spacings and two extrapolation lengths. We knew the correct late signs from the construction. In particular a clean .375 to .40 slope projected to .80 missed about 41% of switches on the three-stage law and none on the single lag. No new neural or numerical test results entered the design. The design triples are excluded.

## What is trained

The first token carries $C$, indicator zero and constant .40. The second carries $20D$, indicator one and the same constant. The common reading alone has zero expected signed target by wiring symmetry. Mask that token's forecast and target to zero. At the last token output three numbers in units multiplied by 20. Fit mean square loss. Both versions use the same cases.

* **Levels** predicts $L(.30),L(.40),L(.375)$. Every nonzero training label on a row has the same sign.
* **Slope** replaces the third coordinate by $4[L(.40)-L(.375)]$. It uses exactly the same early data. Recovery of a declining slope can be easier under this weighting.

At evaluation, replace only the last output with $\widehat L(.40)+16[\widehat L(.40)-\widehat L(.375)]$ for Levels, or the corresponding sum with four times the third output for Slope. This is an explicitly supplied constant-slope projection. The late request changes only this arithmetic. The network never receives an unfamiliar time. Evaluate against the true $L(.80)$. Level RMSE at .40 must be below half the RMS level on the original distribution on every draw. A good choice need not mean an accurate magnitude.

Use the two-block causal Transformer from the earlier experiment. Replace the last feedforward layer with feedback relaxation, affine relaxation, GRU, CfC or delta memory, or keep SwiGLU. Also test feedback in both layers, plus a two-hidden-layer MLP that sees both readings. Enforce odd symmetry in the differential reading for these eight models by half the difference of two batched calls. Also run SwiGLU, feedback, affine and GRU with no symmetry imposed. Finally run those four odd models without attention, retaining the pointwise input, residual sublayers, normalization and head. They have fewer parameters. Only a recurrent sublayer can carry the common observation to the second token in this last experiment. Even a state-independent affine transition can multiply functions of the two readings. All time steps are fixed. This experiment cannot isolate the value of an internal physical clock.

Add two non-neural fits to the Levels labels from the same training examples, augmented by reflection of $D$ and the labels. Neighbors uses the mean of the 64 nearest pairs at Euclidean distance in the two input coordinates supplied to the network. Product uses ordinary least squares on $D, D C, D |D|$. Apply the same projection. Include these as alternatives to a neural interpretation.

## Decisions before looking at scores

Primary method is **odd feedback with Levels**, attention present and the last feedforward position replaced. To establish joint use require beating the .25 additive limit on late error. To credit a capability to choose correctly before and after a possible reversal also require beating .5 on early error and beating .5 on the probability of at least one mistake at the two deadlines **separately on stable and switching devices**. Treat ties as independent fair choices. Repeat the criteria for each shift and architecture. A benefit specific to feedback requires superiority to corresponding SwiGLU, GRU and affine both on late error and on late minus early error. Require those same two gains to claim an advantage over an alternative. Only credit the recurrence alone with a capability if it passes without attention. No pooled win overrides failures of the separate criteria.

For five populations, compare all 561 pairs of the 34 methods on early and late error, their difference, the separate probabilities of at least one error and output forgone at .80. Add the four individual limit tests per method. Use one Holm family of 17,510 exact two-sided paired sign tests. The 32 training and evaluation draws are the units. Exclude exact ties, using probability one for no information or any incomplete qualification. Require adjusted probability at most .05, a majority of all draws, an unadjusted 95% paired Student interval strictly in the same direction and an absolute change of .02, or for output forgone .001 and 10% of the larger mean. Apply the same rule to losses. Keep the complete panel.

Use width 32, AdamW .003 as in the early study, 1,024 steps of batch 64, 64 warmup steps and 65,536 examples per fit. Use seeds 130834–130849 and 131475–131490, the first balanced blocks starting at or above 130801 and 131301. Use only available ML2 RTX PRO 6000 boards, 512 fits per cohort within 60 minutes plus 20 for replay. Stop on contention. Limit scratch to 40 GiB and archives to 30 GiB. Keep every update, model, input, forecast, time and board reading. Check the two numerical methods twice on one CPU thread within 25 minutes per pass. Retain their forecasts. Require exact replay of both cohorts before opening scores.
