# A five-command order reversal

14 December 2026 UTC. The [rank calculation](volume.md) limits a particular volume readout. Here is a different test. A single pair of five-command permutations gives an error floor **independent of the state dimension** for commuting affine recurrences with a linear readout. The scalar projection result below allows an arbitrary nonlinear function of the projection. It needs a continuum of possible drives. Both calculations use real arithmetic.

## The four histories

Use [the same actuator and transport observation](volume.md) and set every tracer concentration to one. All signs, including zero below, describe the drive. Start at rest with an empty pipe.

1. Apply zero for 17 commands of duration $1/8$. The last of these delivers unit flux. In a transport model with positive volume increments, a positive prediction there means that all subsequent intervals are past its initial front.
2. Apply drive $p=-1$ or $+1$ for eight commands of duration $1/8$.
3. Use either $P=(0,0,0,-1,+1)$ or $Q=(-1,0,+1,0,0)$ with duration $1/32$ each.
4. Query with drive zero for $1/32$. Score the mean flux over the query.

All schedules have 31 tokens and the same elapsed time. The two word orders supply exactly the same drives for the same total durations. The table shows how much changing $Q$ to $P$ changes the **last** response. The first number is for a negative prefix, the second for a positive prefix.

| Law | $d_-$ | $d_+$ | Certified error floor for affine readout | Floor with a nonlinear function of one projection |
| --- | ---: | ---: | ---: | ---: |
| Linear | −.001519 | −.001519 | 0 | 0 |
| Absolute value | +.026284 | −.020129 | .0107761 | .0092324 |
| Cubic | +.019649 | −.012256 | .0076659 | .0058416 |

This is a constructive stress test. The permutation was found by exploring small ternary words after the pilot. It was chosen for a sign change on **both** nonlinear systems. The last two columns use lower bounds computed from the endpoint separation, rounded down. The zero on the linear system means this particular obstruction vanishes.

## Any width with a single affine readout

Suppose each of the five commands $v$ updates a vector by $h\mapsto A_vh+b_v$. Assume $A_{-1},A_0,A_{+1}$ commute and the coefficients depend on the token alone. This includes diagonal input-dependent transitions of arbitrary width. A prefix may initialize the state by any function at all. At the fixed final query suppose the output is affine in the state immediately after the five commands.

The states after $P$ and $Q$ are $Mh_p+b_P$ and $Mh_p+b_Q$ for the **same** product $M$. The translation can depend on order. The predicted difference between the two orders is nevertheless independent of the prefix. Write $\hat y$ for the vector of four predictions, ordered as $(-,P),(-,Q),(+,P),(+,Q)$. With $v=(1,-1,-1,1)$ we have $v^\top\hat y=0$ and $v^\top y=d_- - d_+$. Therefore
$$
 \max_i|\hat y_i-y_i| \ \ge\ \mathrm{RMSE}(\hat y,y)\
 \ge\ \frac{|d_--d_+|}{4}.
$$
The second inequality follows by Cauchy–Schwarz with $\|v\|_2=2$. It is sharp for unrestricted vectors in that hyperplane, by orthogonal projection. For direct predictors these bounds concern only the four final responses. For a volume clock with linear rate readout, include the prefill check in the uniform error criterion, or condition the final-response calculation on having passed the initial front.

The derivation also quantifies a departure from commutation. If a final linear projection $c^\top$ follows arbitrary affine transitions and the four errors are bounded by $\epsilon$, then
$$
 \|c\|_2\,\|M_P-M_Q\|_2\,\|h_- - h_+\|_2
 \ \ge\ |d_--d_+|-4\epsilon .
$$
Here $M_P,M_Q$ are the two linear products, with the first command applied first. A large change of coordinates can move scale between these factors.

## An arbitrary nonlinear function of a single score

Suppose the readout is $f(s)$ for $s=c^\top h+b$. The state may still have any width. Assume the pre-readout scalar $s$ varies continuously with all drive amplitudes, including intermediate drives in $[-1,1]$. A monotone $f$ already fails on the four schedules because $s(P)-s(Q)$ has the same sign in both prefixes. Even for arbitrary $f$ the **uniform** absolute error must be at least $\min(d_-,-d_+)/2$ on the following larger domain.

Keep the 17 prefill tokens, the durations and the final query fixed. Allow the other 13 drive amplitudes to vary continuously. The physical query is increasing in each of these 13 inputs. Indeed the field is $g(u-z)$ for a strictly increasing $g$. Scalar comparison preserves the state order, and the query averages $1+cz$ after the front. For any ordered pair of drives with a positive true output gap, continuously move the higher-output drive vector along a straight line to the all-positive vector and the lower-output vector to the all-negative vector. The true output gap can only increase.

Assume a uniform error smaller than half both gaps. Start this deformation once with $(-,P)$ above $(-,Q)$ and once with $(+,Q)$ above $(+,P)$. Along both paths the predicted higher and lower responses must stay strictly ordered. Their scalar scores can never coincide because equal scores give equal outputs. Continuity of the scores then preserves the sign of their difference, even if $f$ itself is discontinuous. Both paths end at the same ordered pair of drives. But at their starting points the scalar differences are opposites by the affine calculation. This is impossible.

A discontinuous lookup on just four isolated schedules could avoid the latter argument. A nonlinear function receiving multiple state coordinates, stacked layers that alter later token inputs, attention, time-varying position features or genuinely noncommuting matrices can all change the hypotheses. The bound alone says nothing about their attainable error.

## Checking the numbers

The [checker](../scripts/clock_witness.py) encloses $\exp(-2t)$ between consecutive alternating Taylor sums, uses rational arithmetic with outward rounding at each state update, and brackets the cubic square root by integer square roots. For $e\ge0$ the exact step is increasing in $e$ and in the exponential factor. For negative $e$ use odd symmetry. The two states cannot cross during a common query and their separation decreases. Thus $3/5$ times their *final* separation is a lower bound on the corresponding difference of **mean** fluxes. This gives the two certified columns without numerical quadrature or evaluating an inverse trigonometric function in the proof. [All commands and endpoint brackets](../results/sweeps/clock_witness/result.json) are recorded. Run with CUDA disabled using python -m scripts.clock_witness.

The commuting-product observation has precedents. In particular [Rochau, Theorem 24(ii)](https://arxiv.org/pdf/2611.03101#page=52) uses permutation invariance of the interior of a token-local masked kernel. [Shakerinava et al., Theorem 1](https://arxiv.org/pdf/2603.01959#page=5) study finite-precision group tracking by a single diagonal layer. The calculation here uses a four-response contrast on a contractive real-valued system and a continuity argument for nonlinear scalar readouts. No priority claim.
