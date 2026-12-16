# A normalized early difference certifies the late winner

16 December 2026 UTC · [Physical model](crossover_transfer.md) · [Why the previous forecast failed](joint_information.md) · [Rational checker](../scripts/ratio_bound.py) · [Certificates](../results/sweeps/ratio_bound.csv) · [Tests](../tests/test_ratio_bound.py)

The previous method extended a short slope of the **difference** between responses. On the shifted population this missed 74.56% of switching cases even given perfect early levels. The difference mixes two effects. The shares of the two channels change, and both responses may still be growing rapidly. The following calculation removes that second effect.

## Claim and limitations

Let $C=A+B$ and $D=A-B$ be the common and differential responses. At each time take $R=D/C$. Predict the winner at .80 by the sign of

$$
 V=R(.40)+4[R(.40)-R(.30)].
$$

This is ordinary linear continuation of the normalized difference. On the family below, the sign is always correct with **margin strictly greater than .02** in these units. In particular, perturbations of the two ratios by at most $1/450$ each cannot flip it. A common positive multiplier on the two channels can depend arbitrarily on time and device. It cancels at each time. The result does not require the forecaster to know the specific rates, stage count or delay. The argument also works if the two channel labels are exchanged, by negating every score.

This is a statement about clean early *ratios*. With only the last noisy pair from the [joint calibration experiment](joint.md), those ratios must be estimated. The earlier sum was absent from the old targets. The theorem gives no guarantee on those estimates, especially if the sum is small. It says nothing about the final amplitude. We found this coordinate after examining the failures, exploring log slopes and normalized responses on design seed 976632. A test of learning the ratio must use new draws and disclose its extra training signal.

## Family

Take one, two or three identical stages in each channel, sharing a delay $d\in[0,.20]$. Write $F(t)=G_k(f(t-d))$ and $S(t)=G_k(s(t-d))$ for $t>d$, where

$$
 G_k(x)=1-e^{-x}\sum_{j=0}^{k-1}x^j/j!.
$$

Use **any** slow rate $s\in[.8,2]$ and fast rate $f\in[2.8,5.4]$, independently. The rates need not belong to the same previous study. On stable cases let $(A,B)=(F,S)$ up to a common positive multiplier. On switching cases let $(A,B)=(gF,S)$ with $g=S(c)/F(c)$, $.43\le c\le .67$. This includes the previous matched stable gains and adds intermediate delays and combinations of rates. All early responses favor A. At .80 the stable case favors A and the switch favors B.

## Proof

For $x>0$ the step is positive. Its logarithmic sensitivity to scale is

$$
 L(x)=\frac{xG_k'(x)}{G_k(x)}
     =\left[\int_0^1 v^{k-1}e^{x(1-v)}\,dv\right]^{-1}.
$$

The identity follows by substituting $u=xv$ in the integral of $G_k'$. The integrand increases strictly almost everywhere, so $L$ decreases strictly. For a fixed pair of ages $0<a<b$, $G_k(ra)/G_k(rb)$ increases with rate $r$, since its log derivative with respect to log rate is $L(ra)-L(rb)>0$. Likewise $F(t)/S(t)$ decreases with age $t-d$, establishing the late choices above and monotonic increase of this ratio with delay at a fixed time.

Let $q=A(.30)/B(.30)$, $p=A(.40)/B(.40)$ and $\rho=q/p$. All exceed one. Substitution in the decision gives

$$
 V=\frac{q-1/p-9(\rho-1)}{(1+q)(1+1/p)}.
$$

For fixed delay, $p,q,\rho$ increase with $f$ and decrease with $s$. For stable cases this is immediate for $p,q$. For switches, write $q=[F(.30)/F(c)]/[S(.30)/S(c)]$, with the same expression at .40 for $p$. Apply the age-ratio calculation above. The factor $g$ cancels from $\rho$ in both cases, leaving $[F(.30)/F(.40)]/[S(.30)/S(.40)]$. For switching cases $p,q$ also increase with $c$. Upper bounds on these two quantities need only the latest crossing .67.

For a rectangle of rates and a delay interval obtain lower and upper bounds at opposite rate corners as justified above. At each corner, bound every $F(t)/S(t)$ by its values at the two delay endpoints. Divide interval endpoints in opposite order to enclose ratios. This last step does not assume monotonicity of the ratios of ratios in the delay. Subscripts $-$ and $+$ denote the resulting lower and upper endpoints. Accept a box only if the following bounds both exceed .02.

* Stable uses $[q_- -1/p_- -9(\rho_+-1)]/[(1+q_+)(1+1/p_-)]$ for $V$.
* Switch uses $[9(\rho_- -1)-q_+ +1/p_+]/[2(1+q_+)]$ for $-V$. Here use the switching upper bounds at .67 and $1+1/p\le2$.

In accepted boxes both numerators are positive. Dividing them by upper bounds on the positive denominators is conservative.

The checker uses exact rational arithmetic. With $P$ the partial sum of $e^x$ through degree 32 and $0<x\le4$, the remaining positive terms sum to at most $(x^{33}/33!)/(1-x/34)$ by comparison with a geometric series. Substitute the lower and upper bounds into $G_k$ and round **outward** to multiples of $10^{-14}$. There is no dependence on floating-point transcendental functions for acceptance. Divide the delay range into 32 equal closed intervals. Bisect each rate rectangle along its longer side until accepted. Check total area $3.12$ in every slab. This gives 4,464 boxes for one stage, 4,072 for two and 5,892 for three. The exact minimum fractions over accepted boxes are in the table. Run python -m scripts.ratio_bound from the repository root.

## A counterexample outside the family

Use $G(x)=x^3/(1+x^3)$ instead, with $f=4.6$, $s=2$, no delay and equal gains. The true normalized difference is always positive at positive times. Yet $R(.30)=.60614$, $R(.40)=.43577$ and the forecast is $-.24572$. The true value at .80 is $+.09896$. This is one of the alternative shapes used in the joint experiment. Test it separately.
