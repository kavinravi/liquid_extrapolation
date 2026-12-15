# What can noisy signs tell us about a long prediction?

A repeated switch can amplify a tiny input difference. This makes forecasting hard. It also lets us keep the state close to rest while detecting tiny errors in an earlier response. The following result uses the [same nonlinear system](resonance.md) for both purposes. The controller receives just the sign of position with bounded sensor error. The only pulses it can send are signed eight-bit integers in units of $h=1/128$.

**Result.** In the exact dynamics, 924 adaptive bits determine three binary64 coefficients over the entire prescribed box. In a specified class of fixed experiments, the same number of bits leaves two possible systems that have terminal positions more than 0.189 apart on a common 131-command test. The fixed-experiment bound allows perfect measurements. The adaptive result allows every sign decision to have a different threshold error of magnitude up to $1/512$. The statements assume the equations are known, the learner has no access to a seed and the actuator is exact. They concern worst-case information. They give no general superiority result for a trained model.

[Protocol](bit_protocol.md) · [Decoder](../scripts/sign_decoder.py) · [Simulator and measurements](../scripts/sign_feedback.py)

## How the controller works

When the velocity is zero, taking modes $i,0$ with no first pulse leaves the velocity zero again. Before adding the second pulse the new position is
$$
F_i(x)=-a_i x/\sqrt{1+b_i x^2},\quad
(a_0,a_1)=(D,G),\qquad
b_i=\eta (G/D)^{i-1/2}(1+a_i).
$$
The parameter ranges are $D\in[0.50,0.65]$, $G\in[1.25,1.5]$, $\eta\in[0.35,1]$. In particular $0<b_i<4.34$. Use four responses $F_i(x)$ at $i=0,1$ and $x=1/8,3/8$. Take a sign reading to be the sign of true position plus an unknown error of magnitude at most $\tau=h/4$. Either answer is allowed at a tie.

For each response use the specified seven [bisection comparisons](bit_protocol.md) from rest. If the current endpoints are $a,c$ in integer units, then $-F_i(x)$ is between $ah-\tau$ and $ch+\tau$. This holds initially since $|F_i(x)|\le9/16=72h$. Both branches preserve the inclusion. At the end $c-a\le1$. Replay from rest with final pulse $ah$. Write the resulting position as $r_0=F_i(x)+ah$. Thus $|r_0|\le h+\tau$.

Read the sign $s_j$ of the current position with possible error. Apply a pair of modes $1,0$ with pulses $0,h s_j$, giving
$$
r_{j+1}=F_1(r_j)+h s_j.
$$
All positions at these boundaries satisfy $|r_j|\le R=h+1.5\tau=11/1024$. A wrong sign requires $|r_j|\le\tau$ and so implies this bound at the next step. With a correct sign the next magnitude is at most $\max(h,1.5R-h)\le R$. The comparison threshold stays fixed. The dynamics perform the amplification.

## Why every compatible system has nearly identical coefficients

Suppose two laws generate the same bits, each with any admissible errors. They receive identical commands. Let $\delta$ be the maximum difference in their four true direct responses. The [conditioning calculation](excitation_bound.md#proof) bounds the largest difference in the three parameters and both $b_i$ by $12000\delta$. For the growing map we need tighter constants.

For $i=1$ the magnitudes of the two derivatives of $(x/y)^2$ with respect to $y$ are at most 9.04 and 5.58, respectively. This follows from $2(1+4.34x^2)^{3/2}/(x\cdot1.25^3)$. The affine intercept and slope of $(x/F_1(x))^2$ against $x^2$ are $p=1/G^2$ and $q=b_1/G^2$. Their differences are bounded by $(9\cdot9.04+5.58)\delta/8$ and $8(9.04+5.58)\delta$. Because $p\ge4/9$, this gives
$$
|\Delta G|\le19\delta,\qquad
|\Delta b_1|\le380\delta.
$$

Throughout $[-R,R]$, the derivative magnitude of $F_1$ is at least $1.25/(1+4.34R^2)^{3/2}>1.248=\lambda$. At a fixed input the coefficient change in this map alters the response by at most
$$
K\delta,\qquad K=0.205>19 R + (3/4)380 R^3.
$$
This uses the separate partial derivatives with respect to $G$ and $b_1$. For two trajectories with common feedback bits their difference $d_j=|r_j-r'_j|$ therefore satisfies $d_{j+1}\ge\lambda d_j-K\delta$. Take the probe for which $d_0=\delta$. With $d_N\le2R$,
$$
\delta\le \frac{2R\lambda^{-N}}{1-K/(\lambda-1)}.
$$
For $N=224$ the implied bound on all parameter differences is below $4.2\times 10^{-19}$. The smallest spacing of binary64 values anywhere in these three ranges is at least $2^{-54}$. Hence at most one binary64 triplet can generate the observations. The actual one is feasible. Each probe costs $7+224$ bits. Four probes give 924 bits. More generally, parameter uncertainty for real coefficients decreases exponentially with the number of bits.

This proves uniqueness. It does not assume the numerical decoder always attains the bound. The [decoder](../scripts/sign_decoder.py) starts with $[-R,R]$ at the end, subtracts each known pulse and propagates backward through $z\mapsto-z/\sqrt{G^2-b_1z^2}$. Monotonicity locates the extremal corners of $G,b_1$. Integer square roots round out to a grid with 112 fractional bits. Intersect with the sign constraint at each step. The two $i=1$ probes refine the bounds on $G,b_1$ through the affine fit. The two $i=0$ probes determine $D,b_0$ and the two expressions for $\eta$ constrain it further. A certificate requires exactly one representable value in each interval. The experiment checks it against the hidden coefficients.

## Why a fixed collection of signs can leave a large prediction error

Restrict experiments to a reset, a fixed initial position, one pair of either type and any number of growing pairs. Pulses are allowed at the pair ends. Read signs at pair boundaries. Allow arbitrarily many independent resets, arbitrary fixed pulse choices and arbitrary fixed thresholds, with a total of $m$ bits. For the lower bound even zero sensor noise suffices. All test inputs must be fixed before observing any response. This is the same class of trajectories used above. A design with other mode sequences, internal velocity measurements or more expressive comparisons is outside the bound.

Use the physical slice
$$
G=11/8,\qquad D=t^2,\qquad \eta=t,\qquad 23/32\le t\le51/64 .
$$
Here $b_1=(1+G)\sqrt G$ is constant. The map $F_1$ is independent of $t$ and strictly decreasing in its input. For $F_0$ the dependence on $t$ is monotone for each fixed initial position $x$. Indeed, putting $c=1/\sqrt G$,
$$
F_0(x)=-\frac{Dx}{\sqrt{1+cD(1+D)x^2}},\qquad
\frac{\partial F_0(x)}{\partial D}=
-\frac{x(1+cDx^2/2)}{(1+cD(1+D)x^2)^{3/2}} .
$$
Each later boundary position in a fixed script is a monotone function of $t$. Thus each bit introduces at most one cut of the interval, including any deterministic tie convention. Jointly $m$ bits distinguish at most $m+1$ contiguous classes. In contrast an adaptive script can make different cuts in each surviving class. With $r$ fixed batches of sizes $m_j$ and feedback between batches the same proof gives at most $\prod_j(m_j+1)$ classes.

For an exact finite count, take every $t$ in this interval on the $2^{-26}$ grid. All three coefficients are exactly representable in binary64. There are $5\cdot 2^{20}+1=5{,}242{,}881$ choices. At 924 fixed bits some class therefore contains at least 5,668 adjacent choices. Even with unlimited command length, identifying every one of these systems with a fixed design requires at least 5,242,880 bits.

### One input makes the ambiguity matter

Take the two extremes $A,B$ of that class. The derivative of $F_0(3/8)$ with respect to $t$ has magnitude above 0.4 on the slice. Start both systems at $3/8$ and apply the first type of pair. Use the compensating pulse for $A$ computed by its seven comparisons. For the next 64 cycles precompute a word from $A$'s noiseless feedback bits. **The word is fixed and identical for both systems.** It uses no test-time response. The construction may depend on the pair, as is appropriate for a worst-case prediction test.

System $A$ stays inside $[-R,R]$. While $B$ stays in $[-0.2,0.2]$, their separation grows by at least 1.16 per cycle since $F_1$ is identical and its derivative magnitude there exceeds 1.17. Remaining in that interval for all 64 cycles is impossible since
$$
0.4\,(5668-1)\,2^{-26}\,1.16^{64}>0.45>0.2+R.
$$
After leaving it, $B$ stays outside because $|F_1(0.2)|-h>0.2$. This gives a single $3+2\cdot64=131$ command prediction with separation at least $0.2-R>0.189$. Its worst-case absolute error and equal-prior RMSE for a common prediction are at least $(0.2-R)/2>0.0946$. The claim is conditional on the two possible laws. It does not give an average error for random laws.

## The location of noise matters

Suppose instead that an error up to $\kappa\le 2^{-42}$ is added to the state after each command **pair**, including each calibration pair. Use $R'=R+\kappa$. Initial error can reach $h+\tau+2\kappa\le R'$. The sign-feedback invariant proof still holds with $R'$, and the same derivative constants apply. The bound becomes
$$
\delta\le
\frac{2R'\lambda^{-N} + 2\kappa(1+1/(\lambda-1))}{1-K/(\lambda-1)}.
$$
The initial discrepancy can lose $2\kappa$ and each cycle can lose another $2\kappa$. This gives a nonvanishing term in the upper bound.

There is also a real ambiguity. For $|x|\le3/8$, $|\partial b_i/\partial G|<4$ and $|\partial F_i(x)/\partial G|\le |x|+3|x|^3<1$, holding $D,\eta$ fixed. On the [24 earlier pairs](sweeps.md#a-second-test-of-cancellation-and-rounded-data), only $G$ differs and $|\Delta G|\le2^{-42}$. During these sign experiments a perturbation equal to the difference of the two pair maps can therefore force the alternate system to follow the original exactly. Even unrestricted rounds of this protocol cannot guarantee identification with that much adversarial pair error. Their unperturbed test predictions still differ. This is a worst case over permissible internal errors. It does not assert that a given simulator makes those adversarial errors.

## Context

The connection to analog-to-digital conversion is direct. [Daubechies and Yılmaz](https://www.math.ubc.ca/~oyilmaz/preprints/beta_DY_web.pdf) study exponential precision with imperfect quantizers and uncertainty in a multiplier. [Ward](https://arxiv.org/abs/0806.1083) and [Daubechies, Güntürk, Wang and Yılmaz](https://arxiv.org/abs/0809.1257) analyze related robust encoders. [Casini, Garulli and Vicino](https://www3.diism.unisi.it/~casini/pdf/Automatica_2012.pdf) study worst-case identification under quantized measurements for finite impulse response models. The general principles of feedback quantization, exponential accuracy and adaptive threshold selection are well established. This calculation uses an unknown nonlinear pair map as the amplifier and estimates its parameters from the same four sign streams. The fixed-design lower bound refers to predictions on the original physical family. No priority claim is intended.
