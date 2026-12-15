# A hidden sign at the end of two pulses

15 December 2026 UTC. The [pulse experiment](interference.md) measures at the middle of the final return. Merely changing that read to the endpoint can make the coefficient of state feedback impossible to learn, even with every permitted input and no noise. Here are three ways to recover it and their relative statistical costs.

## Experiment

Use the same rotation and **linear** rate as in [the identification problem](exchange_identification.md), with $\beta\in[-1,1]^3$. Allow the design to know a lower bound $|\beta_L|\ge\gamma$, $0\le\gamma\le1/2$. Use the letter zero an even $k\ge4$ times, then one nominal letter one. Swapping both coordinate names and both bits gives the same experiment. Start the active coordinate at $e^{i\theta}$, the spectator at $i$ and the auxiliary coordinate at zero. All repeats are nominal except two, at freely chosen distinct locations $u<v$. Their deficits in radians from the nominal return are $d_1,d_2\in(0,d]$, with $d=\arcsin\varepsilon$ and $|d_1-d_2|\le\Delta\le d$.

Every reset gives one measurement of $\operatorname{Re}(zv)$ in the final return plus independent Gaussian noise of SD $\sigma>0$. The default measurement is at $T=\pi/2$. On at most $B$ of $N$ resets the learner may instead read up to $\zeta$ radians earlier, $0\le\zeta\le\pi/4$. The final return duration stays fixed. Allow any adaptation of the permitted choices between resets, including pulse sizes, ordering, measurement and initial angle. Extra observations of the repeated run never involve $\beta$. There is no auxiliary state sensor at the switch.

## Result

For sufficiently small $\varepsilon$, $N\ge32$ and either $B=0$ or $8\le B\le N$, the minimax squared errors have the following orders. Divide by zero as infinity.

$$
 \boxed{\begin{aligned}
 \mathcal R_H \asymp \mathcal R_Q &\asymp
 \min\left(1,\frac{\sigma^2}{\varepsilon^4
 [ B\zeta^2+N(\Delta^2+\gamma^2\varepsilon^4)]}\right),\\
 \mathcal R_L &\asymp
 \min\left(1,\frac{\sigma^2}{\varepsilon^4
 [ B\zeta^2+N\varepsilon^2]}\right).
 \end{aligned}}
$$

Here $H$ denotes physical feedback, $Q$ the command-based power scan and $L$ the one-step duration memory. Constants are uniform in the displayed variables. A common nonadaptive design attains all three orders. This is a result for the two-pulse aligned calibration class above. The restriction on $B$ avoids small integer allocation questions. It imposes no lower bound on the fraction of nonterminal labels.

* With equal pulses, endpoints and $\gamma=0$, increasing the number of observations cannot give uniform consistency on state or power.
* If the local effect is bounded away from zero, even an endpoint can disambiguate the other two coefficients, but the required sample count for fixed small error has order $\varepsilon^{-8}$ at fixed noise. A pulse mismatch allowance of order $\varepsilon$ improves this to $\varepsilon^{-6}$. A fixed positive fraction of midpoint labels gives $\varepsilon^{-4}$.
* With equal pulses and a nonzero fixed lower bound on the local coefficient, a fraction of order $\varepsilon^4$ of midpoint observations already contributes comparable information about the otherwise hidden direction. With fixed mismatch allowance proportional to $\varepsilon$ this crossover fraction has order $\varepsilon^2$. These are comparisons at fixed cost per label.

## Two complementary amplitudes

Write $h=\sin A$, where $A=(-1)^{u-1}d_1+(-1)^{v-1}d_2$, $r=\cos A$ and $l=\mathbf1_{\{v=k\}}\sin^2 d_2$. Define
$$
 q=\tfrac12(1-\cos(2d_1)\cos(2d_2)),\qquad
 a=q-\tfrac12 h^2.
$$
Then $2q=\sin^2(d_1+d_2)+\sin^2(d_1-d_2)$. Thus $a$ is **one half the square of the other sine**, nonnegative for either placement. The multiplier and mean signal are
$$
 G=1-h^2\beta_H-q\beta_Q-l\beta_L,\qquad
 F_t(G)=-\sin(2\theta)\,r\,[\sin(trG)-h\cos(trG)].
$$
This follows from the product of the two pulse matrices and the nominal matrices between them. The constants $1-G$ and $1-r$ are $O(\varepsilon^2)$ uniformly over $k$.

Take $\beta=(-s/2,s,0)$ or its negative for $0<s\le1$. With equal pulses of the same parity, $a=0$ so even the multipliers agree. With opposite parity, $h=0$, $r=1$ and the multipliers are $1\mp qs$. At the endpoint the signals are the same cosine. The **entire measured history**, including earlier positions, agrees in the two worlds. At the midpoint with opposite parity and $\theta=-\pi/4$, the absolute gap is $\sqrt2\sin(\pi qs/4)>0$. This gives an exact counterexample to inferring identifiability from a nonsingular matrix of multiplier regressors.

## Lower bounds

Compare $\beta_+=(-s/2,s,\gamma)$ and $\beta_-=(s/2,-s,\gamma)$. Their final multipliers are $1-\gamma l\mp sa$. At a measurement $t=T-b$, the magnitude of the difference is at most
$$
 2r\,|\sin(trsa)|\,|\cos(tr(1-\gamma l))+h\sin(tr(1-\gamma l))|
 \le C s a (b+|h|+\gamma\varepsilon^2).
$$
Here $1-r=O(h^2)$. For reinforcing pulses $a=O(\Delta^2)$ and $|h|=O(\varepsilon)$. For opposing pulses $a=O(\varepsilon^2)$ and $|h|\le\Delta$. Since $\Delta\le d\le2\varepsilon$, in both cases this gives $C s\varepsilon^2 (b+\Delta+\gamma\varepsilon^2)$.

The sum of squared gaps over the adaptive transcript is bounded by $C s^2\varepsilon^4[B\zeta^2+N(\Delta^2+\gamma^2\varepsilon^4)]$. Conditional Gaussian relative entropy divides the expected sum by $2\sigma^2$. Taking $s$ a small constant times the square root of the proposed risk gives the two-point lower bound for both $H$ and $Q$. For the local coefficient, instead vary $\beta_L$ alone from $1/2$ to $1/2+s$, $s\le1/2$. The derivative in $G$ is $O(b+\varepsilon)$, and $l\le\varepsilon^2$. The same argument gives its lower bound.

## Upper bounds

Set $\theta=-\pi/4$ throughout. Each scalar inversion below uses projection onto the feasible interval followed by monotone inversion. If the absolute derivative is at least $c$, the parameter MSE is at most the observation MSE divided by $c^2$. All final estimates can be clipped to the coefficient cube. Use constant fractions of the available labels on the following finite sets of queries. The different estimates can be selected coordinate by coordinate using only the bounds on design and noise.

**Endpoints on reinforcing pulses.** Use equal deficits $d$ at $(1,k-1)$ and $(2,k)$. The two multipliers involve $U=2\beta_H+\beta_Q$ through $qU$, with $q=2\varepsilon^2(1-\varepsilon^2)$, plus $0$ or $\varepsilon^2\beta_L$. The sensor derivative $Tr^2 [\cos(TrG)+h\sin(TrG)]$ has absolute value of order $\varepsilon$ throughout each feasible interval. Its sign is fixed by the sign of $h$ for sufficiently small $\varepsilon$. Estimating the multipliers and solving gives error $O(\sigma^2/(N\varepsilon^6))$ for both $U$ and $\beta_L$.

**A permitted mismatch.** Use opposing positions 1 and 2 and unequal deficits $d,d-\Delta/2$ in both orders. Neither is last. The multiplier, $q$ and $r$ are the same. The sign of $h$ changes. The difference of their endpoint responses is $-2rh\cos(TrG)$, with derivative of order $\Delta$ for $\Delta>0$. Invert this difference to estimate $G$. The missing term is
$$
 a\beta_Q=1-G-\tfrac12 h^2 U .
$$
Here $a=\tfrac12\sin^2(2d-\Delta/2)\asymp\varepsilon^2$. Combining with the estimate of $U$ gives MSE $O(\sigma^2/(N\varepsilon^4\Delta^2))$ for both missing coefficients.

**Using a nonzero local effect.** For $\gamma>0$ also use the opposing pairs $(2,k-1)$ and $(1,k)$ with equal deficits $d$. The endpoint means are $\cos x,\cos(x+y)$ where $x=Tq\beta_Q$, $y=T\varepsilon^2\beta_L$ and $q$ has the reinforcing design's value. Their difference is $-2\sin(y/2)\sin(x+y/2)$ in last-minus-first order. Project the estimate of $\beta_L$ onto $[-1,-\gamma]\cup[\gamma,1]$ by nearest point. This increases absolute error by at most a factor two. At this estimated $y$, invert the difference over $|x|\le Tq$. The derivative in $x$ has magnitude at least $c\gamma\varepsilon^2$. Changing $y$ to its estimate changes the mean difference by at most $C\varepsilon^4|\widehat\beta_L-\beta_L|$ since both angles are $O(\varepsilon^2)$. Dividing the resulting error in $x$ by $Tq$ yields MSE $O(\sigma^2/(N\gamma^2\varepsilon^8))$ for $\beta_Q$ and hence $\beta_H$.

**Earlier readings.** For any $\zeta>0$ use three independent rows of the [four-row design](interference.md). For each observe at both $T$ and $T-\zeta$ and invert the difference. Its derivative in $G$ has magnitude at least $c\zeta$ uniformly for sufficiently small $\varepsilon$. Indeed at zero deficit the absolute derivative is $(T-\zeta)\sin\zeta$. Dividing the difference by $\zeta$ gives a smooth extension at zero by integrating the time derivative, so the lower bound is uniform including arbitrarily small $\zeta$. The three-regressor matrix divided by $\varepsilon^2$ is uniformly invertible. This gives MSE $O(\sigma^2/(B\varepsilon^4\zeta^2))$ for every coefficient.

One concrete allocation uses $\lfloor B/8\rfloor$ replicates on each of the six earlier-reading and matched endpoint queries if $B\ge8$, leaving at least a quarter of $N$ for the six endpoint queries above. Divide those remaining labels as evenly as possible. The best applicable upper bound for each coordinate is within a constant of the displayed result. The trivial zero estimate always caps risk at one.

## Prediction

For any fixed finite test bank the upper bounds transfer by smoothness, up to a bank-dependent constant. There are explicit targets realizing the harder order. Choose opposing equal pulses of a fixed nonzero size outside the training regime, neither in the last position, and observe halfway with $\theta=-\pi/4$. The response depends only on $\beta_Q$ with derivative bounded away from zero for a sufficiently small fixed test deficit. The lower-bound pair above separates this target by at least a constant times $s$. Thus the higher cost can arise in a noiseless prediction task, even if no one asks the learner to report its coefficients.
