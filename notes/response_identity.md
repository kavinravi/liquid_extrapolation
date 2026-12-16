# What the previous command reveals about a hidden state

16 December 2026 UTC · [Locked selector and correction](response_rule.md) · [Population calculation](../scripts/response_identity.py) · [Numerical checks](../tests/test_chains.py) · [All 512 comparisons](../results/sweeps/response_identity.csv)

A user can estimate the effects of the current and previous commands on a reading using short training histories. Is this measurement reliable? The simulated linear systems let us calculate both effects without fitting a predictor or even generating a training example. This extra check was developed after seeing the fitted coefficients, before reading the held-out model comparisons. The selection rule is unchanged.

## A scalar benchmark for memory

Suppose one measured state $w$ is sufficient. A constant command $u$ attracts it to $u$, with a fraction of the previous error left over at the endpoint. With independent random durations, let the mean retained fraction be $v$. Then the expected immediate effect of a unit pulse is $h_0=1-v$ and the effect at the next endpoint is $h_1=v(1-v)$. It follows that

$$
D=h_1-h_0(1-h_0)=0.
$$

Consider the positive, delayed two-stage Lag system in the memory test. Write $p=\exp(-bt)$ for a hold of length $t$, let $d$ denote the fraction of the sensor in the observed mixture and set $c=2d-1$. So $w=d y+(1-d)z$, with sensor $y$, actuator $z$ and rates $b$ and $2b$ respectively. At switches retain the fraction $q$ of the gap from the hidden actuator to the observed value. Keep gives $q=1$, Half gives $q=1/2$ and Reset gives $q=0$.

Using the [closed-form update](response_rule.md), the coefficient of the current command is $(1-p)(1-cp)$. A unit pulse from rest leaves a hidden gap $z-w=(1+c)p(1-p)$. In the next hold this retained gap has coefficient $c p'(1-p')$, where $p'$ is an independent draw. Set $B=\mathbb E[p(1-p)]$ and $A=1-\mathbb E[p]-cB$. Then

$$
h_0=A,\qquad h_1=A(1-A)+q\,c(1+c)B^2.
$$

Thus $D=q\,c(1+c)B^2$. Immediate response is unchanged by reset. In this family, $D$ measures the additional delayed effect from the unobserved gap. It vanishes on full reset, direct observation and the equal mixture, and can be negative for mixtures below half. A positive value alone is insufficient for the registered rule. Its ratio condition is $D>A(A+.25)$ when $A>0$. The separate check on the tail can also veto it.

At pure sensor readout with fixed durations the ratio simplifies to $2p-p^2+2qp^2$. For example, take $p=.65$. With no change to the first reading, the ratio falls from 1.7225 under Keep to 1.3000 under Half and .8775 under Reset. Keep and Half would pass the ratio criterion and Reset would fail.

The scalar benchmark assumes linearity, unit steady-state gain and independent input changes. A reported difference of two signals can have zero steady response. Correlated commands and feedback from a sensor to the control input also break the argument. Inferring the number of physical states from a fitted $D$ on arbitrary recordings is unjustified.

## Checking all sixteen coefficients

For each of the linear cases let $F$ be its continuous-time state matrix, $e$ its equilibrium vector per unit command, $R$ the state reset at switches, $c$ now a column of readout weights, and $t$ a hold duration. For example, on Lag the state in order $(y,z)$ has

$$
 F=\begin{pmatrix}-b&b\\0&-a\end{pmatrix},\qquad
 e=\begin{pmatrix}1\\1\end{pmatrix}.
$$

With $M=\exp(Ft)$ the exact endpoint is $M R x + (I-M)e u$. Commands are independent and continuous in the population, hence change almost surely at each step. Durations and the mode of the Exchange process are also independent from step to step. For uniform $t$ between .175 and .325 and a given mode, direct integration gives

$$
 \bar M=F^{-1}\bigl(\exp(.325F)-\exp(.175F)\bigr)/.15 .
$$

Average these matrices equally over the two modes of Exchange. Independence gives the population command coefficients
$$
 h_j=c^\top(\bar M R)^j(I-\bar M)e,\qquad j=0,\ldots,15 .
$$

The least-squares design uses independent zero-mean commands with zero padding at the start. Older commands outside the sixteen positions are uncorrelated with the included ones. This makes these the population regression coefficients even for finite paths starting at rest. Realized sample centering, limited paths and rounded inputs can change the fitted coefficients. The nonlinear Valve process depends on both the drive and the current state, so all 256 Valve choices stay outside this calculation.

## Agreement on these draws

Compute the population coefficients for 128 linear Schedule cases and 384 linear Chain cases. Across those 512 vectors of sixteen coefficients, the median largest absolute error of the empirical estimate was .00077. The 95th percentile was .00186 and the worst error .00414. The calculated coefficient vectors led to **the same selection in all 512 cases** as the measured ones. One of the 32 mixtures with 85% sensor passed, as did 31 of the 32 second stages of Chain. Spring exceeded the ratio threshold throughout but the negative tail vetoed all 32.

We verified the independent matrix calculation against averages of the actual hold functions using twelve-node Gauss–Legendre quadrature, and against the two-moment identity for Lag. These checks concern the reliability of the measurement on the specified systems. Validating architecture choice still requires the [paired performance test](response_rule.md#decision-criteria).

Regenerate with CUDA disabled using the checked coefficients and the following command.

~~~sh
python -m scripts.response_identity
~~~
