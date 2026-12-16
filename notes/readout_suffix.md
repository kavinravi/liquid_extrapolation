# How many switches have to be seen?

15 December 2026. A noisy extension of the [late scalar measurement](readout_pilot.md). Each record still gives one final number. In a small fraction of training records, replace the end of A by a fixed duration of B. Can an inexpensive change of the commands teach the missing part of the motion?

There are two different answers. Learning a hidden sign can take logarithmically many switched records. Estimating an unknown speed to the same precision as a directly visible parameter can require a positive fraction of all the records. The total duration and number of scalar readings can be held constant.

## A fixed measurement budget

Take
$$
 A:(\dot x,\dot y)=(p,d),\qquad
 B:(\dot x,\dot y)=(u+q(y),k),\qquad
 q(y)=a\cos(2\pi(y-\phi)),
$$
$$
 g(x,y)=\cos(2\pi(x-\psi))+\rho\cos(2\pi(y-\omega)).
$$
All phases, $p\in[.38,.48],u\in[.77,.97],k\in[.31,.41],a\in[.32,.44]$ and $0\le\rho\le .8$ may be unknown. The hidden speed is either **binary**, $d=\pm1$, or **continuous**, $|d|\in[.9,1.1]$ with either sign. Use the following $2n$ independent records. Each has a fresh known uniform start on the torus, a known total duration $T$ independent uniform on $[1,2]$ and one reading with independent Gaussian noise of fixed positive variance.

* $n$ use B alone.
* $n-m$ use A alone.
* $m\le n/2$ use A for $T-b$ and B for $b$, with a fixed $0\le b\le 1/2$.

The target is the noiseless reading after the Switch schedule. Take A then B or B then A with equal probability, each held for the same $\tau$ uniform on $[.5,1]$. Thus the target normally switches at a duration that never occurs in a training record of the corresponding order. Risk is expected squared error over the training records and independent fresh starts, orders and times, maximized over the indicated parameters at fixed $\rho$. A single estimator can achieve the upper bounds without receiving $\rho$.

With $I=n\rho^2+m b^2$ and positive constants independent of $n,m,\rho,b$, the minimax risks satisfy
$$
 \boxed{\begin{aligned}
 c\left(n^{-1}+e^{-C I}\right) &\le R_{\rm binary}\le C\left(n^{-1}+e^{-c I}\right),\\
 \frac{c}{1+I}&\le R_{\rm continuous}\le\frac{C}{1+I}.
 \end{aligned}}                                               \tag{1}
$$
The constants in the exponents are not matched. With $\rho=0$ and fixed $b>0$, order $\log n$ and order $n$ switched records respectively are necessary and sufficient in order to reach $O(1/n)$ risk. A strong enough second sensor mode can take their place. A very short suffix loses information quadratically.

## Why switching makes the hidden direction visible

Write $\ell_b=a b\,\operatorname{sinc}(k b)$ with normalized sinc. Under B the first coordinate increases by
$$
 u b+\ell_b\cos(2\pi(y+k b/2-\phi)).
$$
For a switch after A this expression uses $y+d(T-b)$ in place of $y$. Condition on $T$ and average the **same final reading** times twice a negative spatial Fourier wave of the initial state. Three particular conditional means have a simple form.

| Records | Wave index | Mean after multiplying by the wave and by two |
| --- | --- | --- |
| A alone | $(1,0)$ | $e^{2\pi i(pT-\psi)}$ |
| A alone | $(0,1)$ | $\rho e^{2\pi i(dT-\omega)}$ |
| A then B | $(1,1)$ | $i J_1(2\pi\ell_b)e^{2\pi i[(p+d)(T-b)+ub+kb/2-\psi-\phi]}$ |

The last identity follows by integrating the $x$ wave, then the first Fourier coefficient of $\exp(i z\cos\theta)$ in the $y$ variable. In particular the second mode of $g$ makes **zero** contribution to that coefficient. Here $J_1(z)=\sum_{j\ge0}(-1)^j(z/2)^{2j+1}/(j!(j+1)!)$, obtained by expanding the exponential in positive and negative waves. Since $0\le2\pi\ell_b\le1.39$, the alternating series shows the last amplitude lies between constant multiples of $b$.

Consider a channel in the table with conditional mean $c_0 e^{2\pi i f T}$. Use a smooth nonnegative time weight $w$ of mass one supported in $[1.4,1.6]$. If the random wave-weighted reading is $Z$, then
$$
 D=\mathbb E[w(T)Z]=c_0\int w(t)e^{2\pi i f t}\,dt,\quad
 N=-\mathbb E[w'(T)Z]=2\pi i fD.
$$
All $|f|\le1.58$. Rotating the integral by its center phase leaves its real part at least $\cos(2\pi\cdot1.58\cdot.1)>0$. Thus $|D|$ is comparable to the original amplitude, uniformly even with unknown phases. This is a single-mode instance of the [weak transport equation](endpoint_identity.md).

## Achievability

For $l$ records of any one type, the sample means of $D,N$ have real and imaginary deviations larger than $z/\sqrt l$ with probability at most $C e^{-c z^2}$. This follows from bounded features and signals, and Gaussian noise multiplying a bounded function. Use the real part of $\widehat N/(2\pi i\widehat D)$ clipped to the known range, assigning zero for a zero denominator before clipping. For $0<\epsilon\le 1$ the probability of frequency error exceeding $\epsilon$ is at most $C\exp(-c l|D|^2\epsilon^2)$, since both coefficient errors below a small constant times $|D|\epsilon$ suffice. In particular $p$ has squared error $O(1/n)$.

For $d$ compare the magnitudes $\sqrt l|\widehat D|$ in the second and third rows and use the larger. Subtract the fitted $p$ from the third row's frequency when using it. Omit a row with no records. The maximum population magnitude is comparable to $\sqrt I$. Except with probability $C e^{-c I}$ the selected row has population magnitude at least half that maximum, by controlling both empirical errors. A union bound for both estimates and for $\widehat p$ gives
$$
 \Pr(|\widehat d-d|>\epsilon)\le C e^{-c I\epsilon^2},\qquad 0<\epsilon\le1 .
$$
Clip to the bounded speed interval or use the nearest of the two signs in the binary problem. Integrating the tail bound gives mean squared error $O(1/(1+I))$ in the continuous problem and $O(e^{-c I})$ for the binary choice. This reasoning does not require an independent split for choosing the channel.

Estimate both complex sensor coefficients by dividing the A-alone estimates of $D$ by the corresponding known Fourier integral at the estimated frequency. This integral is uniformly separated from zero and Lipschitz. Use a bounded projection of each coefficient. Their squared errors are bounded in expectation by $C(n^{-1}+\mathbb E|\widehat p-p|^2+\rho^2\mathbb E|\widehat d-d|^2)=O(1/n)$ in both cases. Even when $\rho=0$ there is no need to estimate an undefined phase.

For completeness B has a uniformly identifiable four-parameter field with unknown constant velocities and two coefficients of $q$. Apply the weak equation on B alone. To check the population rank, suppose a variation of the velocity $(h(y),l)$, with $h$ a constant plus first harmonic and $l$ constant, is annihilated by the gradient of the conditional response at all late times and starts. Take just its first Fourier mode in $x$. The second mode of the sensor drops out. Dividing by a nonzero complex exponential and $2\pi i$ leaves
$$
 h(y)+l\,[q(y+kT)-q(y)]/k=0.
$$
For every $y$ the bracket varies in $T$, so $l=0$ and then $h=0$. The same calculation applies if all smooth product tests in time and space give zero. The parameter set, including phases and the unit sphere in the four-dimensional variation space, is compact. For every point some such test has nonzero response, continuously in all coefficients. A finite subcover yields a **fixed finite set** of tests with uniformly positive least singular value. Use the empirical linear system with a singular-value guard and compact projection as in the [identification bound](endpoint_identity.md#error-and-variance-reduction). The mean squared parameter error is $O(1/n)$, uniformly even at $\rho=0$. This is an existence statement for a finite test family. A particular numerical selection needs checking.

On this compact parameter range all bounded-time target maps and readings are Lipschitz in these parameters, representing the unknown phases by their sine and cosine coefficients. Substitution gives the upper bounds in (1).

## Why fewer interventions cannot suffice

Change only the hidden speed by $h$. On A alone the change to the reading is at most $C\rho |h|$. On A then B it is at most $C(\rho+b)|h|$ by the exact B integral. On B alone it is zero. Thus the Gaussian relative entropy between the full observation laws is at most $C I h^2$. This argument also bounds a sequential design spending a fixed upper budget of $\sum b_i^2$ on terminal switches by adding the conditional relative entropies, when each new independent start and time has the stated law and the same policy is used in both systems. The upper construction above uses a fixed design.

In the A then B test the shifted first coordinate changes by a sinusoid in the initial $y$ of amplitude $2\ell_\tau|\sin(\pi h\tau)|$. Average squared reading difference over $x$ first. The change to the pure $y$ term contributes nonnegative energy and has zero cross term. The remaining average over $y$ is
$$
 1-J_0\big(4\pi\ell_\tau\sin(\pi h\tau)\big),
 \qquad J_0(z)=\frac1{2\pi}\int_0^{2\pi}\cos(z\sin r)\,dr.
$$
The integral is strictly below one for nonzero $z$, and $1-J_0(z)=z^2/4+O(z^4)$ at zero by Taylor's formula. The amplitude $\ell_\tau$ has a fixed positive lower bound. Thus the integrated squared separation is at least $c h^2$ for small $h$, and bounded below by a positive constant for $h=2$ by averaging over $\tau$. The B then A records cannot diminish this lower bound beyond the factor of two for sampling the order.

For the continuous problem choose $h=c_0/\sqrt{1+I}$ near a fixed interior positive speed. The data laws have bounded divergence and the targets have squared separation at least $c/(1+I)$. For the signs use $h=2$. For two laws of relative entropy $D$, Jensen applied to the square root likelihood ratio gives affinity at least $e^{-D/2}$. Cauchy–Schwarz bounds total variation by the square root of one minus squared affinity. Hence the integral of the smaller density is at least $e^{-D}/2$. Integrating both squared errors against this common mass gives a lower bound of a fixed constant times squared target separation times $e^{-D}$ on the larger risk. This yields the exponential term in (1).

Finally change only $\psi$ by $c_0/\sqrt n$. The divergence is bounded and the test reading separation squared is order $1/n$ since the terminal $x$ is a uniform translate conditional on the initial $y$ and controls. This supplies the remaining parametric term. The maximum of the two lower bounds is at least half their sum.

The argument concerns how many training commands must change when measurement noise stays positive. In the exact noiseless two-hypothesis problem with every other parameter given, one suitably chosen record can separate the signs. The distinction is material to interpreting sparse experiments.
