# A filter that learns a change in sampling interval

15 December 2026 UTC. Design exercise motivated by [learning the observation coordinate](random_spacing.md). Can a single set of training intervals predict a collection of previously unannounced intervals? The target risk is the same posterior prediction error as in the [two-world exercise](link_test.md). This test explores the finite-sample behavior of a mixed design. It compares against equally expensive sets of training data and supplies a control for the cost of measuring random instead of deterministic intervals.

## Training designs

Use $h_0=1/16$, $D=\log 4$, $h=h_0 4^z$. Collect 786,432 labelled positions per design in independent records of length 16. The first two groups always receive one third each at $z=0,1$. In **Ends**, allocate the last third equally to the same two groups. In **Middle**, take the last group at $z=1/2$. In **Spread**, use one fresh independent uniform $z$ per record in the last group. Thus the designs agree on the first two thirds of the labels exactly. Estimate the sign rate on the shared first group, preserving the paired comparison of observation methods. All methods receive the same ideal scalar input $X$ and the same observed polarity $S$. Only training includes sign supervision.

Use independent identifiers for the system, training and queries. The training bank of a draw has flip, coordinate and polarity uniforms in that order, followed by the duration uniforms. Use NumPy default_rng([41011, seed]). For each query length generate 64 test paths using the first three arrays with default_rng([41013, seed, n]). Use $n=64,96,128,192,256,512,1024,2048,4096$ over one unit of physical time. Retain each uniform, fitted function, rate, sign, response, forecast and score. All designs and methods share the test bank.

## Two different sources of uncertainty

Use the original Markov sign model and a bounded monotone curve $m_z(x)=f(4^{pz}a(x))$. Use an independent sensor on each draw. For the **smooth** family use NumPy default_rng([41017, seed]). In order draw uniform $\eta\in[-.10,.35], w\in[-.19,.25], k\in[3,22], c\in[0,3.5], b\in[-.28,.06], \omega\in[5,30]$, log rate from $\log .4$ to $\log 4$ and $p\in[.44,.56]$. Take
$$
 g(x)=x(1+\eta x^2)+w(x-\sin(kx)/k),\qquad a(x)=.4g(x)/g(1),
$$
$$
 v(t)=t/\sqrt{1+ct^2},\qquad f(t)=v(t)+b(v(t)-\sin(\omega v(t))/\omega).
$$
The derivative of $g$ is at least .32, that of the outer warp at least .44, and $|f|\le1.12|t|$ on the relevant domain. This family avoids tying the frequencies to a sampling ratio. Its detector can depart from the linear or logistic approximation. Even the best integer composition may have substantial error after fitting.

As a **stress** family use the [Warp detector](link_bound.md), with a random log phase, amplitude and sign rate. Draw phase uniform over $[0,2\pi]$, amplitude uniform on $[.02,.06]$, and log rate from $\log .4$ to $\log 4$ with default_rng([41019, seed]). Keep the exact half power. Stress frequencies deliberately align with the training endpoints. It need not follow the smooth family. The orientation and amplitude of the oscillation are unknown. Do not pool the two families for reporting.

## Fits

Use two estimates of each separate curve with $u=|X|,Y=\operatorname{sign}(X)S\theta$. Fit the first four odd powers by ordinary least squares, and the 16-cell continuous spline through zero as in the earlier experiment. Evaluate on a common fine grid of 2,049 knots and apply the same increasing projection with slope floor .02. Use separate regressions at the endpoints, and the average regression among all third-group observations given $u$ for Spread. No arm receives the parameters of the law. Also test the harmonic basis from the earlier experiment as a favorable prior for Stress and a potentially poor one for Smooth.

* **Half** uses $2^{-q}\hat m_0(x)$ with $q=\log(n/16)/\log4$. **Slope** estimates the multiplier from separate least squares lines at the endpoints and converts to a clipped exponent in $[.25,.75]$, as in the earlier experiment. Both ignore the third group when its duration differs from the endpoints.
* **Steps** applies the fitted $g=m_1^{-1}m_0$ a whole number of times. At fractions use linear interpolation in the log of the input coordinate between the identity and this fitted map, followed by the whole steps. Middle additionally includes a variant with twice as many steps at half spacing, using the fitted middle map directly for the first half, then using both maps to interpolate the interval between half and one. The map is composed only with quantities available from the training bank.
* **Integral** uses equation (2) of the [random spacing result](random_spacing.md). For Ends use the trapezoid estimate $(m_0+m_1)/2$ of $A$. For Middle use Simpson's rule $(m_0+4m_{1/2}+m_1)/6$. For Spread use the regression of the new random group. Use $\max(.06x,m_1(x)-m_0(x))$ for the fitted $B$. Evaluate each cell's integral of $dA/B$ analytically, solve the inverse for $T(x)-q$ and apply the estimated base curve. Take $T(1)=0$. Extend by oddness. A spacing law beyond the upper endpoint is never needed.
* **Pulled integral** shrinks the fitted log derivative $xT'(x)$ halfway toward $1/\log 2$. This is a fixed prior that reduces variance near zero. In every case use the same estimated posterior filter, measure squared response error multiplied by $n$, terminal posterior MSE, sign MSE and record predictions for each method. The controls using linear interpolation, coarse quadrature and shrinkage can introduce systematic error even with unlimited data.

Use excluded seed 40991 for pilots. Check all estimators on linear sensors, exact power compositions, the inverse and the transport identity before fixing a replication. Use a single low-priority local thread with all GPUs hidden.

Add a negative control with exactly linear response $.4x\,2^z$ and rate 1.6. It measures variance when the simple half-power relation is exact. Use the original 16-cell spline projection at the 17 knots before refining the linear pieces. In the two integral rules interpolate the fitted positive denominator at the knots. For the shrunken rule, average the cumulative coordinate itself with $\log x/\log 2$, which gives the stated derivative. Precompute the translated response at all the positive knots, using linear interpolation of these final response values for each new query. Invert the shrunken map by a bracketed scalar solve and check the cumulative time error. Use the slope fit's own fitted base line as in the earlier control. No method uses the third group's duration uniforms directly except to generate the data. The uniform law makes the third regression on Spread estimate $A$.
