# Which uncertainty requires a better output layer?

15 December 2026. Pilot 53991. [Memory theorem](readout_memory.md) · [Prior experiment](readout_decoder.md) · [Estimators](../scripts/speed_forecast.py)

The earlier comparison improved accuracy relative to a stipulated mean by orders of magnitude but changed actual MSE little. Here the durations of A and B vary separately, and a strong control can adapt the output weights to both. This designed experiment tests a mathematical model. It is separate from the evaluations of general sequence models.

## Data and estimates

Use radian coordinates. Command A moves $y$ with unknown constant speed $d$ while leaving $x$ unchanged. B moves $x$ at speed $\Re(q e^{iy})$ while leaving $y$ unchanged. The only reading is $\Re(g e^{ix})$. Draw independent uniform phases on $[0,2\pi]$ for $g,q$, with unit modulus for $g$, modulus uniform on $[.8,1.2]$ for $q$. Draw $d$ with equal signs and magnitude uniform on $[.9,1.1]$. Hold these parameters fixed for a whole system. The learner knows the reading and velocity forms, and the prior of $d$ which is unobservable from held commands.

Collect 1,024 independent starts uniform on the torus and independent durations uniform on $[1,2]$. For each, make two separate experiments, one per held command. Each has just one binary32 final reading. Inputs use binary64. Estimate $g$ by ordinary least squares on the A readings. From zero take eight undamped Gauss–Newton steps for the two components of $q$ on the B readings. Fit no switched examples. On 256 fresh paired held conditions require RMSE below half that of zero separately for both commands. Keep every score.

## Query and reference

Test A then B with durations $a,b$ in the full four-by-four grid $\{1,4,16,64\}^2$. Use a new bank of 256 uniform $(x,y)$ starts shared by the grid. Report MSE on the actual draws, including the one fixed $d$ per system. The main outcome **integrates out** $x$ and $d$ to give low-variance conditional MSE on the same $y$ bank. This average is justified by the known variation across independently drawn systems, even though $d$ persists throughout any one system.

Predictions have form $\Re(e^{ix}p(y))$. With parameters known except $d$, the optimal coefficient and conditional squared risk are
$$
 m(y)=g\sum_{k\in\mathbb Z}i^k J_k(b|q|)e^{ik(y+\arg q)}
          \cos(ka)\operatorname{sinc}(.1ka/\pi),\quad
 R(p\mid y)=\frac{1-|m(y)|^2}{2}+\frac{|p(y)-m(y)|^2}{2}.
$$
Here normalized sinc is used. Expand the terminal exponential in its angular Fourier series, take the characteristic function of the speed at $ka$, and use the mean squared real projection of a complex number over the uniform initial angle. For $k\ge0$, the absolute Bessel series gives $|J_k(z)|\le (z/2)^k e^{(z/2)^2/(k+1)}/k!$. For $z\le76.8$ the sum of both tails beyond degree 192 is below $5\times10^{-50}$ by a geometric bound. Floating point special function errors are separate. Check this reference by direct quadrature and use the same series with the estimated parameters as a specialist predictor, Spectral. It knows the analytic form for this exact command order.

## Matched trajectories

For each of 2, 4, 8, 16, 32 and 64 nodes $d_j$ from the full Gaussian rule of the speed distribution, keep $z_j=b\Re(\hat q e^{i(y+ad_j)})$. Retain the incoming $x$ separately for all methods. The same terminal bank goes to three different output rules.

1. Fixed averages $\hat g e^{iz_j}$ with the Gaussian weights.
2. Lift interpolates $z_j$ by a polynomial in $d$ before applying the exponential and averaging. Use quadrature of order 512 per sign and check the first 16 cases at order 1024. Retain discrepancies. Deployment statistics exclude construction of fixed matrices and include the dense multiplication and trigonometric evaluation.
3. Weighted uses real weights minimizing integrated squared discrepancy to the **fitted** mean under uniform starts. Allow a fresh signed weight vector for every duration pair. Let $r=b|\hat q|$. After dividing by $|\hat g|^2$, the normal matrix is $J_0(r|e^{iad_i}-e^{iad_j}|)$ from integration over $y$. The right side is the sum over $k$ of $J_k(r)^2\cos(kad_i)\mathbb E\cos(kad)$ by orthogonality. Use the same degree cutoff and discard singular values at most $10^{-12}$ of the largest. This is a privileged, duration-specific benchmark. Include the solve in timing.

Compare to abstaining on switches (zero prediction), the fitted analytic result and the exact conditional mean reference. The dominant cost of Lift is decoded evaluations. This is a comparison at fixed *recurrent state*, with the same trajectories and data. A faster rule with more states may be preferable. Separate approximation errors from errors against actual measurements.

Archive inputs, coefficients, trace, numerical weights, all 256 predictions for every configuration, conditional risks, true responses, timing, matrices or sufficient references to the fixed designs. Replay all non-timing outputs. One low-priority CPU thread for ten minutes plus ten for verification, 512 MiB storage. No GPUs. Do not make inferences from this pilot.
