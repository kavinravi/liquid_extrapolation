# Two sources of uncertainty on the same trajectory

16 December 2026 UTC. [Derivation of the growth constants](mixing_growth.md) · [Memory argument](curves_schedule.md) · [Integer sampler](../scripts/mixing_paths.py) · [Experiment](../scripts/mixing_kicks.py)

The calibration and memory proofs predict a joint law that a very small grid cannot test at large lengths. Use an independent experiment with a comparable limit and an exact formula at every finite step. This is a test of the **growth mechanism**, separate from the minimax statement about learning and storing a law.

## Observation model and exact answer

Reveal the Strong sine equations, reset, controls and terminal query. Introduce unobserved independent Gaussian displacements on the two angles. Index a displacement by the number $j$ of commands still to come, so $j=m$ is a reset perturbation and $j=0$ perturbs the state just before the query. Both coordinates have standard deviation $\delta_j$. Wrap angles normally. Predict the perturbed scalar. The optimal mean squared error is
$$
 R=1-\mathbb E\exp\left[-\sum_{j=0}^m \delta_j^2\|K_j\|^2\right] .
$$
To verify this, condition on the inputs and work backwards from the terminal wave. Integrating out the next independent noise multiplies each Fourier coefficient by $\exp(-\delta_j^2\|k\|^2/2)$. This operation preserves diagonality of the averaged second moment. The next independent shear moves power by the [integer transition](mixing_spectrum.md#2-a-walk-on-the-integer-lattice), so induction gives the displayed expected power of the conditional mean. The unconditional target second moment is one by the independent terminal phase.

Measure 25 horizons, $4,8,\ldots,48$ then $56,64,80,96,128,192,256,384,512,768,1024,1536,2048$. Take $\lambda,\nu$ from the 192-term [growth estimate](../results/sweeps/mixing_growth/growth.csv) to set the noise levels. With $X_j=\log\|K_j\|-\lambda j$ let $H(x)=\exp(-e^{2x})$ and $b=c\nu\sqrt m$. All unspecified standard deviations are zero.

* **Initial.** Set $\delta_m=e^{-\lambda m-b}$. Explained power is $\mathbb E H(X_m-b)$. Compare with the event $X_m<b$, both tending to $\Phi(c)$.
* **Middle.** For each remaining fraction $r=1/4,1/2,3/4$, let $h=rm$ and $\delta_h=e^{-\lambda h}$. Explained power tends to $1/2$.
* **Joint.** Also set $\delta_m=e^{-\lambda m}$. The retained power is the expectation of $H(X_m)H(X_h)$. Compare it with the probability of meeting both corresponding strict inequalities. Each tends to $1/4+\arcsin(\sqrt r)/(2\pi)$ by the joint normal limit and a planar angle calculation. The central case has limiting **MSE .625**. Independent effects would have given .75, and pricing only the tighter single restriction would have given .5.
* **Series.** Set $\delta_j=e^{-\lambda j-b}$ for every $0\le j\le m$. Explained power is the expectation of $H(\tfrac12\log\sum_j e^{2X_j}-b)$. The term before subtraction differs from $\max_j X_j$ by at most $\tfrac12\log(m+1)$. Compare with $\max_j X_j<b$. The [continuous path argument](curves_schedule.md#growth-along-all-suffixes) and reflection give limiting loss $2[1-\Phi(c)]$ for $c>0$.

Use $c=.25,.5,1,1.5,2$ and also zero for Initial. In all limiting statements the centering uses the true $\lambda$. Keeping a fixed numerical approximation forever would eventually introduce bias. At 2,048 commands the [estimated error](../results/sweeps/mixing_growth/errors.csv) in the linear term is below $1.4\times10^{-7}$. At every horizon through 96 also compare reset noise $1/D$ with $D=1,4,16,64,256,1024$ to the [independent grid calculation](mixing_sensitivity.md). Use the same walks for all contrasts. These choices produce 871 marginal estimates, of which 96 have a finite reference interval.

## Generating integer paths without a finite grid

The coordinates grow far beyond conventional integers. Keep both as unbounded Python integers. By sign and axis symmetry, the radial law starts at $(1,0)$. At each step select a fair axis to keep. If the retained absolute coordinate $\ell$ is zero, make no change. Otherwise add an independent symmetric shift to the other coordinate.

For $\ell\le2048$ invert the characteristic function using a cosine transform on a half period $L\ge6\ell+64$. Its entries at $t=i\pi/L$ are $F(6\ell\sin(t/2))$ where $F(x)=8J_2(x)/x^2$, $F(0)=1$. Fold positive and negative frequencies for the magnitude and use an independent sign. A change at the endpoint can matter only for shifts of magnitude at least $L$. The [Bessel tail estimate](mixing_width.md) then costs at most $2(e/4)^{140}/(1-(e/4)^2)$ per step. Record removed negative mass, normalization and second moments. A 53-bit uniform grid adds at most $(L+1)2^{-53}$ in total variation by counting CDF intervals. Check the magnitude law against direct radial Bessel integration.

For larger $\ell$ put $u=3\ell$. Propose integers $b$ uniformly from $[-u,u]$, accepting with probability $(1-b^2/u^2)^{3/2}$. Draw binary digits of the uniform acceptance variable in blocks of 32. Compare squares of the endpoints of its current interval with $(u^2-b^2)^3/u^6$ using integer arithmetic. Ask for more bits only if necessary. Under independent random bits this gives the normalized law proportional to the exact continuous density sampled on the integer mesh. The approximation is the change of distribution from the true integer shift. It has a small explicit cost.

### Bounding the kernel change

For $x>0$ use $|F(x)|,|F'(x)|\le16x^{-5/2}$. Indeed $F'(x)=-8J_3(x)/x^2$. For orders 2 and 3 we have $|J_n(x)|\le1$ by [Bessel's integral](https://dlmf.nist.gov/10.9#E2), enough through four. Above four let $y=\sqrt{x}J_n(x)$ and $a=1-(n^2-1/4)/x^2$. By [the Bessel equation](https://dlmf.nist.gov/10.2#E1) the derivative of $y'^2+a y^2$ is $a'y^2\ge0$. Its limit is $2/\pi$ by the [large argument expansion](https://dlmf.nist.gov/10.17#E3) and [its derivative](https://dlmf.nist.gov/10.17#E9). Since $a\ge1-8.75/16$ this gives $|y|\le2$ as needed. The derivative identity follows from [the recurrence](https://dlmf.nist.gov/10.6#E6), and [Poisson's integral](https://dlmf.nist.gov/10.9#E4) gives the transform of the sphere marginal.

On $[-\pi,\pi]$ the true characteristic function is $F(2u\sin(t/2))$. The unnormalized integer weights $q_b^*=\tfrac8{3\pi u}(1-b^2/u^2)_+^{3/2}$ have Fourier series $\sum_n F(u(t+2\pi n))$. To see this, integrate term by term for a single coefficient, using absolute convergence and Fourier inversion on the real line. Nonzero translates contribute at most
$$
 A=32\,(5/3)(\pi u)^{-5/2}
$$
uniformly, by bounding the odd inverse-power series by $1+\int_1^\infty x^{-5/2}dx$. In particular $|\sum q_b^*-1|\le A$.

For $x=u|t|>0$ the absolute difference between the true characteristic function and $F(ut)$ is at most
$$
 \min\{G x^{1/2}/u^2,\ H_* x^{-5/2}\},\qquad
 G=16(\pi/2)^{5/2}/24,\quad H_*=16+24G.
$$
Use the derivative bound with $2u|\sin(t/2)|\ge2x/\pi$ and argument error at most $x^3/(24u^2)$, or bound both terms separately. Integrate the square of this minimum up to infinity, splitting at $x=(H_*/G)^{1/3}u^{2/3}$. Parseval and the triangle inequality give an $\ell^2$ discrepancy from the unnormalized law at most
$$
 A+\left(\frac{3G^{4/3}H_*^{2/3}}{4\pi}\right)^{1/2}u^{-11/6}.
$$
Total variation is the mass excess of the normalized approximate law over the true law on indices where that excess is positive. All these indices are in $[-u,u]$. Multiply the preceding bound by $\sqrt{2u+1}$ and add $A$ for normalization. The resulting local allowance is decreasing, of order $\ell^{-4/3}$ and below .000041 on the substituted range.

### Error on the whole experiment

Each power or indicator lies in $[0,1]$. Replace exact transitions one at a time starting at time one. The distribution of the state entering the changed step is that of the simulated walk. By telescoping, the bias is at most the **expected** sum of the local allowances on simulated paths, plus the small-step errors. Save the actual sum on every path at each horizon. Use Hoeffding's inequality with a union bound on all 871 responses and the 25 cost averages, two-sided simultaneous coverage .95. The cost range for horizon $m$ is $[0,m\cdot\operatorname{TVbound}(2049)]$. Add the cost mean, its simultaneous allowance and the deterministic small-step allowance to the response allowance. Do not pool the dependent times as independent trials. Include ordinary Monte Carlo standard errors separately. Numerical checks of the transform and power evaluation do not certify roundoff. The sampling statements presume ideal independent random streams.

Use 32 seeds 64101–64132 with eight batches of 1,024 independent trajectories per seed. Substream seed equals $100$ times the parent seed plus batch number from zero. Retain all 536,870,912 transitions, their log radii, cut costs, per-batch estimates and second moments. A 16-bit code stores the held coordinate in bit zero, shift sign in bit one and byte length above them. Store magnitude bytes in trajectory and then step order, unsigned little-endian. Tests reconstructed both integer coordinates and all radii through 512 on an independent example, checked the variation bound against true tables, small and large integer draws, and compared heat factors with direct products. The 256-path timing at 64081 took 2.84 s at length 2,048 with about 18.5 MB of arrays. Use four low-priority single-thread CPU workers for up to 80 minutes each including replay and 26 GiB of private storage. No GPU.
