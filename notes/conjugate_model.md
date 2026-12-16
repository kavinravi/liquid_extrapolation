# Learning both sides of the duration change

15 December 2026 UTC. Development after the [three-way timing test](transport_replication.md). Its direct ratio estimate was sensitive to noise. Here, estimate the sensor, a monotone detector, a power, and two optional coefficients of an ambiguity **together**. Keep the final posterior update common. The study asks which assumptions turn additional timing information into a predictive gain.

## One scalar state, two scalar functions

Fold the coordinate to $u=|X|$. Write $z=\log(h/h_0)/\log 4$ and $d=p\log4$. A short record has $0\le z\le1$, while every query has $z\le-1$. Use positive increasing learned functions $U,V$ with $U(0)=V(0)=0$, $U(1)=1$. Without an additional coordinate change the emitted half log odds are
$$
 E_z(X)=\operatorname{sign}(X)V(e^{dz}U(u)).
$$
This places the clock **between** the two learned functions. The input enters through $U$, the output through $V$. With signed readings $S$ use the scalar recursion
$$
 b_i=\tanh\left(S_i E_{z_i}(X_i)+\operatorname{atanh}(e^{-\widehat\kappa h_i}b_{i-1})\right),\qquad b_0=0.
$$
A model with linear $V$ can also be written as a power law directly on evidence. A nonlinear $V$ allows the effect of duration to differ between weak and strong measurements. Estimate $\widehat\kappa$ from the same common base-group flip counts as in the previous study.

The spline maps integrate a positive continuous piecewise linear slope field. Represent each by the logarithms of slopes at uniform knots relative to a base slope. Use 12 equal intervals for $U$ on $[0,1]$ with initial slope 1, normalizing by its value at one. Use 24 intervals on $[0,3]$ for $V$ with initial slope .4. All weights are learned unless the corresponding map is fixed or linear. Each integrated cell is a quadratic through the two boundary values with a continuous first derivative across cells. The largest training multiplier is $4^{.75}<3$. These are established constructions. The question here concerns what increments can be inferred from a specific set of observed duration ratios.

## Two coefficients invisible at both training endpoints

Define $F(s)=s+c_1\sin s+c_2\cos s$ and use $|c_i|\le .55$. Hence $F'>1-\sqrt2\cdot.55>0$. Put $\theta=2\pi\log U(u)/d$ and solve
$$
 F(\theta')=F(\theta)+2\pi z,\qquad
 T_z(U(u))=\exp(d\theta'/(2\pi)).
$$
Use $V(T_z(U(u)))$ in the evidence function and set the change of coordinate to zero at input zero. The growth of $\theta'$ is controlled by the bounded periodic perturbation. This rule has an exact composition identity $T_z\circ T_v=T_{z+v}$ for all real translations. For every integer $z$, $\theta'=\theta+2\pi z$ and $T_z(t)=e^{dz}t$ **for every value of both coefficients**. Thus no number of endpoint labels can estimate those coefficients. The physical map can still change between observed times. In fact the experiment's Stress sensor is chosen to have precisely this periodicity outside its tiny cutoff. This is an informed basis for Stress. It is not an assumption of Smooth. The predictor has no smoothness at the origin enforced on the oscillatory derivative. This differs from the smooth-cutoff data and the minimax class, even though all the maps are continuous at zero.

Compute an implicit gradient. With $r=\log U$, $s=\log T_z(U)$ and $C=F'(\theta)/F'(\theta')$,
$$
 \partial_r s=C,\qquad \partial_d s=(s-Cr)/d,\qquad
 \nabla_c s=\frac{d}{2\pi F'(\theta')}
     \left[(\sin\theta,\cos\theta)-(\sin\theta',\cos\theta')\right].
$$
At integer times take the analytic values, so all coefficient derivatives are exactly zero. Verify gradients by finite differences, exact identity at both endpoints with nonzero coefficients, and semigroup composition at fractional spacings. This is an explicit instance of learning a constrained translation. Conjugating linear dynamics to construct nonlinear predictors is also used in [Learning the Koopman Eigendecomposition](https://arxiv.org/pdf/2110.07786). The [Schröder connection](unknown_link.md#why-a-fractional-iteration-appears) gives the earlier reconstruction argument.

[Müller et al., Neural Importance Sampling](https://arxiv.org/pdf/1808.03856) develop monotone piecewise-quadratic transforms using piecewise-linear densities. [Durkan et al., Neural Spline Flows](https://proceedings.neurips.cc/paper/2019/file/7ac71d433f282034e088473244df8c02-Paper.pdf#page=3) review that construction and use rational-quadratic segments. We use a fixed grid and ordinary quadratic pieces.

## Initial pilot

Fit a penalized conditional binary likelihood to all training signs at once. Group training coordinates into 384 equal bins in $u$ and 32 equal bins in $z$ with separate locations for $0,.5,1$. Use the count, sum of folded binary labels $Y=\operatorname{sign}(X)S\theta$ and average coordinates per occupied cell. The likelihood is an approximation at the cell means. Apply the same binning to all models and designs with no use of queried records. For a cell with count $n$, sum $y$ and positive half log odds $v$, minimize $n\log(2\cosh v)-yv$. Sum over cells and add quadratic penalties. Use scales .60 for log slopes, .18 for differences between adjacent log slopes, .05 for $p-.5$ and .35 for each periodic coefficient. The contribution of a quantity is half its squared ratio to its scale. Restrict log slopes to $[-2,2]$, power to $[.25,.75]$, and each periodic coefficient to $[-.55,.55]$.

Compare the following.

* **Power** learns $U$ and a linear detector with a single slope. **Detector** fixes $U(u)=u$ and learns $V$. **Joint** learns both spline maps. **Periodic** adds the two coefficients to Joint. Each of these fits the power.
* **Joint half** and **Periodic half** fix the power to .5. They use the remaining parameters of the corresponding Joint or Periodic model. At endpoints alone the coefficient penalty is uniquely minimized at zero for either periodic model. Use the exactly equivalent corresponding joint fit with the coefficients set to zero. No model observes the family identity during fitting.

Use L-BFGS-B from the linear initial functions with $p=.5,c=0$. Measure convergence and wall time on excluded seed 40991, checking all six variants on the three designs. The initial pilot may adjust numerical conditioning and iteration limits. Save the fitted curves on the same 2,049 points as the direct estimators and use piecewise linear interpolation at test time. The nine query lengths and signs are as in the [previous test](transport_replication.md). Any follow-up using the prior data is retrospective. For new data, fix the contrasts and draws before collection.
