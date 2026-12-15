# An exact accuracy floor for two stable half steps

14 December 2026. Mathematical development. [Rational certificate](../scripts/root_floor.py) · [Breakpoints](../results/sweeps/root_floor/knots.csv) · [Finite-grid bounds](../results/sweeps/root_floor/grid.csv) · [Related radial result](roots.md)

**Question.** A model is told to use the same transition twice to represent one elapsed time unit. How well can it fit a fully observed scalar contraction if a perturbation must never grow at a half step?

There is an increasing piecewise linear target $F:[0,16]\to[0,16]$, with every slope in $[3/13,11/12]$, for which
$$
 \min_{H:[0,16]\to[0,16],\ \mathrm{Lip}(H)\le1}
        \|H\circ H-F\|_\infty = 1/12 .
$$
No smoothness, monotonicity, equilibrium or parameter count restriction on $H$ is needed. The lower bound has an **eight-query witness**. It holds for any optimizer and unlimited data. Rescaling both axes to the unit interval gives an optimal uniform error of **1/192**. A single additional scalar of memory permits exact prediction at every full step. Even then the intermediate output can remain ambiguous.

## Definition and upper bound

Use linear interpolation between consecutive entries of this table.

| $x$ | Candidate $G(x)$ | Target $F(x)$ |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 43/18 | 43/36 | 43/78 |
| 17/6 | 59/36 | 179/234 |
| 13/3 | 43/18 | 10/9 |
| 5 | 17/6 | 31/18 |
| 8 | 13/3 | 89/36 |
| 9 | 5 | 11/4 |
| 15 | 8 | 17/4 |
| 16 | 9 | 61/12 |

Both are small ReLU splines. For consecutive slopes $m_i$ and knots $x_i$ starting at zero, use $m_0x+\sum_{i>0}(m_i-m_{i-1})(x-x_i)_+$, omitting the final endpoint. This specifies actual network weights. $G$ has slopes in $[1/2,1]$. No interior knot falls strictly between $G(x_i)$ and $G(x_{i+1})$ on any segment. Hence $G^2-F$ is piecewise linear on the same partition. Its largest absolute value at those knots is $1/12$. The table gives three other facts used below.

* $0\le F(x)\le x/2$.
* On $[5,15]$, the Lipschitz constant of $F$ is $5/18$.
* $F(5)-F(13/3)=11/18$.

## Lower bound, with only two rounds of probes

Write $H^2=H\circ H$. For an arbitrary nonexpansive self-map consider $x_1=15$, $x_2=16$, $y_i=H(x_i)$ and $s_i=H^2(x_i)$. Let $\epsilon$ be the largest full-step error on the following list.

1. Probe $H^2$ at $0,x_1,x_2$ and retain the intermediate states.
2. Probe $H^2$ at $H(0),y_1,y_2,s_1,s_2$.

Assume $\epsilon\le1/12$. Nonexpansion implies $|H^2(H(0))-H(0)|\le H^2(0)\le\epsilon$. Since $F(H(0))\le H(0)/2$, the second round yields $H(0)\le4\epsilon$. Also $25/6\le s_i\le31/6$ by the first round, with $s_1\le13/3$ and $s_2\ge5$.

We can confine both $y_i$ to the region of small slope. Indeed
$$
 2|y_i-s_i|\ \ge\ 2|s_i-H(s_i)|\ \ge\
 |s_i-H^2(s_i)|\ \ge\ s_i/2-\epsilon\ \ge\ 2.
$$
But $s_i=H(y_i)\le 4\epsilon+y_i$ and $4\epsilon<1$. Therefore $y_i\ge s_i+1\ge31/6$. The inequality $|y_i-s_i|\le |x_i-y_i|$ with $s_i<x_i$ gives $y_i\le(x_i+s_i)/2\le127/12$. Both intermediate values lie in $[5,15]$.

These two estimates bound the gap after repeated application of the same network.
$$
\begin{aligned}
 11/18 &\le F(s_2)-F(s_1)\\
       &\le 2\epsilon+|H^2(s_2)-H^2(s_1)|\\
       &\le 2\epsilon+|H(s_2)-H(s_1)|\\
       &=2\epsilon+|H^2(y_2)-H^2(y_1)|\\
       &\le 4\epsilon+(5/18)|y_2-y_1|\\
       &\le 4\epsilon+5/18.
\end{aligned}
$$
This proves $\epsilon\ge1/12$. The choice of queries is part of the certificate. A random test need not find the failing points.

## Fixed data, noise and approximation

On the unit interval use $\bar F(x)=F(16x)/16$. The error function of any admissible pair of identical half steps is Lipschitz with constant at most $1+11/12$. A uniform grid of $N+1$ samples must see maximum absolute error at least
$$
 \left(\frac1{192}-\frac{23}{24N}\right)_+.
$$
For 4,097 samples the guarantee is $163/32768\approx0.0049744$. Subtract an additional $\delta$ for arbitrary measurement errors bounded by $\delta$. The same sup-norm lower bound loses at most $\delta$ when replacing the true map by another uniformly within $\delta$. In particular one may smooth all corners to obtain a smooth strict contraction with a positive floor. Extend the end slopes, convolve with a compact, nonnegative smooth kernel of unit mass and sufficiently small support, and use symmetry to keep both endpoint values.

## One extra state variable

On the product interval, try $A(x,z)=(F(z),x)$ and $B(x,z)=(z,F(x))$. Both are nonexpansive in Euclidean distance and square to $(F(x),F(z))$. Starting on the diagonal, reading the first coordinate gives precisely the full trajectory under either model. The first half-step predictions are $F(x)$ and $x$. At input 16 they differ by $131/12$, so **any** estimator told only their shared full-time data has worst-case absolute half-step error at least $131/24$, or **131/384** after unit normalization. This lower bound concerns the two specified alternatives. A midpoint prediction attains it at that input. It is separate from the smaller approximation floor in the scalar class.

If strict contraction of the hidden half step matters, take $a=\sqrt{11/12}$ and $(x,z)\mapsto(F(z/a),ax)$ on $[0,16]\times[0,16a]$. Its Lipschitz constant is at most $a$. With $z=0$ initially the two steps give $(F(x),0)$, and repeated full times stay exact. No accuracy guarantee on an unobserved intermediate measurement follows from this construction.

This is an exact separation for a **specified state and readout**. Context, an extra coordinate, a nonidentity observation, position-dependent transitions or a larger allowed distance gain all change the problem. A Transformer can provide such information through attention, so the floor cannot be assigned to a generic Transformer.

## Prior work

The existence and approximation of iterative roots are classical questions. [Bhat and Gopalakrishna](https://arxiv.org/abs/2105.02171) include a uniform approximation result for continuous maps of cubes with a boundary fixed point. Here the target fixes zero and the approximating root must be nonexpansive. Indeed the displayed increasing target has a continuous increasing square root. Choose any decreasing parametrization of the interval from $16$ to $F(16)$ and propagate it by $F$ on successive unit time strips. A half-unit shift in that coordinate, continuously extended at zero, is an exact square root. The certificate rules out the required Lipschitz bound. The quantitative optimum and small adaptive test for this example are the specific statements to compare with the literature. Priority is unverified.
