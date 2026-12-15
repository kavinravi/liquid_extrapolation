# Bounded affine memories depend on the shape of their state space

15 December 2026 UTC. Consider the [switching sign experiment](evidence.md). More observations make the mean of each one smaller like $n^{-1/2}$. A bounded scalar **nonlinear** update is optimal. Can a bounded **affine** update retain the same evidence if its coefficients can be arbitrary functions of the latest reading?

The answer depends on which set the update must preserve. Any fixed box, even with fully coupled, signed, time-varying affine maps and a uniformly Lipschitz readout, eventually loses the signal. A disk already permits nonvanishing signal in two coordinates. For polynomial readouts we can quantify how complicated an invariant polytope must be to bridge this gap.

## Model and result

Fix $q>0$, $\kappa\ge0$. The fair sign $\theta$ changes independently with probability $(1-\exp(-\kappa/n))/2$ per step. Given the signs, observations $X_i$ are independent $N(\sqrt{q/n}\,\theta_i,1)$. Consider
$$
 h_i=A_i(X_i)h_{i-1}+b_i(X_i),\qquad h_0\in P,\qquad
 A_i(x) P+b_i(x)\subseteq P
$$
where $P$ is a compact convex polytope with at most $V$ vertices. The coefficients are measurable. They can depend on $i,n$, the probability law, training data and other randomness independent of this record. Of the test readings they can inspect only the current one. Invariance must hold on the **whole** polytope. An observed bound on reachable states would be weaker. Dimension and weights can vary with $n$. Exact real arithmetic is allowed.

Let $Y=p(h_n)$ where $p$ is a real polynomial of degree at most $r\ge1$ and $|p|\le K$ on $P$. Here $r,K$ are fixed as $n$ varies. Define improvement in sign risk over zero by $1-\mathbb E(Y-\theta_n)^2$.

1. For every fixed $\eta>0$, improvement at least $\eta$ requires
$$
 \boxed{\qquad \binom{V+r-1}{r}\ \ge\ c_{q,r,K,\eta}\sqrt n,
 \qquad V=\Omega_{q,r,K,\eta}(n^{1/(2r)}).\qquad}
$$
The same conclusion holds for $|\mathbb E\theta_n Y|\ge\eta$. It even allows a sequence of polytopes, one per time with at most $V$ vertices, with each step mapping the previous one into the next.
2. Conversely, in $2r$ real coordinates a linear update preserving a polytope with $O_{q,\kappa,r}(n^{1/(2r)})$ vertices and a degree-$r$ readout bounded by one gives a **fixed positive improvement**. All the updates commute.
3. More strongly, for any fixed $\epsilon>0$ there is such a family with $\mathbb E(Y-F)^2\le\epsilon$ for $F=\mathbb E(\theta_n\mid X)$. The vertex bound is $O_{q,\kappa,r,\epsilon}(n^{1/(2r)})$. Dimension, Lipschitz constant and readout bound are finite constants allowed to depend on these four parameters. These constants can be large. For $\epsilon<q e^{-2\kappa}/(1+q)$ this fixed-accuracy order is sharp by [the bound on signal power](evidence.md#experiment) and item 1.

The vertex count measures the complexity of certifying invariance. An implementation exploiting structure need never store a list of vertices. In particular the upper constructions use a fixed number of real coordinates. The lower bound does not apply to rotations preserving only a smooth body, affine maps followed by a state-dependent normalization, or coefficients computed by unrestricted attention to earlier readings.

### Readouts beyond polynomials

Suppose $P$ has Euclidean diameter at most $D$, and $p$ is $L$-Lipschitz there. For correlation we can subtract its value at a fixed point, giving $|p|\le LD$. For fixed $\eta>0$ and bounded $D,L$, correlation $|\mathbb E\theta_n Y|\ge\eta$ requires a polynomially growing $V$. The same binomial bound holds with any fixed positive integer $r\ge(2LD/\eta)^2$, with a changed constant. A fixed polytope therefore fails to give positive limiting improvement even with a general uniformly Lipschitz decoder. At fixed dimension, a common bounded cube with arbitrary signed, coupled affine updates is one example. For a cube and a polynomial degree-$r$ head the necessary condition $2^{d r}\gtrsim\sqrt n$ in dimension $d$ is only a lower bound. The matching construction uses a different geometry.

## Lower bound

We use the size lower bound of [Braverman, Garg and Zamir, Tight Space Complexity of the Coin Problem, Lemma 5.16 and the paragraph immediately after it](https://www.ias.edu/sites/default/files/BrGaZa21.pdf). For fixed positive distinguishing advantage between independent coins of parameters $1/2\pm\beta$, an ordered read-once branching program of length $n$ and width $w$ requires $nw=\Omega(\beta^{-3})$. In such a program each layer updates one of $w$ discrete states using the current bit. Fixing random choices by averaging permits the same lower bound for randomized transitions and final decisions. The cited result uses the difference of acceptance probabilities as in their Definition 3.2. We use its size estimate to keep the square-root power. An earlier [retraction notice by Brody and Verbin](https://www.cs.swarthmore.edu/~brody/papers/TheCoinProblemFOCS.pdf) concerns a different proof.

### Simulating an affine state

Write $h_0$ as a mixture of vertices. For each reading $x$, map each incoming vertex through the affine step. Express the image as a mixture of outgoing vertices. Use this as the transition of a randomized finite-state machine. These weights can be chosen measurably by taking the first affinely independent subset containing the image in its convex hull under a fixed ordering, and the corresponding barycentric coordinates. Conditional on the full observation sequence the expected vertex at step $i$ is exactly $h_i$, by affinity.

Use $r$ independent copies conditional on the same readings. Their unordered collection takes at most $\binom{V+r-1}{r}$ values. The transition law depends only on this collection since the copies use the same kernel. For a degree-$r$ polynomial use the symmetric function
$$
 B(v_1,\ldots,v_r)=\frac1{r!}
 \sum_{\varnothing\ne S\subseteq\{1,\ldots,r\}}
 (-1)^{r-|S|}|S|^r p\left(|S|^{-1}\sum_{j\in S}v_j\right).
$$
Homogenize $p$ to degree $r$ using one extra coordinate set to one. Expanding the sum cancels every term that omits an argument. What remains is its symmetric multilinear polarization evaluated on $(v_j,1)$. In particular $B(v,\ldots,v)=p(v)$ and, conditional on the record, $\mathbb E B=p(h_n)$. Since every average is in $P$, $|B|\le 2^r r^r K/r!$ independently of the coefficients and dimension of $p$.

For the Lipschitz version, instead output $p$ of the vertex average. Its conditional expected deviation from $p(h_n)$ is bounded by $LD/\sqrt r$, by independence and the second moment of the sample mean. In both cases there is now a bounded final statistic $Z$ of a finite-state machine with $|\mathbb E\theta_n Z|\ge\eta/2$ if the proposed correlation was at least $\eta$. Risk improvement $\eta$ implies correlation at least $\eta/2$ by expanding the squared loss, so that case follows by changing the constant.

### Producing weak Gaussian observations from weak coins

Condition on the relative signs $\xi_i=\theta_i\theta_n$. They are independent of the final fair sign by symmetry. Write $\mu_i=\sqrt{q/n}\,\xi_i$. The two densities of reading $i$ given $\theta_n=\pm1$ are
$$
 p_i^\pm(x)=m_i(x)(1\pm u_i(x)),\qquad
 m_i=(p_i^++p_i^-)/2,\qquad u_i(x)=\tanh(\mu_i x).
$$
A fixed cutoff suffices for constant advantage. Put $\lambda=C/\sqrt n<1/2$ for sufficiently large $n$, and clip $u_i$ to $[-\lambda,\lambda]$, giving $v_i$. The clipped signal distributions $\tilde p_i^\pm=m_i(1\pm v_i)$ are normalized by symmetry. To sample one, draw a coin $B_i\in\{-1,1\}$ with mean $\pm\lambda$ and then draw from
$$
 m_i(x)\left(1+B_i v_i(x)/\lambda\right).
$$
This last density is nonnegative, integrates to one and is the same kernel under both hypotheses.

The approximation error can be made small uniformly in $n$. Indeed
$$
 \chi^2(p_i^\pm\|\tilde p_i^\pm)
 \le \frac{2q}{n}\int_{|x|>C/\sqrt q}x^2 m_i(x)\,dx.
$$
Use $|u_i(x)|\le|\mu_i x|$ and $1\pm v_i\ge1/2$. The integral goes to zero uniformly since the Gaussian shifts are bounded. Products satisfy $1+\chi^2_{\rm product}=\prod_i(1+\chi_i^2)$ by independence. Hence the total variation distance of each record distribution from its approximation can be made as small as desired by increasing $C$, uniformly for all sufficiently large $n$, using $\mathrm{TV}\le\sqrt{\chi^2}/2$. Accounting for accumulated **squared** error avoids a factor of $\sqrt{\log n}$ in the bias.

Choose $C$ large enough that the bounded statistic still has a constant difference of expectations under the two clipped laws. Scale it into an acceptance probability, reversing its sign if needed. The relative path and auxiliary random choices can be fixed by averaging. The program reads one coin per layer with bias $\beta=\lambda/2$. Its transition samples the observation and then the next unordered collection. This randomized kernel can be incorporated into a single transition on each bit. The size bound gives $\binom{V+r-1}{r}=\Omega(\sqrt n)$ as claimed.

## Matching constructions

### Rotations of several small polygons

Choose any fixed $T>0$. For large $n$ take $r$ pairwise coprime integers $m_j$ all asymptotic to $(T\sqrt n)^{1/r}$. For example, take $A=r!$, $k=\lfloor(T\sqrt n)^{1/r}/A\rfloor$ and $m_j=A(k+j)+1$ for $j=1,\ldots,r$. Any common prime would divide $A(j-i)$, hence $A$, which is impossible. The product $M=\prod_j m_j$ is asymptotic to $T\sqrt n$. Take $c_j$ the inverse of $M/m_j$ modulo $m_j$. Then
$$
 \sum_{j=1}^r c_j/m_j\equiv 1/M\pmod 1.
$$
Indeed multiplication by $M$ gives an integer equal to one modulo every $m_j$.

Use $r$ mutually orthogonal real planes with complex coordinates $z_j$. In each plane inscribe a regular $m_j$-gon with a vertex at one on its unit circle. Take $P$ to be the convex hull of their **union**. It has at most $\sum_j m_j$ vertices and every point satisfies $\sum_j|z_j|\le1$. Start from $z_j=1/r$ for all $j$. For any integer-valued function $a_i(X_i)$ apply
$$
 z_j\longmapsto z_j \exp(2\pi\mathrm i\,c_j a_i(X_i)/m_j).
$$
This block diagonal orthogonal matrix permutes the vertices. By the congruence, after all readings
$$
 r^r\prod_{j=1}^r z_j=\exp\left(\frac{2\pi\mathrm i}{M}\sum_i a_i(X_i)\right).
$$
The real and imaginary parts of the product are degree-$r$ real polynomials bounded in absolute value by one on $P$ by the arithmetic-geometric mean inequality. The sum of vertex counts pays for a product of periods. For example, two polygons with $m$ and $m+1$ vertices suffice for a phase step of $2\pi/(m(m+1))$ by subtracting angles $2\pi/m$ and $2\pi/(m+1)$.

Take $a_i=\operatorname{sign}(X_i)$ and $W=n^{-1/2}\sum a_i$. With $s=2\Phi(\sqrt{q/n})-1$ and $\Phi$ the standard normal CDF, conditional on the signs the summands are independent with means $s\theta_i$. Thus
$$
 \mathbb E[\theta_n W]\ge\sqrt n\,s e^{-\kappa},\qquad
 \mathbb E W^2\le1+n s^2,\qquad
 \sqrt n\,s\to\sqrt{2q/\pi}.
$$
Let $t_n=2\pi\sqrt n/M\to2\pi/T$. By $|\sin x-x|\le x^2/2$, for $T$ sufficiently large the correlation of $\theta_n$ with the imaginary part $\sin(t_n W)$ is at least a constant $c>0$. Multiply this part by $c\le1$. Its risk improvement is at least $2c^2-c^2=c^2$. This proves item 2. On a disk there is no requirement that the step angle be rational, and one plane with angle $t\,\operatorname{sign}(X_i)/\sqrt n$ always suffices for this conclusion.

### Approximating the whole posterior

Fix the desired mean squared tolerance. Work in $L^2$ throughout and make each of the following errors smaller than a quarter of its square root.

1. Partition into a fixed number $B$ of approximately equal blocks. Use the [endpoint estimate](bridges.md#why-a-second-sum-matters), attributing all observations to the last sign of the block. Its root mean square error is $O(1/B)$ also for nearly equal blocks by the same proof with maximal block duration at most $2/B$. Its inputs are $S_j=n^{-1/2}\sum_{i\in j}X_i$. In half log odds it adds $\sqrt q S_j$ after the transition $\phi_{\Delta_j}(y)=\operatorname{atanh}(e^{-\kappa\Delta_j}\tanh y)$, and finally applies $\tanh$. Replace block durations by $1/B$. This costs $o(1)$ uniformly in the inputs. For $\kappa>0$ the duration derivative is bounded on $\Delta_j\ge1/(2B)$, and for $\kappa=0$ the transition is the identity. All state derivatives have absolute value at most one. This yields a fixed continuous bounded function $f(S)$, Lipschitz with constant $\sqrt q$ for the sum norm.
2. Quantize by $D_i=\operatorname{round}(X_i/\delta)$, and set $U_j=\delta n^{-1/2}\sum_{i\in j}D_i$. The per-step rounding error is an odd function bounded by $\delta/2$, apart from a null set. Its conditional mean given the signs is $O(\delta/\sqrt n)$ by comparison with the centered Gaussian in total variation, using the integral of the absolute derivative of the normal density. Conditional independence therefore gives $\|U_j-S_j\|_2=O(\delta)$ uniformly. For fixed $B$ choose the positive constant $\delta$ small enough.
3. Fix a large period $H$. The $U_j$ have bounded second moments, so the probability of leaving $[-H/4,H/4]^B$ is small. Multiply $f$ by a continuous cutoff equal to one there and zero outside $[-H/3,H/3]^B$, with values in $[0,1]$. Extend periodically and approximate it uniformly by a real trigonometric polynomial of period $H$ using the trigonometric Stone-Weierstrass theorem. For example, products of Fejér kernels give bounded approximants. On the central box the uniform error is small. The uniform boundedness controls the error on the remaining event.
4. Choose the polygons with $T=H/\delta$, giving $H_n=\delta M/\sqrt n\to H$. Replace $H$ by $H_n$ in every exponential term. The error is $o(1)$ in $L^2$ since the number of frequencies is fixed, the $U_j$ have bounded second moments and $|e^{\mathrm ix}-e^{\mathrm iy}|\le|x-y|$. For an integer frequency vector $l$ one term uses
$$
 \exp(2\pi\mathrm i\, l^\top U/H_n)=
 \exp\left(\frac{2\pi\mathrm i}M\sum_j\sum_{i\in j}l_jD_i\right).
$$
This is the preceding construction with $a_i=l_jD_i$ on block $j$.

Realize all $N$ frequencies simultaneously in separate planes. Use the convex hull of the union of all $Nr$ polygons, with initial coordinate $1/(Nr)$ in each plane. Multiply every product by $(Nr)^r$ to compensate. This gives $2Nr$ real coordinates and at most $N\sum m_j$ vertices. The fixed finite sum of real and imaginary products is a degree-at-most-$r$ readout with bound and derivative bounded uniformly in $n$ on this polytope. These bounds can grow with the precision required and need not equal one. The construction proves item 3 for all sufficiently large $n$. Finite exceptions can be covered by larger constants, for example by truncating and quantizing each observation and using a finite tree of all prefixes with a linear terminal readout on its probability simplex.

## Interpretation

A linear state equation can preserve the needed fluctuations using rotations. Even with arbitrarily sharp dependence on the current reading, a fixed invariant polygon is different. The result also distinguishes two implementations of binary Bayes. Normalization of the filtered state is nonlinear. In the unnormalized implementation, rescaling each probability matrix independently to be substochastic preserves a simplex with an extra sink, but the terminal ratio need not be uniformly Lipschitz near the origin. Either implementation is compatible with the bound.

Classical work already uses rotations to retain modular information, including [Ambainis and Nahimovs](https://arxiv.org/abs/0805.1686). The question here concerns expected squared error under Gaussian observations over a switching sign, with a real affine recurrence and a polynomial restricted on its entire invariant set. The proof combines a known coin lower bound, an affine simulation and a modular construction. It makes no priority claim.

## Numerical checks

The [population calculation](polygon_test.md) tracks the first two moments without drawing any examples. Let $S_i=\sum_{l\le i}\operatorname{sign} X_l$, $a=e^{-\kappa/n}$, and $s=2\Phi(\sqrt{q/n})-1$. For any angle $x$ the vector of $\mathbb E\cos(x S_i)$ and $\mathbb E\theta_i\sin(x S_i)$ is
$$
 \begin{pmatrix}
 \cos x&-a s\sin x\\
 s\sin x&a\cos x
 \end{pmatrix}^i
 \binom{1}{0}.
$$
Condition on the new hidden sign and use its conditional mean $a\theta_{i-1}$ to obtain this recursion. The second moment of the sine follows from the first coordinate at twice the angle. For the chord rule insert the radius multiplier raised to power $n$ in the first moment and $2n$ in the second. With signal $S$ and output second moment $B$, risk improvement at a prescribed output scale $\lambda$ is $2\lambda S-\lambda^2 B$. We show the best scale in $[0,1]$ using the true population moments.

The [1,560 results](../results/sweeps/polygon/scores.csv) include five laws and 39 lengths. Maximum absolute discrepancy in recomputed moments, scales, angles, radii and risks between 64 and 96 decimal digits was below $4.1\times10^{-42}$. Tests checked short cases by enumerating all latent sign paths and measured bits. At $(\kappa,q)=(1,1)$ the prescribed disk angle $.7/\sqrt n$ gives improvement .17716 at $n=256$ and .17635 at $n=2^{80}$. With interpolation on 32 fixed vertices the improvement goes from .15306 at 256 to .00821 at 4,096. With 128 fixed vertices it reaches .00815 at 65,536. This particular approximation is illustrative. The general vertex bound covers many other ways of choosing a map.

At $n=2^{80}$ the one-, two-, three- and four-plane designs used 9,869,193,292,450, 6,283,055, 64,350 and 7,091 vertices, respectively. All four retained improvement between .17635 and .17637. With four planes and a representative signed count of $2^{40}$, direct normalized complex powers missed the exact answer by 1.91 in binary32 and .000081 in binary64. Computing the residues as integers first brought those errors below $3\times10^{-7}$ and $7\times10^{-16}$. This precision test concerns the unit complex product. Neither a sequence of $2^{80}$ events nor a neural model of that length was run.
