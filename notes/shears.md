# Exponentially many independent forecasts from three complex coordinates

15 December 2026 UTC. The [single-oscillator construction](phase.md) increases the duration of the last command. Here **every command is short**, the state stays on a sphere of fixed radius, and each additional choice doubles the dimension of the linear prediction space needed for a fixed mean squared error. This is a separation for a class of readouts. A two-dimensional affine scan with a periodic readout also solves the problem. The example makes that distinction explicit.

## A controlled quadratic flow

Start with complex coordinates $(z,v,w)=(1,1,0)$. Two prefix commands separately rotate $z$ by $\theta$ and $v$ by $\psi$ at unit angular speed. Their durations are independent uniform draws on $[0,2\pi]$. The remaining commands encode a fair binary string of length $m$ independent of the prefix. For each letter select $(x,y)=(z,v)$ for zero or $(v,z)$ for one. Keep $y$ fixed. Apply two consecutive vector fields, each for time $\pi/2$,
$$
\begin{array}{c|cc}
 & \dot x & \dot w\\ \hline
\text{transfer} & -w & x\\
\text{return} & y w & -\bar y x .
\end{array}
$$
Take the scalar observation $\mathrm{Re}(zv)$ after the letter. A linear sensor also works with a fixed extra letter zero appended and $\mathrm{Re}(z)$ observed there. The first version measures a quadratic function of the six real coordinates.

Both generators on $(x,w)$ are skew Hermitian at every held value of $y$. Thus $|z|^2+|v|^2+|w|^2=2$ **at every instant**. At entry to a letter, $|x|=|y|=1$ and $w=0$. The transfer takes $(x,0)$ to $(0,x)$ and the return takes this to $(yx,0)$ since its generator squares to $-I$. Induction proves the entry conditions for all letters. The state dependence in the return field changes the direction of a rotation. Its duration is fixed, and even its angular speed is one on every example. Away from this set the angular speed is $|y|$. This system uses smooth real vector fields of degree at most two and no state resets.

## Exact error at a cut

Write the angles as a column. Each letter acts modulo $2\pi$ by
$$
 A_0=\begin{pmatrix}1&1\\0&1\end{pmatrix},\qquad
 A_1=\begin{pmatrix}1&0\\1&1\end{pmatrix}.
$$
The final forecast is the function $f_a(\theta,\psi)=\cos(k_a\cdot(\theta,\psi))$, with $k_a=(1,1) A_{a_m}\cdots A_{a_1}$. These $2^m$ rows are distinct. Multiplying a positive row $(p,q)$ on the right sends it to $(p,p+q)$ or $(p+q,q)$. The larger coordinate identifies the last multiplication, and subtraction recovers the preceding row. Repeating until $(1,1)$ recovers the whole word, including its length.

The functions for different words are orthogonal in the uniform probability measure on the two angles, each with squared norm $1/2$. Let the predictions lie in an arbitrary common space of at most $r$ functions of the prefix. Its choice can depend on $m$. Even with access to the complete suffix when choosing coefficients, the **exact minimum average MSE** is
$$
 \boxed{\quad \frac12(1-r/2^m)_+ .\quad}
$$
Indeed the orthogonal projection of the normalized functions onto this space has total squared norm at most $r$ by Bessel's inequality. A span of any $\min(r,2^m)$ of them attains equality. The expectation uses the full continuous prefix distribution and all words with equal weight. Small errors on a few cherry-picked words are compatible with a large average error.

A $d$-dimensional prefix state followed by any number of affine updates whose coefficients depend only on the suffix, with a linear sensor and a bias, has at most $d$ useful directions. Subtract the mean of each predicted function since every target has zero mean. A readout of total degree $p$ in the affine state gives at most $\binom{d+p}{p}-1$ useful directions by the same argument. Thus even with arbitrary prefix encoding, a fixed degree requires $d=\Omega(2^{m/p})$ to maintain MSE bounded below $1/2$ by a constant. The exact optimum is for unrestricted subspaces. Parameter sharing across steps may further restrict the realizable predictions.

### The inexpensive solver

Represent the two prefix angles directly. Apply the same shear matrices with no reduction modulo $2\pi$ and take the cosine of their final sum. Integer entries make all omitted turns irrelevant. Products can be formed in a balanced tree by ordinary matrix multiplication. This is a width-two input-driven linear scan with a nonlinear periodic observation. Large coordinates and sensitivity to rounding are real costs. The bounded quadratic flow keeps its norm exactly in real arithmetic, yet errors in its phase can grow just as fast. The error floor above does not apply to the cosine, modular arithmetic, extra paths across the cut or a network that rereads the prefix to set its suffix coefficients.

## Two consequences beyond polynomial observations

**A nonlinear decoder.** Clip predictions to $[-1,1]$, which can only decrease the error. For each $m$ form the class of functions of the *prefix angles* produced by varying the suffix. If its VC subgraph dimension is $o(m)$, then the liminf of the average MSE is at least $1/2$. For any fixed RMS tolerance $\epsilon>0$, the [packing argument](phase_readout.md) covers this class with $\exp(O_\epsilon(v+1))$ functions when its dimension is $v$. Replacing each row by its cover representative adds at most $\epsilon$ to the RMS error by the triangle inequality. All these representatives span a subspace of dimension $2^{o(m)}$, so apply the preceding bound and send $\epsilon$ to zero.

In particular take an arbitrary fixed-width prefix representation, changed even with $m$, and arbitrary suffix-dependent affine maps of it. Feed the final state to a fixed-size network using the real field, exponentials, comparisons and operations definable from these, as in the [earlier argument](phase_readout.md). The VC dimension is bounded since the network and the final affine map form a fixed definable family with finitely many real parameters. Composing with any common prefix representation cannot increase it. Coefficients may be large, and refitting with length is allowed. An ever-growing computation mixing the history with every new command, or a periodic nonlinearity at arbitrary real inputs, needs a different argument.

**Sensitivity to the prefix.** Let $g_a$ be any predictor with Lipschitz constant at most $L_m$ in either one of the two prefix durations, with the other held fixed, uniformly over suffixes. Here we require this in both coordinate directions. We allow nonperiodic predictions. Integrate $g_a f_a$ by parts in a coordinate with the larger integer frequency $K_a=\max k_a$. At the two endpoints the sine primitive has the same value, so the boundary difference is at most $2\pi L_m/K_a$. The integral term has the same bound. Dividing by $2\pi$ gives correlation at most $2L_m/K_a$ in absolute value. For a row $(p,q)$ the identity
$$
 \frac1{p(p+q)}+\frac1{(p+q)q}=\frac1{pq}
$$
implies $\mathbb E_a[1/(pq)]=2^{-m}$. Thus $\mathbb E_a[1/K_a]\le 2^{-m/2}$ by Cauchy–Schwarz. Dropping the nonnegative prediction power gives
$$
 \mathbb E_a\|f_a-g_a\|_2^2\ \ge\ \frac12-4L_m\,2^{-m/2}.
$$
Any improvement bounded away from zero costs exponential sensitivity. This argument allows the decoder to reread the two durations at every token.

For example a fixed depth softmax Transformer with bounded weights, bounded positions, fixed widths, positive normalization floor and uniformly Lipschitz duration embeddings has a bounded $L_m$ in the maximum token norm. At one head, values are bounded and their weighted sum is a convex combination. Perturbing the values alone costs at most their largest change. For the probabilities, the softmax differential in direction $h$ has components $p_i(h_i-\sum_j p_j h_j)$ and hence one-norm at most $2\|h\|_\infty$. Dot products on bounded sets are Lipschitz with constants independent of the number of tokens. A fixed causal mask just restricts the sum. Combining the finite number of heads, normalizations, residuals and token MLPs preserves both bounds on the fixed-depth output by induction. Fixed additive attention biases do not affect this reasoning. Even polynomial growth of $L_m$ is insufficient. This is a restriction on sensitivity and actual input representation. A sharply varying duration code or a family of increasingly large weights can violate it.

## Where the ingredients come from

The row operations are those of the [Calkin–Wilf enumeration](https://www.maths.ed.ac.uk/~v1ranick/papers/calkinwilf.pdf). [Rabusseau, Li and Precup](https://proceedings.mlr.press/v89/rabusseau19a.html) relate linear recurrent systems to weighted automata. [Korda and Mezić](https://arxiv.org/abs/1611.03537) develop linear prediction by lifting controlled nonlinear dynamics. [Brandoit et al.](https://arxiv.org/abs/2609.32447) study scan compatibility and finite precision for discrete state tracking. For attention regularity see [Castin et al.](https://arxiv.org/abs/2312.14820). This example combines a controlled bounded flow with an exactly flat spectrum at a cut, continuous prefix information and a periodic escape from the linear bound. It is a mathematical test case. No physical device model, general lower bound on parallel execution or priority claim is intended.
