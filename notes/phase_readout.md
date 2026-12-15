# What if attention can use both times and the readout is nonlinear?

14 December 2026 UTC. This extends the [rank calculation](phase.md) to a **fixed number of tokens** with any real weights, even weights refitted separately for every test horizon. The result is asymptotic. The finite constants can be very loose. We give a direct proof using a row cover so the assumptions and the size of that limitation are visible.

## The statement

Consider any predictor taking a preparation prefix indexed by $E\in[1/4,3/4]$ and a final time $t\in[0,T]$. Let $\mathcal F_T$ be the class of its time responses obtained by varying **the prefix** for the chosen weights. Use the uniform time probability or the uniform distribution on $t_j=j+1/2$, $0\le j<4m=T$. Clip outputs to $[-A,A]$, $A=\sqrt{3/4}$. Write $v_T$ for the VC dimension of the subgraphs of these functions, i.e. the largest number of pairs $(t,c)$ admitting every binary labelling by the tests $f(t)>c$ for $f\in\mathcal F_T$. Assume measurable responses. If
$$v_T=o(\log T)$$
the average squared error against $\sqrt E\cos((\pi/4+\pi E/2)t)$ has liminf at least $1/4$. Average over independent uniform $E,t$ in the continuous experiment or the exact discrete product grid in the rank calculation. The zero predictor attains the limit. The same conclusion holds before clipping since each reference lies in the clipping interval.

This condition is meaningful even for time encodings that oscillate arbitrarily quickly. Suppose the terminal output has the form
$$F_\theta(H(E),G(t))$$
where both feature vectors have fixed dimension. Their maps can be arbitrary, including changed with $T$ and trained. Let the **joint** computation $F$ be a fixed finite formula over real arithmetic, comparison, exponential, and analytic functions restricted to fixed compact boxes where they extend analytically past the boundary. Then the condition holds, uniformly over $\theta,H,G$. Indeed the subgraphs in the variables $(g,c)$ are uniformly definable, with $h$ and $\theta$ as parameters, in the o-minimal real field with exponential and restricted analytic functions. This implies finite VC dimension by [Onshuus and Quiroz, 2015, Facts 1.11–12 and Theorem 1.17](https://alea.math.cnrs.fr/articles/v12/12-36.pdf#page=6). Pullback by the common map $(t,c)\mapsto(G(t),c)$ cannot create a shattered set. Restricting the parameters to the available prefixes and fitted weights also cannot increase dimension. The feature maps themselves need not be definable.

Consequences at a fixed token count include the following.

* A standard fixed-size causal Transformer on the three inputs qualifies, even if attention sees each duration, with softmax, layer normalization with positive epsilon, SiLU, gating, residuals and arbitrary separate time features. Tanh and sigmoid GRUs and fixed numbers of such operations also qualify. All of these claims concern the stated operations in real arithmetic.
* A bank of arbitrary prefix-independent affine transitions through the last hold may even use exact rotations. Supply its full matrix and translation as $G(t)$ and the state as $H(E)$. A fixed-size ordinary neural decoder after this transition qualifies. The activation need not be polynomial. Similarly a fixed dictionary of duration harmonics can be placed among the suffix features. A sine of a sum of a prefix phase and a time-only phase separates into sine and cosine features by the addition formula.
* An exponential decay with a rate computed from the entire history and multiplied by $t$ still qualifies under these operations. A sine of a **product** of the stored frequency and a growing time is outside this argument. The two-coordinate solution in the rank calculation does exactly that. Either a nonlinear state update or an input-derived auxiliary scan can supply the frequency. State feedback by itself confers no guarantee.
* An unbounded number of repeated internal steps as $T$ grows changes the formula. So can growing width, increasing memory, a periodic primitive on unbounded joint inputs, or an adaptive solver. The theorem does not exclude those strategies or give a useful hardware threshold by itself.

## Proof

Fix $0<\delta<A$. For $v=v_T$ a cover of the clipped row class in RMS time error $\delta$ needs at most
$$K=(20 e A^2/\delta^2)^{2v}$$
members. Here is a short bound. For any finite set of $M\ge2$ rows with pairwise RMS distance greater than $\delta$, draw times independently and thresholds independently uniform on $[-A,A]$. Each pair differs in its binary tests with probability $\mathbb E|f-g|/(2A)>\eta=\delta^2/(4A^2)$ since $|f-g|\le2A$. With $n=\lceil 3\log(M)/\eta\rceil$ samples the union bound guarantees a draw giving distinct test strings. Then $v\ge1$. If $n<v$, $\log M<v$. Otherwise the Sauer bound gives $M\le(en/v)^v$. For completeness, splitting a binary family on its last coordinate leaves its union on the preceding coordinates of dimension at most $v$, and the intersection of dimension at most $v-1$. Induction gives the sum of binomial coefficients through $v$. Weight by $(v/n)^j$ and apply the binomial theorem to get the displayed exponential bound. Since $n\le5\log M/\eta$, $x=\log(M)/v$ obeys
$$x\le\log(5e/\eta)+\log x\le\log(5e/\eta)+x/2.$$
This proves the cover bound by maximal packing. If $v=0$ all rows agree. The argument is a coarse alternative to sharper [VC packing results](https://www.cs.columbia.edu/~djhsu/coms4995-s20/haussler-packing.pdf).

Replace every clipped row by its nearest cover element, breaking ties by index. The resulting predictor has separation rank at most $\lfloor K\rfloor$. Its overall RMS differs by at most $\delta$ from the clipped predictor's RMS error. Hence the original RMSE on the grid is at least
$$
(\sqrt{D_m(\lfloor K\rfloor)}-\delta)_+ .
$$
Apply the continuous rank bound analogously. For each fixed $\delta$, $K=T^{o(1)}$, so the limit inferior of RMSE is at least $1/2-\delta$. Send $\delta$ to zero. This also shows that for fixed error strictly below $1/2$, $v_T=\Omega(\log T)$ is necessary. The order is sharp **as a row complexity requirement**. Round $E$ to an $O(1/T)$ grid and use its exact waveform. A sufficiently small spacing constant gives the desired accuracy by the derivative bound in the rank calculation. The resulting class contains only $O(T)$ rows and therefore has subgraph dimension $O(\log T)$. That lookup counts neither storage nor arithmetic as free in an implementation.

## Relationship to prior work

[Ziyin, Hartwig and Ueda, NeurIPS 2020, §3](https://proceedings.neurips.cc/paper_files/paper/2020/file/1160453108d3e537255e9f7b931f4e90-Paper.pdf#page=3) analyze extrapolation of fixed feedforward networks along a ray, including the ReLU and tanh cases. [Dooley et al., 2026 preprint](https://arxiv.org/abs/2609.31999) study VC and split VC dimension for real-valued Transformers. [Kratsios et al., 2026 preprint](https://arxiv.org/abs/2605.07097) study definable network classes and sample complexity. Our use of these ideas takes a measurable family of terminal predictions, allows arbitrary prefix-only and suffix-only features, and converts its row covering number into an error bound via a specific driven oscillator. A large asymptotic lower bound does not demonstrate which model will win at 32 or 512 time units.
