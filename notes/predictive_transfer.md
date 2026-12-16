# Learning an unseen interval from a scalar sensor

15 December 2026 UTC. An extension of the [full-state argument](flow_transfer.md) to a model initialized from a history. We only require consistency of future predictions. The true and learned hidden states can have different dimensions. Everything here concerns population risks under the specified start law.

## What the sensor needs to record

Take a family of true state flows $G_{a,t}$ for commands $a$, with scalar or vector observation $g(x)$. The learned recurrent state is $h=H(x,\xi)$, its readout is $q(h)$ and its update is $F_{a,t}$. $F_{a,0}$ is the identity. For example $H$ produces the state by running an encoder on the past observations and command history ending at $x$. The observed history can be random conditional on $x$. One can generate it as a function of $x$ and an auxiliary independent seed $\xi$ under the usual standard Borel assumption. The learner need not have access to $x$ or $\xi$. We use a single coupling, keeping $\xi$ fixed as $x$ changes in the proof. The smoothness requirement below is on this coupling.

Choose a finite set of diagnostic continuations $W$, including the empty one. Each continuation is a fixed list of commands and durations. Write $F_w$ for their composition in input order, likewise $G_w$. Define the two lists of responses
$$
 P(x)=(g(G_w x))_{w\in W},\qquad
 Q(h)=(q(F_w h))_{w\in W}.
$$
Use the Euclidean norm on this list. Positive fixed weights with a positive weight on the current output just change constants. The required data are current and future sensor readings on $W$, and on **one training transition followed by each of the same continuations**. When the continuations are successive prefixes of one experiment, we can get an entire list from a single record. No observation at the short query time is required.

Suppress $a$ where fixed. Let $\|\cdot\|_2$ include $x\sim\mu$ and the auxiliary seed. Define
$$
 \begin{aligned}
 e(t)&=\|Q(F_tH(x,\xi))-P(G_t x)\|_2,\\
 c(t)^2&=\int_0^{3-t}\|Q(F_{r+t}H(x,\xi))-Q(F_rF_t H(x,\xi))\|_2^2\,dr,\\
 E&=e(0)^2+e(1)^2+c(1)^2+
           \int (e(z)^2+c(z)^2)\,d\nu(z),\\
 d(t)&=\|Q(F_tH(x,\xi))-Q(H(G_t x,\xi))\|_2 .
 \end{aligned}
$$
The $e$ terms require only the measured responses. The $c$ terms use the model alone on observed histories. The last line compares the predictions after an update with the predictions after encoding a history at its true endpoint. It need never be measured. Always distinguish error on the current sensor alone, $\delta=\|q(H(x,\xi))-g(x)\|_2$, from $e(0)$, which includes entire continuations. A model that copies a clean last observation has $\delta=0$ even with imperfect future predictions.

## Sufficient conditions

Use the same two-sided start-density assumption as [before](flow_transfer.md) for the true flows through time three. For some $0<b\le 1/2$ let $I=[b/2,b]$. The learned model must propagate differences measured in the responses. It suffices to have constants $0<\alpha\le L^2<\infty$ such that
$$
 \alpha\|Q(h)-Q(k)\|^2\ \le\
 \int_I\|Q(F_rh)-Q(F_rk)\|^2\,dr
 \le \int_0^3\|Q(F_rh)-Q(F_rk)\|^2\,dr
 \le L^2\|Q(h)-Q(k)\|^2.
 \tag{1}
$$
Only the pairs $h=F_tH(x,\xi)$, $k=H(G_t x,\xi)$ for $0\le t\le2$ matter. This is a property of the **model**. It allows hidden directions that never affect any future response. A hidden coordinate invisible to today's tests but essential tomorrow can violate the last inequality. An update that immediately erases distinguishable information can violate the first.

For a concrete sufficient condition, suppose $Q$ is bi-Lipschitz on reachable learned states and $F_r$ has bounded spatial Lipschitz constants through time three and a lower Lipschitz bound on $I$. Their products give (1). For linear readout and affine learned updates with linear parts $M_r$, let $S$ be the matrix of readout rows after the probes and $K=S^\top S$. The exact check over all states is
$$
 \alpha K\preceq\int_I M_r^\top K M_r\,dr,\qquad
 \int_0^3 M_r^\top K M_r\,dr\preceq L^2 K .
$$
In particular if $M_r$ is orthogonal and $K$ positive definite we may take $\alpha=|I|/\kappa(K)$, $L^2=3\kappa(K)$. Approximate rank at training points alone does not certify (1). A model that outputs one number at a time may still have a perfectly conditioned stack of future readings.

Finally assume $D(u)=Q(F_uH(G_{3-u} x,\xi))$ on $[0,3]$ has bounded $H^s$ norm in time with values in the Hilbert space of square-integrable responses, for some integer $s\ge1$. This is an assumption about regularity in the duration and about how the encoder varies along the true trajectories. Rough histories or a nonsmooth encoder can break it. No derivatives are needed for the linear comparison below.

## Transfer to a shorter time

Write $D_j=\int\sin^2(\pi jz)\,d\nu(z)$ and
$$
 B_s(t,\epsilon)=\sup_{j\ge1}\sin^2(\pi jt)\min(j^{-2s},\epsilon/D_j),
$$
with $\epsilon/0=\infty$. If $E\le\epsilon\le 1$, then for $0\le t\le2$,
$$
 \boxed{\begin{aligned}
 d(t)^2&\le C\left[c(t)^2+t^2\epsilon+B_s(t,\epsilon)\right],\\
 \|q(F_tH(x,\xi))-g(G_t x)\|_2^2
 &\le C\left[\delta^2+c(t)^2+t^2\epsilon+B_s(t,\epsilon)\right].
 \end{aligned}}\tag{2}
$$
In particular an imperfect prediction of the probe suffixes need not cost a fixed error at tiny $t$. Exact current readout suffices to avoid that cost. For a fixed time the bound linear in $E+c(t)^2$ requires only $\sup_j\sin^2(\pi jt)/D_j<\infty$, with $0/0=0$. This criterion will also be necessary over the classes below.

**Proof.** True endpoint density gives
$$
 d(t)^2\le 2e(t)^2+2M e(0)^2
$$
with $M$ the upper density bound. In $D(r+t)-D(r)$ substitute $z=G_{3-r-t}x$. The difference becomes
$$
 Q(F_{r+t}H(z,\xi))-Q(F_rH(G_t z,\xi)).
$$
Insert $Q(F_rF_tH(z,\xi))$. Because the seed is held fixed and remains independent after the change of variables, the two-sided density bounds hold on the product space with the same constants. Apply the triangle inequality in squared form, integrate in $r$ and use (1). This gives
$$
 \begin{aligned}
 \int_0^{3-t}\|D(r+t)-D(r)\|_2^2\,dr&\le C[c(t)^2+d(t)^2],\\
 d(t)^2&\le C\left[c(t)^2+\int_I\|D(r+t)-D(r)\|_2^2\,dr\right].
 \end{aligned}
$$
For the second line first compare at fixed start law and apply the lower density bound to the difference of $D$ afterwards. There is no need to apply the lower bound of (1) separately at each $r$. We have recovered exactly the two inequalities needed by the [periodic extension proof](flow_transfer.md#proof-of-the-upper-bound), with $d(1)^2+\int d(z)^2\,d\nu(z)\le CE$. Applying it in this response space gives the first result. For the second take the current-output component and bound the current reconstruction error at the true endpoint by $\sqrt M\delta$ in norm. This proves (2).

## One sensor suffices for the lower bound

Consider the ordinary two-dimensional torus with uniform measure. Take
$$
 G_t(x,y)=(x+t/3,y+t/5),\qquad g(x,y)=\cos(2\pi x)+\cos(2\pi y).
$$
Four readings at $0,1,2,3$ form an invertible linear transformation of the sine and cosine pairs. Indeed the complex Vandermonde nodes $e^{\pm2\pi i/3},e^{\pm2\pi i/5}$ are distinct. The four past readings at $0,-1,-2,-3$ also recover the initial point. Use this fixed encoder, $q=g$ and future continuations of zero through three unit steps.

For $p(x)=w\sin(2\pi\cdot 3j x)$ add $p(x+t/3)-p(x)$ to the true second coordinate to define $F_t$. This is an exact shear conjugate of the translation. All integer maps agree with truth, so the probe matrices coincide, $e(0)=e(1)=0$ and (1) holds uniformly for $|w|\le c j^{-s}$. The current scalar error squared, integrated over $y$ at a fixed horizontal position, is $2\sin^2(\pi[p(x+t/3)-p(x)])$. Averaging over $x$ gives a quantity comparable to $w^2\sin^2(\pi jt)$ for small fixed $c$. The same is true of the squared error of the response stack. The regularity bound follows by taking up to $s$ derivatives of the translated wave. Set $w$ proportional to $\min(j^{-s},\sqrt{\epsilon/D_j})$ and vary $j$.

For the remaining term add a velocity proportional to $\sqrt\epsilon$ to the second coordinate instead. The four probes remain uniformly conditioned by continuity for a sufficiently small prefactor. Their squared errors, including the probes at initialization, are $O(\epsilon)$ and the squared current error is bounded below by a constant times $t^2\epsilon$. Thus (2) has matching worst cases at a **single scalar sensor** for exact flows with perfect current readout. Even the training records built from multiple long continuations have the same obstruction. With finitely many other durations the exact linear criterion is again membership in their integer span together with one.

## Changing commands

Use a common set of tests for every command. Suppose each true prefix of a query word sends $\mu$ to a law with density at most $M_i$ times that of $\mu$ before command $i$. Suppose the learned suffix after $i$ has response Lipschitz constant $L_i$ at the pairs being compared, now at the **specific suffix**, not just on average as in (1). For a word with successive transitions $(a_i,t_i)$, the final sensor error in norm is at most
$$
 \sqrt{M_{\rm end}}\,\delta+\sum_i L_i\sqrt{M_i}\,d_{a_i}(t_i).
$$
To see this, replace learned transitions by true ones from the beginning of the word, resetting to $H$ at each moving boundary only in the proof. Adjacent terms differ by one learned transition versus a re-encoding at its true endpoint followed by the same learned suffix. No reinitialization or inverse is needed at deployment. Growth of $M_i$ or $L_i$ can make this bound weak.

**Why test across commands?** On a unit sphere let the only readout be the first coordinate $x$. A true command A rotates around the first axis at rate $+\pi/2$ and the learned command rotates at $-\pi/2$. Both B commands rotate about the third axis at $+\pi/2$. Even from the same exact initial state, the two predictors agree on every pure A or pure B record, at every duration. After A for one then B for one they return $z$ and $-z$, respectively, giving mean squared disagreement $4/3$ under uniform starts. A probe set containing the current readout, B for one, and A then B for one gives $Q(h)=(x,-y,-z)$ for the candidate. It is an isometry, and its disagreement with truth is exposed directly. Testing only the pure trajectories misses exactly the hidden sign. This counterexample holds even with access to a perfect initial state.

## Precedents and scope

A state described by answers to future tests is the basis of [Littman, Sutton and Singh's predictive representations](https://web.eecs.umich.edu/~baveja/Papers/psr.pdf) and [Rudary and Singh's nonlinear predictive states](https://papers.neurips.cc/paper_files/paper/2003/file/72e6d3238361fe70f22fb0ac624a7072-Paper.pdf). Stable recovery of states from delays has its own conditioning theory, including [Yap and Rozell](https://arxiv.org/pdf/1010.5938) and [Ng and Kutz on irregular samples](https://arxiv.org/pdf/2608.14001). [Barański, Gutman and Śpiewak](https://arxiv.org/pdf/2401.15712) analyze prediction and dimension for typical observables and insufficient delays. Predicting the initial state from past observations to fit a continuous-time model is directly related to [Beintema, Schoukens and Tóth](https://arxiv.org/pdf/2204.09405).

[Petreczky and van Schuppen](https://arxiv.org/pdf/1010.5160) give realization conditions for switched linear input-output systems from finite coefficient data. [Rácz, Petreczky and Daróczy](https://arxiv.org/pdf/2503.13766) give a finite-sample parameter bound for a partially observed, quadratically stable linear switched system. Those questions differ from the population cost of a duration absent from the data. The part to investigate for originality is the sharp timing dependence with a predictive metric and fixed probe suffixes. No priority claim is assumed. The result presupposes informative probes and propagation bounds. It neither learns the probes automatically nor turns an empirical validation loss into a population guarantee.
