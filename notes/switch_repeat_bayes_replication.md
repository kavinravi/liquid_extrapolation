# Does the value of repetition survive a new draw?

15 December 2026. [Two-world construction](switch_repeat_bayes.md) · [Posterior estimator](../scripts/switch_repeat_bayes.py) · [Minimax theory](switch_repeats.md)

## Decision procedure

The 16 pilot draws suggested that using many starts with a moderate repeat count recognized a fixed difficult pair, whereas using a single start failed. For example with 16,384 labels the fractions of uncertainty remaining at $R=1,256,1024,16384$ were .967, .208, .079 and .687. On the moving pair the lowest pilot mean was above .93. These results motivated a fresh Monte Carlo check of the exact inference problem.

Replicate with 256 independent draws 58101–58356. Use the pilot protocol with label budgets 4,096, 16,384 and 65,536. Use the original list of repeat counts up to 4,096 and include $R=n$ at each budget. Reuse $R=1$ for both alternatives. Report every case and the five diagnostic forecasts at all four horizons. Pair both worlds and all alternatives and repeat counts within a draw. The 43 distinct designs give 110,080 integrated loss records and 22,016 noisy observation vectors. The pilot data remain separate.

Use the fraction $4P(1-P)$ of posterior uncertainty about the world as the primary quantity. Average the two true worlds with equal weights within each draw. These draw values are independent and in $[0,1]$. Use one two-sided simultaneous Hoeffding bound across **all 43 means** with half-width
$$
 \sqrt{\log(2\cdot43/.05)/(2\cdot256)}.
$$
Clip endpoints at zero and one. These bounds concern Monte Carlo error with a known distribution and do not require normal errors between draws.

* For the fixed pair at every budget compare $R=256$ to both $R=1$ and $R=n$. Require the entire interval to lie below the comparison interval with a gap of at least .05. Keep other repeat counts visible. Also report all intervals on the moving pair and check whether each lower bound exceeds .70.
* Report the actual and posterior expected integrated loss, its decomposition and classification error descriptively. The full loss includes estimation of the signs, whereas the primary quantity isolates uncertainty about speed. The moving pairs change the true frequencies and horizon along with the cap. They are a check of a family of obstructions and do not estimate causal gains on an unchanged system.

## A separate analytic check

For fixed $n,R,K$ in the pilot notation, let $P_0,P_1$ be the distributions of all observations and inputs under the two hypotheses, integrating out signs. With equal priors the expected fraction remaining is
$$
 \int \frac{2\,dP_0\,dP_1}{dP_0+dP_1}
 \ \ge\ \left(\int\sqrt{dP_0\,dP_1}\right)^2
 \ \ge\ \exp(-D(P_0\Vert P_1))
$$
by Cauchy–Schwarz and Jensen. For $T$ uniform on $[.5,1]$ let $m_k=\mathbb E T^k$. Put $a=(\omega\nu/c)^2$. The contribution to this relative entropy on the first two thirds is at most
$$
 D_0=\tfrac n2\left(\omega^2\nu^2/c^2\right)^2
                (m_4/4+\omega^2 m_6/36).
$$
Indeed $\cos x-\cos(x/c)$ has magnitude at most $x^2\nu^2/(2c^2)$. Integrating that bound also controls $\sin x-c\sin(x/c)$ by $|x|^3\nu^2/(6c^2)$.

On a sign cell let $V=\sum b_i^2$ conditional on the observed design. Under the base law $z$ is centered Gaussian with variance $V$. The divergence contribution $V/2-\mathbb E\log\cosh z$ is bounded by both $V/2$ and $V^2/4$, using $\log\cosh z\ge z^2/2-z^4/12$. The inequality follows by differentiating twice since $|\tanh z|\le|z|$. A unit sine profile over the last third has second and fourth moments 1 and $9/2$ over the whole input space. Expand $\sum V^2$ as individual squared terms, pairs in the same block and pairs from different blocks hitting the same cell. The bound on this part is
$$
 D_1=\min\left\{n a m_2/2,\
 \frac{n a^2}{4}\left[\tfrac92 m_4+
             \tfrac92(R-1)m_2^2+(n-R)m_2^2/J\right]\right\}.
$$
Hence $\exp(-D_0-D_1)$ is a conservative, finite-sample lower bound on the **expected** uncertainty. It does not bound the result on any particular draw. Print it alongside the simulated interval. In the moving-pair replication the smallest computed analytic bound is just above .747. The Monte Carlo comparisons still use the rules above.

## Budget

Keep common inputs once, both worlds' answers, latent sign tables, per-cell likelihood scores and every scalar comparison. Replay all results. Allow four low-priority CPU workers up to 20 minutes each including replay and a further 15 minutes for summary and audit. Allow 10 GiB private storage. No GPU.
