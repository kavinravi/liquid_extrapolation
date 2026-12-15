# Recovering new endpoints from scalar outputs

Consider an unknown linear switched system starting at zero. For an action $a$ consisting of a mode and a duration, the update and output are

$$
x'=A_a x+b_a u,\qquad y=Cx'.
$$

The input $u$ is held throughout the command. Different modes can have noncommuting matrices. No internal state is measured. For each individual mode assume the augmented matrices

$$
T_a=\begin{pmatrix}A_a&b_a\\0&1\end{pmatrix}
$$

are samples of an invertible continuous semigroup in the duration. No semigroup relation is assumed **between** modes. We are given the action sequence and only scalar input and scalar output channels.

## Identification

For each nonempty word of actions $a_1\ldots a_j$ define its moment $M(a_1\ldots a_j)=C A_{a_j}\cdots A_{a_2} b_{a_1}$. This is the final response to a unit impulse at the start. The first three moments over four actions comprise 4, 16 and 64 numbers. The [implementation](../scripts/realize.py) estimates them in three ways.

* In a labeled set, group trajectories by the first $j$ actions. Regress the $j$th scalar output against the $j$ drives with no intercept. Its first coefficient equals the moment in the noiseless case if the regression has full column rank. This uses observations at three steps of each training sequence.
* In a **cold** query, use all $4^3$ three-action words, once each with first drive $+0.75$ and $-0.75$, two remaining drives zero. Divide output differences by 1.5. Average matching shorter prefixes. The teacher supplies 384 scalar outputs.
* In a **warm** query, use all those pairs after each of 16 random histories with the same last two random drives in both members of each pair. Average the differences. Every path has length 24. For a linear switched system, the contribution of past history and later drives cancels. For a Transformer this tests responses around typical histories, with much more compute. Save all 49,152 outputs.

Form $H_{s,p}=M(ps)$ and $(H_a)_{s,p}=M(pas)$ with $p$ a single action and $s$ empty or a single action. Columns and rows of these 5 by 4 matrices are ordered in a common basis across the four actions. They factor as $H=OR$ and $H_a=OA_aR$ where $R$ collects columns $b_p$ and $O$ stacks $C$ and $CA_s$. The pilot and replication assume two coordinates. Use the leading two singular values of $H=U\Sigma V^\top$, take $\hat O=U_2\sqrt{\Sigma_2}$ and $\hat R=\sqrt{\Sigma_2}V_2^\top$, and recover

$$
\hat A_a=\hat O^\dagger H_a\hat R^\dagger,\quad
\hat b_a=\hat R_{:,a},\quad \hat C=\hat O_{\emptyset,:}.
$$

This is a small instance of classical realization from impulse data. See [Ho and Kalman](https://ntrs.nasa.gov/citations/19670049337) and the [finite Hankel algorithm for switched systems](https://arxiv.org/pdf/1103.1343). Neither the factorization nor learning an input-output model alone is a novelty claim.

## Why this determines the endpoint

Suppose the true dimension is **at most two** and $H$ has rank two. The true $O,R$ then both have rank two. Two full factorizations have the same column space, so there is one nonsingular $S$ with $\hat O=OS$ and $\hat R=S^{-1}R$. Substituting in the shifted matrices proves $\hat A_a=S^{-1}A_a S$. Thus every fitted augmented matrix is conjugate to the true one by the **same** block diagonal matrix with blocks $S$ and $1$. The readout changes accordingly. No matching of independent eigenvectors across modes is needed.

For either mode, integer combinations of sampled durations now give the true augmented map by [composition and inversion](transport.md) in those coordinates. Changing the drive at the next command just replaces the last scalar with the new drive. The common state basis still cancels. Any finite word of such commands gives the unique scalar response. The lattice with step 1/32 is sharp in the worst case. For example, rotations differing by 32 turns per nominal unit agree at both sample times. Off that grid, choose a base phase so the scalar projections differ. This is a worst-case statement, not a claim about ambiguity of every individual system.

The dimension bound matters for a finite three-step experiment. The argument does not infer the absence of unobserved higher-order responses from three moments. It also assumes the short factors have full rank. A minimal two-dimensional system can have collinear input columns and require longer prefixes. Finally, a small second singular value can amplify error. The pulse estimates of nonlinear teachers need not satisfy the same low-rank identities or commute within a mode. Repeated inverses can then diverge. The [tests](../tests/test_realize.py) separate exact realization, rounding of pulse labels and failure from inadequate excitation.
