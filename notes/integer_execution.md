# Robust execution with integer states

Exploratory, 14 December 2026 UTC. Study only the [five previously identified fits](../results/sweeps/sparse_pilot/witnesses.json) for which the learned table was correct and a real-arithmetic mistake was certified. These fits come from one system and one training seed. Do not use this conditional fraction as a learning success rate. The previous [real-valued correction](sharpening.md) promises nothing by itself about machine rounding. This experiment defines an explicit integer recurrence and a sharper test for its invariants. It is separate from the frozen action sweep.

## Arithmetic

Try widths $b=4,5,6,7,8$ with $D=2^b-1$. Quantize each transition softmax probability to the nearest multiple of $1/D$ with a directed integer enclosure. Require both ends to round to the same integer. Keep the resulting nonnegative integers $T_{aij}$, without renormalizing rows. Reject a zero row. Use the largest absolute decoder weight to scale the decoder to a signed grid of magnitude $2^{b-1}-1$, rounding to nearest with ties to even using exact rationals.

State $h$ and current command $u$ are nonnegative integer vectors of sum $D$. Form $P_j=\sum_{i,a}h_i u_a T_{aij}$. Raise every entry to the same positive integer power $q$ and normalize to a total of $D$. Each coordinate may be rounded up or down while preserving the total. For concrete execution use largest remainders, ties resolved toward lower indices. Then allow an adversary to move one unit of mass to any other coordinate. The command may likewise have one unit moved away from its intended symbol on **every** step. Start within two units of the intended state. Evaluate the integer linear decoder after the disturbance.

This is a low-bit stored state with wide temporary arithmetic. $P_j$ is at most $D^3$. For 8 bits and eight states, $q\le64$ allows up to 1,536 bits for a powered entry, plus bits for sums and scaling. Use Python integers. The protocol offers no assertion about default floating-point inference or speed.

## Exact one-step cap condition

Use the learned argmax table from the float weights. Check a strict decoder win over each cap by minimizing each linear margin over its vertices. For each starting state $i$ and symbol $a$ let the desired next index be $d$. For all product vertices $h=(D-2)e_i+2 e_k$, $u=(D-1)e_a+e_c$, require $P_d>0$ and

$$
(D-1)\sum_{j\ne d}P_j^q\le P_d^q.
$$

This is equivalent to normalized target mass at least $D-1$ before rounding. Then its floor is at least $D-1$ and an adversarial transfer leaves it at least $D-2$. The ratio vector $(P_j/P_d)_{j\ne d}$ at any point in the product of the two caps is a convex combination of vertex ratio vectors, with weights proportional to the product interpolation weights times the positive vertex denominators. The sum of their coordinatewise $q$th powers is convex. Its maximum occurs at a vertex. Induction proves the invariant for all words, all admissible command errors, roundings and transfers. The earlier maximum-rival bound discards information about which rivals can be large together.

Conversely, all product vertices are legal integer inputs. If target mass is below $D-1$, round that coordinate down and distribute the remaining indivisible units by rounding a suitable subset of the other fractional coordinates up. This is possible because the sum of all fractional parts is an integer. A single transfer from the target then leaves fewer than $D-2$ units, or the mass was already too low. Failure is exact for this uniform invariant and the allowed rounding class. It need not imply an incorrect prediction under a particular rounding convention. A zero denominator makes the transition invalid.

Find the smallest integer $q$ in [1,64] passing the vertex check. If any rival ties or exceeds its target the bound is impossible. Otherwise the ratios are below one and the test is monotone in $q$. Save a failing vertex at $q-1$ or at the upper limit. Check the extracted machine against the known task after power selection, and compare with hard table lookup. A deterministic table takes an argmax at every step. With one unit of command disturbance and independent one-unit changes of a one-hot state it trivially has the same guarantee. This concerns reliable probabilistic execution of a learned rule, with no claim of necessity.
