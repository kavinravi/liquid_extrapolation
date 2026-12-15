# What if the block is a string of bits?

Companion to the [continuous block result](pulse_blocks.md). We can remove the continuity premise by counting separated inputs. This gives one result for ordinary binary32 commands and another with precision increasing with horizon. Both statements concern the mathematical recurrence applied to the specified rounded inputs. The decoder may be arbitrary. It receives the exterior and the encoded block, and cannot revisit the block.

## One word is insufficient at 189 commands

For each fixed nonlinear system in the coefficient box, any deterministic summary of **at most 32 bits** for a particular four-command block must sometimes incur absolute terminal error above $1/3$, even if every pulse is representable in IEEE binary32. This holds for discontinuous encoders too. The target is bounded for every sequence.

Use two growing pairs and the two alternative prefixes from the [87-command proof](pulse_blocks.md#a-short-case-with-ordinary-pulse-sizes). In the block let each pulse vary independently over
$$
\{j\,2^{-19}:-40000\le j\le 40000,\ j\in\mathbb Z\}.
$$
Each is representable exactly. There are $80001^2>2^{32}$ possible blocks. Two different blocks $u,v$ must have identical codes. We will separate *any* such pair with a common exterior. The exterior can be selected after finding a collision.

1. **Prefix.** Round the alternative nonzero first pulse to nearest binary32. Its value after applying $F$ still differs from $-0.4$ by less than $10^{-7}$, using $|F'|\le1.5$. At either prefix, the block output difference is $\Delta u_2-G \Delta u_1 A_x$, where $\Delta u_i=u_i-v_i$ and $A_x$ averages $(1+b_*t^2)^{-3/2}$ over the segment joining $F(x)+u_1$ and $F(x)+v_1$. If the segment collapses, use the value at that point. The pulses have magnitude below 0.077, so the previous bounds of $0.959$ from below and $0.865$ from above at the respective prefixes still hold. If $\Delta u_1\ne0$, at least one absolute difference is at least $0.09G|\Delta u_1|/2$. If $\Delta u_1=0$, the absolute difference is $|\Delta u_2|\ge2^{-19}$. The larger separation is always at least $0.05625\cdot 2^{-19}$. Select this prefix. Both block outputs have magnitude below 0.8.
2. **First recentering.** Apply the contracting pair from the short proof. The absolute derivative exceeds $0.2$. Subtract the average of the two unforced results, rounding this common pulse to binary32. Its magnitude is below 0.53. The two positions are within $6\cdot10^{-8}$ of centering, in the sense that their mean has at most this magnitude. Their half separation is at least $0.005625\cdot2^{-19}$. The two positions each have magnitude below 0.53 because the uncentered values are in $[-0.52,0.52]$.
3. **Second recentering.** Use a growing pair. Its absolute derivative exceeds $0.35$ on $[-0.53,0.53]$, since $1.25/(1+4.34\cdot0.53^2)^{3/2}>0.35$. The map is odd and 1.5-Lipschitz. The average of the two unforced positions therefore has magnitude at most $9\cdot10^{-8}$. Round its negative to binary32 as a common pulse. The residual mean has magnitude below $10^{-14}$. The half separation is at least $0.35\cdot0.005625\cdot2^{-19}$. Hence the positions have opposite signs and both magnitudes exceed $3.7\cdot10^{-9}$.
4. **Amplification.** Use 90 more growing pairs with zero pulses. Since $3.7\cdot10^{-9}(5/4)^{90}>1$, the reciprocal-square identity in the continuous proof implies the two final magnitudes exceed $1/3$. The signs differ. There are $1+4+2+2+180=189$ commands.

No counting of time steps as samples is needed. This example is a small constant-size lower bound. In particular, a model with many dimensions has far more than 32 bits. A serial model that has already seen the prefix can use that information when reading the four commands. The proof is about the cost of a standalone summary that must work with any prefix and suffix.

## At increasing precision, a quadratic worst-case bit cost

For any $m\ge1$, allow pulses on a uniform binary grid of spacing $h=2^{-144m}$ within the same bounded input range. With $T=866m+3$ commands, an independent block summary that guarantees absolute error at most $1/3$ on every input needs at least $m^2$ bits. Simply recording the pulses costs $O(m^2)$ bits. Thus the scaling for this input precision is sharp. The assertion does not keep the number of bits per input fixed while increasing length.

Use the [balanced schedule and constants](pulse_blocks.md#proof) with $\lambda=2^{-54m}$. Each of the $m$ variable block pulses belongs to $\{j 2^{-71m}:0\le j<2^m\}$. All are on the specified grid, and every pulse vector has norm at most $\sqrt m\,2^{-70m}\le\lambda/(2048m^2)$.

Take two distinct such vectors $u,v$ and let $w=(u-v)/\|u-v\|$. Choose a common prefix $x$ for direction $w$ using step 2 of the continuous proof. Since the directional second derivative bound there holds at all points in all unit directions, the symmetric Hessian has operator norm at most $512m^2$. Along the segment between $u$ and $v$, the derivative in direction $w$ differs from its value at zero by at most $\lambda/4$. The derivative thus keeps the same sign and magnitude at least $\lambda/2$. Integrating shows an output difference of at least $\lambda 2^{-71m}/2$.

With the ideal prefix and common recentering of step 4 the opposite positions therefore have magnitude at least $\lambda 2^{-71m}/8=2^{-125m-3}$. Round the prefix and recentering pulse to the grid of spacing $h$. The derivative in the initial state has magnitude at most 3 across the block, and the recentering step has Lipschitz constant at most 1.5. Thus the combined perturbation of either position is below $6h$. Both magnitudes are at least $2^{-125m-4}$ with opposite signs. After $432m$ growing pairs their magnitudes exceed $1/3$, using $(5/4)^{16}>2^5$ as before.

This gives a separating exterior for every pair of the $2^{m^2}$ possible blocks, so they all need distinct codes. Here space means the log base two of the number of possible messages, or the length of a fixed-size binary message. No restriction is placed on computation time.

A serial predictor needs only $O(T)$ bits of state at this input precision for a uniform constant error target. Under a single command the Euclidean Lipschitz constant is at most $\sqrt{D}\max(s,1/s)=\sqrt G<2$ by the two metric changes and radial contraction. Rounding each coordinate after each update to spacing $2^{-2T}$ incurs at most $2^{-2T}$ Euclidean error per command. Propagating these errors by a geometric sum gives total error below $2^{-T}$. Bounded nonlinear trajectories need only a constant number of integer bits. This counts stored state after each step, with exact evaluation followed by rounding. The two settings have different information access.
