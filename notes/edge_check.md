# Checking full-range coverage on the training records

14 December 2026 UTC. This diagnostic follows the [interval replication](exposure_replication.md) and the [full-range calculation](edge_rate.md). The passive recovery scores and estimated support endpoints are available. Before measuring the maximum actual residual over training, choose a fixed alternative to the linear plant,
$$
  g_0(r)=2r,\qquad g_1(r)=2r+6(r-1.8)_+^2.
$$
For this field pair use $c=.6$ and the exact same binary32 random drives as the 16 linear training banks. There are $16\cdot24576$ histories of 24 commands with duration $1/8$. This law is different from the four training generators. It has the same linearization at the origin as the linear plant. Both fields have $2\le g'\le4.4$ and Lipschitz derivative with constant at most 12. The test resets, applies $-1$ for four time units then $+1$ for $1/8$. Equivalently use 32 training-duration negative commands followed by the positive command. Report the last mean. Also measure the expected tracer separation when the post-reversal segment continues for four units, with new signs and durations $1/8$ through $1/1024$ in powers of two. Use one four-unit first command.

The probability estimate is for ideal independent uniform draws before rounding. Include a $2^{-22}$ safety margin for use with the actual binary32 inputs. A uniform perturbation of all inputs changes any initial residual of the linear background by at most twice that perturbation. For a position following $i$ commands put $\rho=\exp(-1/4)$. A reversal into the last $w$ units of the positive residual range requires
$$
 1-u_{i+1}+(1-\rho)\sum_{j=0}^{i-1}\rho^j (1+u_{i-j})<w-\rho^i.
$$
Discard all but the $n$ latest summands for any $0\le n\le i$ and integrate over the resulting positive simplex without the upper faces of the box. The probability is at most
$$
 \frac{(w-\rho^i)_+^{n+1}}{2^{n+1}(n+1)!(1-\rho)^n \rho^{n(n-1)/2}}.
$$
Minimize over $n$, sum over $i$ and multiply by history count. A binary64 estimate at $w=.2$ was about .01451. Verify an upper bound with rational arithmetic, also showing $w=.1,.15,.25$. Use the existing exponential enclosure or alternating Taylor sums and include the rounding margin. This is a probability over a hypothetical experiment. For the realized data directly verify the input and label digests, all training residual maxima and the possible effect of state evaluation roundoff.

Also compute a lower bound on test separation by bounding the time for the altered field to cross half the band. Compare the actual prediction separation from integrating each plant against a second method with tighter resolution. Keep every input and signal, the compact per-seed results and all reproducibility hashes. The numerical procedure is a single-thread CPU diagnostic under 1 GiB of new storage. No retraining.
