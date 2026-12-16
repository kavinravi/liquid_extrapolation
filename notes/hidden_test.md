# Test with no recalibration timestamps

15 December 2026 UTC. Fixed after deriving the [hidden change bounds](hidden_changes.md) and verifying the [streaming implementation](../ranktree/__init__.py) against all 26 dyadic partitions of eight readings. The [known-location results](margins_test.md) are available. No adaptive scores from this panel have been inspected. This experiment supplies the generating score and the signed gain. Its purpose is to isolate the cost of failing to know the changes. No fitting, tuning, checkpoint selection or use of labels by the estimator.

## Data

Use $\kappa=2$, independent fair gain signs and magnitude $G=1.5$. Use the four [interaction laws](interaction_pilot.md) and a fifth law, Sine, $\psi=\sqrt2\sin(\pi(u+v))$. The latter has uniform marginal readings at any sign and gain. Use 16 seeds 31701 through 31716 with 32 histories per seed and $n=16,64,256,1024,4096,16384$. Use NumPy default_rng([31700, seed, n]). Draw time-major sign uniforms, history by channel by time canonical uniform readings on the square, history by time uniform polarity draws and cut priorities, and two arrays of independent standard Gaussians in the same shape as the readings.

Under this fair design the canonical readings alone are independent uniforms even under the true sign process. To couple all five laws, draw the ideal readings and sign process first. For each score set $g_i=G$ with conditional probability $(1+\theta_i\tanh(G\psi_i/\sqrt n))/2$, using the same polarity draw, and $-G$ otherwise. The conditional density of readings given gains and signs is then exactly the one in the [theorem](hidden_changes.md#result), since integrating over the readings gives independent fair polarities for every path. This coupling also lets us compute calibration once per input sequence.

Use $J=1,2,4,16,n/4$ segments dropping duplicates. Each history has its own $J-1$ cuts before the positions with the lowest cut priorities excluding the first observation. These sets are nested as $J$ increases. At each segment start and independently in each channel read the two normal variates $z_1,z_2$ at that position. Hold the calibration
$$
 x \ \longmapsto\ \tanh((1+.35\tanh z_1)\operatorname{atanh} x + 1.5\tanh z_2)
$$
through the segment. Check strict order preservation within each segment. This tests changes of both slope and location. There is no rounding to binary32.

## Methods

Use the known score and nonlinear sign filter on each reconstruction. Keep the ideal posterior as target.

1. Include the ideal inputs, raw changed readings and an uninformed prediction of zero.
2. At the terminal query use [rank midpoints](ranks.md#setting-and-result) recomputed in the true segments. Include pooled ranks over the whole history. These two methods can revise earlier scores and use all observations through the query.
3. Compare rank midpoints at arrival over the current true segment, over the entire available history and over the current reading plus the previous 64 or 1,024 readings. These four methods never revise a score. Only the first knows the changes.
4. Run the dyadic estimator with the previous equal-size reference block and one added count in each tail. Use exponential weighting at negative half squared loss (Tree) and the corresponding likelihood weighting (Likelihood). Use no compression for the main scores. Both estimate once at arrival without knowing the actual segment count or the times of changes. Confirm equality to streaming on short histories. Separately verify the deterministic compression error bound and the forecast under suffix changes.

Save every input and draw, cut, calibration, reconstructed coordinate or exact sufficient rank count, gain, terminal output, posterior and sign, including failed comparisons. Report mean squared coordinate error, squared error against the ideal posterior, posterior error divided by $J\log(en/J)/n$ as a scale diagnostic, and squared sign loss. Use the general online bound for this diagnostic even at $J=1,2$. Track the squared error paired with Likelihood by method, law, $n$ and $J$ using marginal seed-level 95% Student intervals. These correlated diagnostics are descriptive. Inspect the weak and strong cases, including when a simple window beats the proposed update. No multiplicity-adjusted claim or inference about all monotone maps from this simulated subset.

Use seeds outside the reported range for timing and tests. Allow one local low-priority CPU worker, GPUs hidden, 85 minutes, and 39 GiB of private logs. Bound memory by processing one law and grid condition at a time. Derived tables stay separate from fitted studies.
