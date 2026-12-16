# Does reusing late measurements matter for a very short prediction?

15 December 2026 UTC. Replicate the [noisy pilot](endpoint_noisy.md) on 32 new independent draws 47501 through 47532. Retain every setting, randomization, estimator and numerical check. The pilot at 47491 is excluded. The goal is a mechanism check. Reusing measurements in the two means should cancel variation as their time separation shrinks. With nonoverlapping time weights little cancellation is expected. The velocity method may be competitive on very short steps. In the pilot the constant drift was a strong control on both shrinking perturbations and the narrower spatial cutoff often helped.

## Outcomes

Collect all 53,760 panels, including repeated settings when two choices round identically. A panel is a prediction at 256 fixed new starts from a field fitted to a noisy sample. Count the 32 independent draws. Within each draw outcomes across the two noise levels, sample sizes, fields, query times and methods may be dependent. Keep the solved motion and tighter-step results. Report all means in squared error, along with derivative errors and clipping. For horizons shared by design with the change-of-regime query, keep both labels. Numerical solver sensitivity and the relationship to the theoretical rates are descriptive.

At each of the two queried durations $1/1024$ and $1/2$ and in each of the three fields, compare these five pairs.

1. First half shared versus first half for one mean and second half for the other. Each individual mean uses half of the data. The common drift sees the same full sample in both cases.
2. Full shared versus ODE integration of the inferred velocity.
3. Full shared versus constant drift.
4. Full shared versus the query-independent cutoff.
5. Full shared versus the narrower cutoff.

Within draw compute log(control MSE / candidate MSE) and average across the four sample sizes and two noise levels with equal weight. The first estimator named is the candidate. Exponentiate the across-draw mean for a geometric mean ratio. Also give the 95% paired Student interval on this log scale and its exponentiated limits, and the number of draws in each direction. Use a two-sided exact binomial test of equal sign probabilities on nonties with probability one if none. Adjust with Holm across the full 30 comparisons. Require an adjusted probability at most .05, a 95% interval excluding unity in the same direction, a majority of all 32 draws and at least a factor 1.10 in the geometric means to call a directional result. No sign selection after seeing results. Failure to establish a difference is inconclusive. Preserve per-setting means, paired rows and anomalous cases. These are claims about these generators and noise levels only.

## Budget

One low-priority single-thread CPU process with GPUs hidden, 15 minutes including an exact second pass, at most 4 GiB private storage. Record all observations, predictions, timings and file digests. Stop on incomplete or nonfinite cases.
