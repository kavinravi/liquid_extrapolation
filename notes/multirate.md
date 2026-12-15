# Sparse output supervision with fast recorded commands

14 December 2026 UTC. Design fixed after viewing the documentation, the lengths and the **input columns only**. This is a chronological, custom experiment on two [DaISy](https://homes.esat.kuleuven.be/~smc/daisy/daisydata.html) recordings. Each consists of one path. Its future response has no role in choosing the models, the splits or the hypotheses. We will lock forecasts before looking at the test labels. The study does not reopen any earlier evaluation set.

## What is actually withheld?

[Favoreel's dryer](https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/dryer.txt) records input heater voltage and output air temperature over 1,000 samples. The page leaves the period blank. [Bittanti's exchanger](https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/exchanger.txt) records flow and outlet temperature at one-second intervals over 4,000 samples. The exchanger also has a sample counter. Its inputs vary across the chronological split. Use the two original gzipped releases with the SHA-256 hashes in [the reader](../multirate/__init__.py). Keep data and sample-level results private.

For a record of length $N$, number samples from zero, and predict $y[t]$ using **only** commands $u[t-48:t]$, latest index $t-1$. The convention is an assumption about timestamps. Check sensitivity by comparing the same forecasts with $y[t-1]$. Never choose a shift from test results. No response, time index, recording ID or future command is an input to a fitted predictor. Every inference window starts fresh. There is no claim that 48 samples are sufficient to determine the response.

Use strides $K=2$ and $K=4$. Set $T=3N/5$, $V=4N/5$. Inputs are centered and scaled from the first $T$ commands. Center and scale outputs only from $y[K],y[2K],\ldots,y[T]$, with population standard deviations. Those are all the distinct training labels. Draw 48-command training windows uniformly with replacement from start indices $0,K,\ldots,T-48$. Supervise the $48/K$ endpoints in each. Use the **same draws** for every arm within a fit seed. The last token of each of 50 equally spaced validation windows determines the ID score. Select endpoints between $T+K$ and $V$ by flooring equally spaced indices on the coarse grid, including both ends. ID requires validation RMSE less than half that of the constant training mean.

Withhold **all** test outputs $y[V+1],\ldots,y[N-1]$ until after replay and forecasting. The primary score pools all $t$ in that range with $t\bmod K\ne0$. Show coarse and each missing phase separately. The dryer contributes 100 and 150 missing outputs at the two strides, the exchanger 400 and 600. At most one measured transition of prior history is shared with the label set in the one-sample sensitivity at the boundary. Exclude $t=V+1$ from that sensitivity to keep its targets fully held out. There is overlap between input windows. Adjacent errors are dependent.

## Alternatives

The [configuration](../configs/multirate.json) crosses four final sublayers of the same causal two-block Transformer (SwiGLU, GRU, input-conditioned relaxation and feedback relaxation) with two tokenizations.

* **Block** embeds all $K$ ordered commands together and advances a single token. For fine predictions move the left boundary to $t-48$ and use $48/K$ whole blocks. This reuses the original model on a different input phase without changing any duration.
* **Fine** embeds one command per token and advances 48 tokens. Apply the same loss only at multiples of $K$. This spends more attention and transition work, with a smaller embedding. The training loss and exposed labels have the same shape for both. Within either model the local clock is one token, constant. This tests parameter sharing across unlabelled times and token granularity.

Use 12 paired fitting seeds, width 16, batch size 16, 384 updates and 24 warmup steps. No checkpoint selection. Log all fits, training tokens, losses, validation predictions and costs with the [harness](harness.md).

Include three **causal, same-checkpoint** alternatives to shifting the block model. Let $j=t\bmod K$, $a=t-j$. Predict the left endpoint $a$ with the past 48 commands. To forecast the right endpoint $a+K$, fill the last $K-j$ inputs with the most recently observed command. Repeat this for one further endpoint. Take the left prediction, a linear blend at $j/K$, and the quadratic interpolant through the three predictions. Use a rolling 48-command history for every endpoint. Where $j=0$, use the actual coarse prediction. This is a comparison with output interpolation under an explicitly assumed future hold. Its errors include the effects of that assumption. No true future input enters.

Reference models use the same 48-command histories and predict one scalar. Include the training mean, finite impulse response ridge, ridge on linear, squared and cubed taps, ridge with a quadratic polynomial kernel and Gaussian kernel ridge. For the latter two use $(1+x^\top z/48)^2$ and $\exp(-\|x-z\|^2/(2\cdot48))$. Scale each training Gram matrix by its mean diagonal, center the targets on the available full-history training subset and solve with a diagonal addition of $\lambda n$, for $n$ training rows and $\lambda=10^{-7},10^{-5},10^{-3},10^{-1}$. Use all training endpoints at least 48 for these fits. Choose the lowest error on the same 50 validation targets within each method, breaking ties in favor of larger regularization. Save all validation results and predictions for all candidates. Report the singular spectrum of the training design including an intercept, and noise amplification of the unregularized linear reconstruction.

## Decisions

One Holm family of 24 paired comparisons, four system/stride groups times six.

1. Fine versus shifted block for each of GRU and feedback.
2. Shifted block versus causal linear output interpolation for each of GRU and feedback.
3. Feedback versus GRU within each tokenization, both using shifted windows.

For each compare control minus candidate mean RMSE in the original output units across the 12 seeds, two-sided exact sign reversals, individual 95% paired Student intervals. Require all 12 clean ID-qualified pairs, finite outputs, mean improvement of at least 10%, lower bound above zero, Holm $p<0.05$, no worsening on **any** missing phase and no reversal under the one-sample alignment sensitivity. Also require at least a 10% reduction relative to the training mean predictor. Report failures. Use strong classical references when interpreting the usefulness of a neural gain. Include reference and validation results even if no comparisons pass.

The statistical units are random fits on a fixed path. Strides, times and seeds do not supply independent replications of a physical experiment. Sparse supervision alone permits recovery by time-shifting an invariant finite history estimator. Since fine commands are observed throughout, this tests prediction at new output phases under a chronological shift. It cannot establish unique continuous-time dynamics or recovery of unmeasured inputs.
