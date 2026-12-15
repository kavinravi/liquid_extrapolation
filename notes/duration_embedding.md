# A free parameter at a single training cadence

14 December 2026 UTC. A post-hoc intervention on the first [interval pilot](exposure_pilot.md). Its ordinary two-block Transformer models transferred poorly across sampling rates even with accurate recurrence formulas. The first embedding provides one possible explanation.

## Identity

Let $h$ denote the only training duration and $s$ the fixed duration scale. The token model starts from
$$
 e(u,t)=Uu+b+w\,t/s.
$$
Replacing $w$ by $w+v$ and $b$ by $b-vh/s$ leaves every embedding of every sequence on the training grid identical. The response of an arbitrary subsequent deterministic model is therefore identical too, including when the true duration enters its recurrence. At any other fixed duration $t$, the embedding shifts by $(t-h)v/s$. This shift can be any vector whatever the state dimension. This is an ambiguity of the data loss in parameter space. An optimizer, initialization, explicit regularization or a gauge choice can prefer one representative. It does not imply that every possible **output** can be achieved on the new grid.

In particular choosing $v=-w$ eliminates the duration channel of the input projection completely without changing a prediction on the training grid. Replacing this input alone by $h/s$ is equivalent in real arithmetic, and keeps all actual evaluated intervals intact. For a model that gets time **only** at the input, this intervention removes its ability to respond to rescaling of an otherwise identical sequence.

## Test

Use the 36 token and hybrid checkpoints with fixed training cadence $h=1/8$ in the [first pilot](../configs/exposure_pilot.json). Include every law. Do not retrain. Change just the normalized duration at the input projection to $h/s+\alpha(t-h)/s$ for $\alpha=0,1,-1,2$. Keep all recurrent durations, position terms, residuals, weights and test cases unchanged. Use the actual numerical input for the identity intervention. Store the resulting predictions and check the unmodified model against all saved outputs. Check exact equality under all changes on ID, the extended path and persistent controls. The same embedding equality holds on every training input. Compare all four responses separately including the direction of the two changes away from the constant embedding. For each condition also record half the RMS separation from the default response. By the triangle inequality this lower bounds the larger of those two RMSEs on **any** common reference.

These are sensitivity measurements on an inspected pilot. No significance test or parameter selection uses them. Use a single CPU thread with CUDA disabled and less than 1 GiB of additional evidence. For a separate GPU cohort measure the same interventions only if specified before fitting.
