# Retaining a state and transforming it are distinct tests

Frozen 13 December 2026, before fitting. The paired register task found long retention in several mechanisms. Test whether they can also compose many noncommuting changes. This is development, with new seed and data streams and no access to the pilot test conditions.

## Controlled action sequences

An example starts with a fair initial state from four or five vertices. There is one initial-state token per vertex. Each subsequent symbol is an identity (probability 0.2), a rotation $x\mapsto x+1\pmod n$ (0.4) or a second operation (0.4). The second operation is a reflection $x\mapsto-x\pmod4$ on the square, or the transposition of 0 and 1 leaving the other three vertices unchanged on the five-point task. These generators act on a vertex. Predicting a vertex is easier than identifying the full group element. A few integer operations solve each step exactly. Final chance accuracies are 25% and 20%.

Input is one-hot over initial-state symbols and actions, plus one constant interval of 0.24 in the same units as the [controlled-path tests](grids.md). Target is the current vertex after every token, including initialization. No state is supplied after the first token. All examples are independent, with a fresh state at row boundaries. Train with mean cross-entropy on length 24. This task has no varying physical clock.

On each seed draw 512 fresh streams of length 192. Their first 24 positions form the ID sample. For lengths 48, 96 and 192 test three representations of each row.

- **Act.** Continue the original stream. The primary outcome is final accuracy at 192 with continued independent actions.
- **End.** Append identities to the first 24 positions. Only a memory is required after the short prefix.
- **Space.** Spread the same 23 post-initial tokens across all available positions using rounded equally spaced indices. Insert identities elsewhere. The total length and number of effective operations match End. The placement of distractions changes. The correct final answer is identical to End.

Report final accuracy, all-token accuracy and fraction of entirely correct paths. Also store final accuracy conditional on the prediction at position 24 being correct and its denominator. That conditioning has a common prefix for Act and End only. Short prefixes shared between views are deliberate. Treat them as paired diagnostics. No training stream is used for evaluation.

## Models and decisions

Use the [composition config](../configs/composition.json), two tasks, 14 arms, eight new seeds. Cross 1,024 AdamW updates, 64 examples per step and width 64. Use the same attention / normalization / ALiBi and ordinary token models as the other studies and include pointwise context controls with no attention. The recurrent weights remain tied over time in every case. A causal Transformer can take different routes to the answer on a finite training horizon. This is one matched budget, with no curricula or hard-coded transition table in any neural arm.

Include two additional strong controls with approximately $6d^2$ learned matrix entries. **Product** applies two serial generalized Householder updates per token, $S'=S+\beta k(v^T-k^TS)$ with normalized keys and $\beta=2\sigma(b)$, followed by a normalized query read, in four heads. It permits negative eigenvalues. See [DeltaProduct, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/e1ea2520fbf9cd1600b287dde67e0a3c-Abstract-Conference.html). **Bistable** uses $h'=c h+(1-c)\tanh(f(x)+a h)$, $a=1+\tanh A[x,h]$, $c=\sigma C[x,h]$ and a two-layer SiLU drive. This is a parameter-matched variant of [neuromodulated bistable recurrence](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0252676). It is not the authors' complete model. Cell type and context are explicit in every record.

For the primary long-composition question require at least 95% ID final accuracy per seed, then 90% final accuracy at Act 192 for a reusable rule. Report the number meeting each criterion, average over **all** seeds and the ID-qualified subset size. A failed ID gate indicates an optimization or capacity failure at this budget. Do not use it to claim an extrapolation deficit. A positive End minus Act difference under good ID fit is evidence of a repeated-update cost at fixed length. Report paired intervals. Consider possible train-frequency and token-composition changes along with the depth difference. If ID failures dominate, investigate a separate short-to-long training scheme with equal access for baselines.

This is a stress test in an existing literature on finite state tracking. See the [Fixed-FSA study](https://arxiv.org/abs/2609.09157) and [StateBench](https://arxiv.org/abs/2611.03094). The paired padding contrasts are the object of interest. The [short check](../configs/compcheck.json) is excluded. Cap the stage at three GPU-hours. Record all tokens, forecasts, conditions and failures using the same ledger as the time-grid study.
