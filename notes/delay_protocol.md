# Can an FFN replacement extrapolate to faster switches?

14 December 2026 UTC. Fixed before the study. The [memory calculation](delay.md) motivates this deliberately synthetic test. It cannot identify an effect on a population of physical systems.

## Design

Use transport with $r=1/2$, starting at rest. Every trajectory lasts **exactly two units**. Inputs are $(x,0,\Delta)$ during a unit of writes and $(0,b,\Delta)$ during a unit of reads. Independent signs are fair. The target is the scalar observation at the end of each command. No true response is ever passed to the network. All lengths are dyadic to keep the stored clock exact. Train at eight write and eight read intervals. Half the schedules in expectation use independent jitter in each phase, half use equal time. To jitter a unit partition into $q$ pieces displace each interior boundary independently by a uniform integer in $[-3,3]$ divided by $8q$. Use the [same optimizer and evaluator](harness.md) as in the earlier studies. Train 768 steps, batch 32, warmup 48, width 16, 12 seeds, 192 common evaluation paths per split. Maximum two hours of single-threaded low-priority CPU execution with CUDA disabled and 6 GiB of storage.

The [configuration](../configs/delay.json) lists every model. Test ID at training resolution. Use fresh independent fair signs with equal time partitions at 16, 32 and 64 pieces per phase. Keep the same 64 writes and include perfectly correlated and anticorrelated reads. Include 64 pieces with **independent jitter** between phases. Finally split every command in the ID test into eight identical shorter ones. This changes the number of tokens with no change in the physical signal. Evaluate the latter also on just the original endpoints. All rates above eight pieces per phase are new. Save every trajectory and inspect ID and terminal performance separately.

## Architectural controls

- Token SwiGLU, GRU, feedback relaxation and published gated CfC use [the shared two-block Transformer](../extension/flow.py). Also test two pointwise recurrent baselines with no attention memory. All consume the raw inputs.
- For each of SwiGLU, GRU and feedback, fit a variant predicting a scalar increment rate through the shared Transformer. Its output is integrated by a cumulative sum with weights $\Delta$. Add a fourth input coordinate. Compare a zero coordinate to the mean previous write signal on the current interval shifted **back by one unit**. Obtain that mean by overlap lengths, assuming zero signal before time zero. Both versions have the same initial parameters and parameter counts. This is a position prior and a path around the recurrent state. The one-unit delay is privileged information.
- To isolate the prior, also replace the entire Transformer by a width-16 two-hidden-layer SiLU MLP integrated in the same way, reading only the current write, read and delayed mean, with and without the delayed mean. Repeat with a learned delay. Use a final structured reference predicting rate $\alpha x+\beta z+\gamma b z$ where $z$ is the delayed mean. Fit the three coefficients with the true delay and with a learned delay. Both learned-delay variants start randomly to either side of one, by 0.075 to 0.15 units in magnitude. Constrain the delay to [0.6,1.4] and learn it from training loss only. The hidden width of the local MLP and the three-coefficient reference are intentionally small.
- Include deterministic references. Integrate the exact coefficients $(1/2,-1/2,1/4)$ for every case as a check. Replace the write history with 4, 8, 16 or 32 **block means on the physical clock** before querying. These controls require the known transport mechanism. Compare with the [ordinary differential equation](delay.md) matched on all unit observations. Include the zero predictor and the theoretical normalization. Record known and estimated delays and the actual fit costs. No task-specific prior is attributed to general attention or recurrence.

## Primary comparisons

The endpoint is **terminal RMSE** on the independent signs at 64 equal intervals per phase. Divide by the zero predictor's population RMSE $1/(4\sqrt{64})$ when showing relative errors. The harness's full-path RMSE and generic paired comparisons are secondary. Use one family of nine paired contrasts.

1. Delayed versus zero extra feature for each of the three integrated Transformer models and the local MLP.
2. Integrated feedback versus GRU, and integrated feedback versus SwiGLU, all with the known delay.
3. Ordinary token feedback versus GRU.
4. Local MLP with a learned delay versus the same MLP with the coordinate set to zero.
5. Learned-delay local MLP versus learned-delay structured formula.

A pass requires all 12 clean paired fits, each passing the full-path ID gate and each beating half the **empirical zero terminal RMSE on ID**, at least 10% lower mean terminal RMSE on the primary test, a positive lower paired Student 95% bound, a two-sided sign-flip Holm-adjusted $p<0.05$ and no mean direction reversal on 16, 32 or the jittered 64. Keep unqualified tests in the family at $p=1$. Any repetition or incomplete fit disqualifies that comparison. The signed alignment, subdivision and bounded-memory tests are descriptive. Even a perfect random test would not certify small uniform error on real inputs.
