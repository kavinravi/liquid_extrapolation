# Does a period of rest change the sign of the next response?

16 December 2026 UTC. Follow-up to [inversion](inversion.md) after seeing the result on the third-order law. There we varied actual command durations. That could change the device state as well as the way a network processes the input. Here the device is initially at rest and receives only the command zero before the test. Its entire state, all past readings and all past commands are identically zero. Only durations and sequence length can change. The network trained on random continuous inputs, so a long sequence of exact zeros is unusual. This is a mechanistic test and uses the same 32 training draws. Fix before measuring any predictions on these inputs.

## Design

Consider the same pure Lag, pure Valve, Second and Third sensors. Use all eight architectures, no training, 128 new problems per training draw from stream [781049, seed]. Choose independent times by uniform quantiles. Ordinary times lie in [.175,.325], long times in [.56,.64]. Apply one of the settings −.5 or +.5 for either an ordinary or a long wait at the end of the history. Pair ordinary and long times using the same quantiles. Compare the predicted changes in the sensor. The correct difference is strictly positive. Generate the physical readings from rest independently of the length of the history. A system at rest is a fixed point throughout the previous commands.

Compare six histories. **Empty** has no previous tokens. **Ordinary** and **Long** have eight holds of the corresponding type. **Last** has seven ordinary and one long hold. **Split** represents each long hold by two equal halves with an exact reading of zero in between. **Extended** repeats each duration in Long twice. Its duration is twice as long as Split, and the same number of commands. All histories cover fewer commands than during training. No tokens with a duration of zero are used. The predicted effect of the action in Empty is a history-independent alternative estimate of the physical effect. Record the violation rate including ties, the gap, RMSE of gap, RMSE on both outcomes, ties, deviation of the gap from Empty and the fraction of examples where the ordering differs from Empty.

### Intervention on attention

For SwiGLU, change only the past keys and values used in the two attention blocks. The embedding and feedforward layers act independently at each position. The past can influence an endpoint only via these four tensors. At each layer use the keys, the values, both, or neither from Ordinary instead of Long for the prior eight positions. Keep the query and all parts of its own token in the receiving network. Recompute the query representation when the earlier layer changes. Save all 16 results. As a correctness condition the two extreme settings must reproduce ordinary and long predictions to numerical accuracy. Each hybrid setting intervenes inside the network and need not itself arise on a natural example.

## Predictions and reporting

* On Third, expect the ordinary Transformer to reverse the sign substantially more often for ordinary questions following Long than following Ordinary or Split, or on a long question following Long. Require each change, a violation rate on the first exceeding .10 and more violations in this setting than for timed feedback, two-stage, timed GRU and timed affine. If this passes then durations alone can induce the failure at zero motion. Check the same conditions on the other sensors. Label those secondary.
* Compare switching just the first block's two tensors and just the second block's. Check all 32 single tensor changes on the four-dimensional cube, the effect of changing each block's two tensors together with the other block set to either history, and the direct comparison of replacing one whole block versus the other. These interventions ask what is sufficient to change the sign at the query on an instrument at rest. No conclusion about learned physical variables or unique attribution of interacting components follows.
* For each of the 32 model and task combinations compare all 15 pairs of the six histories on each query time, and the two question times for each history. Compare Long on the ordinary question with .10 and compare every pair of models on this combination. Add the 37 attention comparisons on that question per sensor. Apply the same tests to gap RMSE except for the .10 comparisons. This gives $32(2\cdot 36+1)+2\cdot4(28+37)=2856$ tests. Use the original 32 paired training draws, require all involved fits passed the ordinary gate, two-sided exact sign test omitting ties, Holm correction at .05 and unadjusted paired 95% Student interval and strict majority of the 32 with the same direction. Use at least .02 for violation rates and .001 for gap RMSE. Except for .10 require at least 10% reduction relative to the larger mean.

## Records

One low-priority ML2 CPU thread, CUDA hidden. Limit each of two passes on each cohort to 40 minutes, total disk space to 2 GiB scratch and 1 GiB compressed. Save predictions, actions, outcomes, all physical inputs, timings and source digests. Require identical replays. Use the compact exports for scoring after both groups have passed verification. Development checks may use randomly initialized networks on other seeds.

~~~sh
python -m scripts.rest_transfer sweeps/chain_a sweeps/rest_a --record
python -m scripts.rest_transfer sweeps/chain_a sweeps/rest_a
python -m scripts.rest_transfer sweeps/chain_b sweeps/rest_b --record
python -m scripts.rest_transfer sweeps/chain_b sweeps/rest_b
python -m scripts.rest_contrasts
~~~
