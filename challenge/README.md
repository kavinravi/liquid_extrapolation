# Test a new model on short counterexamples

This [harness](../notes/harness.md) plug-in trains on the same sparse color labels as the [original action tasks](../notes/action_protocol.md). Evaluation adds targeted short words and three matched controls to every ordinary split bank. The [results on saved models](../notes/sweeps.md#errors-transfer-between-training-seeds) used the same bank generator.

Run a CPU preflight from the project root. For an actual run, choose a new output directory. The [example config](../configs/action_challenge.json) fits two small models at one seed for a development comparison.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cfg=configs/action_challenge.json
python -m challenge check "$cfg"
out=$(mktemp -d)
python -m challenge run "$cfg" --out "$out/study" --device cpu
python -m challenge report "$out/study"
python -m challenge replay "$out/study" --config "$cfg" --out "$out/replay.json"
~~~

For a new comparison replace the model specifications in the config. Keep the listed extra sources so the report records the task, examples and shared case file. The eight tasks use either mixed or staged label order and one of echo8, echo12, echo16 or erase12. Run `python -m challenge list` for their full names. The primary score is still ordinary final accuracy at 192 tokens. The ID gate is final accuracy of at least .95 at 24 tokens.

Each `stressN` split has exactly N tokens. Every four consecutive rows give the target, ordinary draw, shuffled commands and moved waits respectively, with a common starting marker. The four corresponding metrics in `report/metrics.csv` are `target`, `ordinary`, `permuted` and `relocated`, each a final accuracy. Other metrics for this split pool all four rows. Weight by row count when combining lengths. The raw prediction arrays and case flags have the same order. There is no padding. To inspect just this bank for a module that already implements the task, call `challenge.stress("erase12", seed)`. The ordinary one-hot input and duration are the only model inputs.

The source words are the complete shortest failures of [384 structured controllers](../notes/action_shortest.md). Three of the controllers have none. If the training seed is present, exclude the entire corresponding source fold before deduplicating. Other seeds use the full union. These are development stress cases, with no associated estimate of error on naturally sampled histories. Different fitting seeds can see different stress rows. Use the separately recorded training and evaluation seeds for ordinary shared cases. Avoid training or selecting parameters on the diagnostic while calling it held out.
