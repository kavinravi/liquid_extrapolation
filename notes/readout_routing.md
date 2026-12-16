# Which part of a frozen Transformer should see the switch?

15 December 2026. Diagnostic motivated by the [controller interventions](planar_context_replication.md). In the 32-draw experiment, keeping the true physical path but hiding command changes from the learned controller lowered mean Switch RMSE from .389 to .280 on Oblique. Does intervening inside an ordinary sequence model also work?

Use all 12 Transformers from the original [late reading pilot](readout_pilot.md) on draw 50991 and all seven unmodified Transformers from the [planar pilot](planar_pilot.md) on draw 54991. Use the original archived weights and data. Change no parameter. The two attention blocks, residual weights, recurrence, clock, features and observation layers are exactly those of each model.

Let $z_i$ be the residual vector immediately after the second attention step. The original output before measurement masking is $g(z_i+h_i)$ where $h$ is the output of the final feedforward or recurrent sublayer given normalized $z$ and the model's ordinary timing inputs. Run the original network twice more, once with the whole prefix at command A and once at B. Keep initial position, durations and token positions unchanged. Write $a^A_i,a^B_i$ for any corresponding pair of traces. Set

$$
 P_i(a)=a^{c_i}_i,\qquad
 J_i(a)=a^{c_i}_i+\sum_{j<i}(a^{c_j}_j-a^{c_{j+1}}_j).
$$

Thus $J$ adds each change along the selected command's pure trajectory, starting each pair of traces from a common zero at token zero. For example on AABB, $J_4(a)=a^A_2+(a^B_4-a^B_2)$. Keep the differences at command boundaries in the displayed order of operations to preserve exact agreement on held commands. Write $h^*$ for the learned cell evaluated along the actual commands but with input $\mathrm{norm}(P(z))$ in place of $\mathrm{norm}(z)$.

| Version | Output |
| --- | --- |
| Base | $g(z+h)$ |
| Last | $P(g(z+h))$ |
| Output | $J(g(z+h))$ |
| Hidden | $g(J(z+h))$ |
| Route | $g(P(z)+h^*)$ |
| Cell | $g(z+h^*)$ |
| Residual | $g(P(z)+h)$ |
| Increment | $g(J(z)+h^*)$ |

Use only the last scalar for each query. Every formula gives the same result as Base on any held command sequence, including every training history. They are all causal. When the final sublayer acts separately on each token, Route is identical to Last. The interventions spend additional inference computation, up to four passes of the original network in this diagnostic. They involve an assumption about transferring effects between different command histories. There is no guarantee they compose two physical transformations correctly.

Use all query splits, ID gates, Switch primary and subdivision consistency as in the original studies. Verify each Base prediction against the archived reading, and verify all versions against it at ID, Short and Long. Save every output, study and model hashes and exact non-timing replay. Allow one low-priority CPU thread for up to ten minutes, 1 GiB. No GPU and no tests for significance.
