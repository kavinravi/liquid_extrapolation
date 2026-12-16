# Can a sequence of measurements amplify the shape of an unknown velocity?

16 December 2026 UTC. [Model](curves.md) · [Adaptive proof](curves_adaptive.md) · [Grid estimator](../scripts/curves_design.py) · [Program](../scripts/curves_active.py) · [Checks](../tests/test_curves_design.py)

Apply the adaptive idea to all three [hidden five-channel flows](curves_pilot.md). The experimenter can reset both angles, choose actions of norm at most three and ask a single scalar question at the end of a word. Each answer has independent Gaussian noise of standard deviation .2. The fitting code receives only the returned noisy means, never intermediate states, derivatives, axes or clean targets. This is a different sampling design from fitting iid words. We compare experimental policies on their own terms.

## Measuring one point on a curve

First determine which angle each command leaves fixed. Reset to zero, apply one unit basis vector and ask a sine question on either coordinate. Use all four types, five basis vectors and two coordinate questions, eight times each. Choose the balanced assignment with least total squared mean response on the predicted fixed axes. Charge all 320 labels.

For each type place $K$ equally spaced nodes around the held coordinate. At each node reset the other angle to zero and measure its sine after a unit input in each of the five basis directions. Invert sine after dividing by $\sqrt2$ and clipping to the correct image of $[-1,1]$. Normalize the five values. Call this initial unit vector $v$. The **Base** procedure uses all remaining labels here.

All other designs use about one quarter of remaining labels at this step and split the rest evenly between refinement rounds. With cap $L=2,4,8$ each round uses $2\lfloor3(N-320)/(8L)\rfloor$ labels. Give any unused labels to initialization. Distribute repeats as evenly as possible across measurements, shuffling the locations of extra repeats independently of the system. Use matched repeats on positive and negative pulses. Draws of observation noise are paired in reading order across procedures.

At each refinement form a basis $e_1,\ldots,e_4$ perpendicular to the current $v$ by Householder reflection. Use both signs of $3e_i$ as the first command. A terminal query asks for $\sqrt2$ times the sine of the change in the last moved angle since reset. In round $l$ do the following.

* **Stretch.** After the first pulse alternate the held angle for the remaining $l-1$ commands. When holding the original angle use the original type and node. When holding the other angle use the first estimated type assigned to that angle and the node at zero. Use the same suffix under both signs. Each suffix control points along the current estimated tangent at its reset node, at full norm. Use centered adjacent differences projected perpendicular to the latest node value, normalized. All nodes of a round update simultaneously. Take the gain $h_l$ from $h_0=0,h_1=1,h_l=3h_{l-1}+h_{l-2}$.
* **Repeat.** Apply the original signed pulse $l$ times, with gain $l$. With correct wiring this keeps the node fixed. Repeat matches Stretch in measurements, word lengths, input magnitudes and number of commands in every round. Both adapt to the readings.
* **Single.** Four refinement rounds of length one each, with gain one. This uses the same number of measurements as the two four-round methods and fewer commands.

Divide each positive-minus-negative difference of returned means by $6\sqrt2$ times the stated gain. Combine the four results along the four directions, project the resulting vector $d$ into the ball of radius .5, and update to $\sqrt{1-\|d\|^2}\,v+d$. Linearizing around the correct value motivates the gains. A gain can be misleading when noisy estimates produce large displacements, especially with many nodes and few repeats. The [asymptotic proof](curves_adaptive.md) uses separate tangent measurements to obtain a uniform guarantee. Here tangents use adjacent nodes.

## Prediction and accounting

Interpolate the final grid by periodic cubic Hermite polynomials with centered slopes and normalize to unit length. Each arriving command queries the estimated field at the **currently predicted** held coordinate, then moves its counterpart. There is no uncertainty shrinkage or stopping. Use 1,024 fresh Strong paths paired at common resets and questions, keeping prefixes at lengths 4, 8, 16, 24, 32 and 48. Compute both double and extended precision, scoring the latter. Record replacement response, prediction RMSE and maximum arithmetic differences. Measure field and derivative RMSE on 2,048 positions per type and track errors on every grid point through every refinement. Wrong assignments remain scored.

| Noisy readings | Grid nodes per type | Designs |
| ---: | --- | --- |
| 8,192 | 16, 32 | Base, Single, Repeat and Stretch at 2 and 4. Add cap 8 at 16 nodes |
| 32,768 | 16, 32, 64, 128 | Same, with cap 8 through 64 nodes |
| 131,072 | 32, 64, 128, 256 | Same, with cap 8 at all sizes |

The 76 designs on each law give 228 fits on a system and 1,368 test scores. Each design uses at most four times its label count in commands. Input logs store the unique reset, pulse vectors, type sequence, question, repeats, every reading and noiseless simulator value. Together with the shared noise and words, grid histories, fitted axes and forecasts this permits exact replay.

Eight checks passed including recovery without noise on all three families, gains at all four lengths, directional derivatives of the interpolant and reconstruction of all queried words and replies on a test system across all 76 designs. On timing systems 62887 and 62888 longer words improved some fits. In particular on Loops 62887 at 32,768 labels and 64 nodes, four-step Stretch and Repeat had 16-command RMSE .064 and .311. Stretch at 128 nodes was worse. These preliminary results informed the proposed design. Use separate pilot 62991 with one low-priority CPU worker for up to ten minutes including replay and 3 GiB of private arrays. No comparison decisions on this pilot.
