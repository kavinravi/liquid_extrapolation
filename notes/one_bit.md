# What if the instrument can send just one bit?

16 December 2026 UTC · [Choice of sensing time](sensing_transfer.md) · [Numerical checks](../tests/test_one_bit.py)

The two-request [sensing test](sensing_transfer.md) is still running. This interpretation was derived independently of its scores. It strengthens what can be concluded **if** a method clears the original thresholds. It changes no choices, outcomes or tests.

A technician will be asked one of several questions. A recorder has room for one bit. If it knows the question first, it can choose which information to keep. Can we tell from the answers that this knowledge was useful, without trying to enumerate recorder designs?

## An exact comparison against every one-bit summary

There are $H$ equally likely binary requests. For one case write $t\in\mathbb R^H$ for a vector whose signs give the correct answers. Score answer $d_i\in\{-1,1\}$ by $(|t_i|-d_i t_i)/2$. Use signs of the actual differences as $t_i$ to count mistakes, adding half an error for a true tie, or raw differences to weight a wrong answer by output forgone. Assume $t$ and $-t$ have the same distribution given all public side information. In a finite experiment we can present both orientations of each anonymous comparison with equal weight. The question index is uniform and independent of the case.

Let the bit be selected **before** the question. Give the recorder even the whole vector $t$. Once it sends a bit, the decoder can answer any request, but its answers have just two possible patterns, $b_0,b_1$ in $\{-1,1\}^H$. Randomization, even with shared randomness independent of the case, can only average deterministic performances. At fixed patterns the best recorder chooses the higher dot product. By symmetry,

$$
\mathbb E\max(b_0^\top t,b_1^\top t)
=\mathbb E\, |((b_1-b_0)/2)^\top t|.
$$

The right side is convex in the half difference on the cube $[-1,1]^H$. Every point of the cube is a mixture of vertices, so at least one vertex does as well. All vertices are realizable by opposite codewords. The minimum possible loss with such a privileged recorder, conditional on public inputs, is therefore

$$
\frac{\mathbb E\|t\|_1-\max_{b\in\{-1,1\}^H}\mathbb E|b^\top t|}{2H}.
$$

For error rates count true ties as half a mistake, replacing the first term by $H$. We need only $2^{H-1}$ candidate patterns, since $b$ and $-b$ give the same result. Optimize the decoder separately for every set of public inputs. A decoder that sees the specific record identifier, a data-dependent timestamp or a second bit has more information. This bound does not cover those cases.

This is a form of a classical random access code. For independent fair binary outcomes, see [Ambainis, Leung, Mančinska and Ozols, Section 2.3, Theorem 2](https://arxiv.org/pdf/0810.2937#page=8). The expression above allows correlated answers, ties and output magnitudes. The lower bound is for one bit with a late request. Early access to the request changes the information available to the recorder.

## Application to two independent input channels

The orthogonal contrasts give two independent centered normal outputs with the same standard deviation $s$. Their signs are independent fair bits. Any fixed sign pattern has mean absolute dot product one on those bits, giving an error floor of $1/4$. For the unthresholded outputs, their mean absolute sum of magnitudes is $2s\sqrt{2/\pi}$ and the mean absolute dot product is $\sqrt2s\sqrt{2/\pi}$. The normalized loss bound is $(1-1/\sqrt2)/2$. This gives the **same two limits** as the one-scalar argument for a different class of competitors. In particular even an arbitrary nonlinear one-bit encoding of all noiseless readings and both future answers cannot improve on these limits when the encoder is ignorant of the request.

In the actual one-reading procedure the choice of timestamp and the sign of the prediction coefficient depend only on the public control path and request. The private observation is continuous with probability zero of an exact tie. Only its sign reaches the decision. If the known coefficient vanishes, flip a fair coin. Thus the procedure can operate with one bit, after seeing the question. This argument does not apply to the diagnostic using twelve readings. Forecasting an accurate continuous output would need more information too.
