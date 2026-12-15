# What changes when the feedforward layer remembers?

Suppose two prefixes end with the same observation. A pointwise feedforward network (FFN) gives the same output **if its inputs are the same**. In a Transformer those inputs already include information from attention. A temporal cell adds a second path from the past. The important comparison is which computation the extra path makes easier to learn, and whether that computation still works after a change in the data distribution.

Use $x_t$ for the current input, $h_t$ for persistent state, $\Delta_t$ for elapsed time and $\odot$ for coordinatewise multiplication. All gates below are computed anew at each step using *fixed learned weights* during evaluation. Updating an activation is different from taking an optimizer step. See the [evidence matrix](literature.md) for paper versions, code and measurements.

## 1. Recurrence and memory

A discrete RNN starts at a specified $h_0$ and repeats
$h_t=\tanh(Wx_t+Uh_{t-1}+b)$. The unrolled network has shared weights. Its derivative with respect to the starting state is a product of Jacobians $J_T\cdots J_1$, with $J_t=\operatorname{diag}(1-h_t^2)U$. Even a multiplier of 0.9 leaves only $0.9^{100}\simeq0.000027$ of a perturbation after 100 steps. A multiplier of 1.1 gives about 13,781 before saturation. This affects learning through backpropagation through time (BPTT) as well as sensitivity.

A [GRU](https://aclanthology.org/D14-1179/) supplies a path that can approach an identity. Using [PyTorch's reset-after convention](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html), let $W_\bullet$ and $U_\bullet$ include their own biases.

$$
\begin{aligned}
r_t&=\sigma(W_r x_t+U_r h_{t-1}), & z_t&=\sigma(W_z x_t+U_z h_{t-1}),\\
n_t&=\tanh(W_n x_t+r_t\odot (U_n h_{t-1})),&
h_t&=z_t\odot h_{t-1}+(1-z_t)\odot n_t .
\end{aligned}
$$

The reset gate $r$ filters recurrent information entering the proposal. Here a large update gate $z$ **keeps** old state. For $h=0.8,n=-0.2,z=0.9$ the new state is 0.7. With $z=0.1$ it is $-0.1$. Replacing $r\odot (Uh)$ with $U(r\odot h)$ changes a dense cell. The direct path has coefficient $z$, but the full Jacobian also differentiates the gates and proposal.

A [modern LSTM with a forget gate](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) separates storage $c$ from readout $h$. Split an affine map of $[x_t,h_{t-1}]$ into four chunks, using sigmoids for $i,f,o$ and tanh for $g$.

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).
$$

$f$ retains, $i$ writes and $o$ controls exposure. For $f=1,i=0,o=0$ in the limiting case, the information stays in $c$ while $h=0$. The two write/retain coefficients need not sum to one. GRUs and LSTMs already implement state-dependent memory. Any gain from adding gates requires a gated control.

## 2. Time, discretization and stability

An ordinary differential equation (ODE) specifies a derivative $\dot h=F(h,x,t)$ and an initial condition. A time constant $\tau$ describes how fast a perturbation decays. For the held-input system $\dot h=r(v-h)$, $r=1/\tau>0$, differentiating $e^{rt}(h-v)$ gives zero. Its exact update is

$$
h^+=a h+(1-a)v,\qquad a=e^{-r\Delta}.
$$

A single time constant closes $1-e^{-1}\simeq63.2\%$ of the gap. Starting at 0 with $v=1,r=2$ per second, one 0.5 s step gives 0.63212. Two 0.25 s steps give the same value because the retention factors multiply. A discrete GRU can represent this retention with $z=e^{-r\Delta}$ and conversely $r=-\log(z)/\Delta$ for $0<z<1$. A fixed-interval fit cannot identify a physical law for changing intervals.

For the same example with $s=r\Delta$, forward Euler uses the current derivative, $h^+=h+s(v-h)$. The error about equilibrium multiplies by $1-s$, so $0<s<2$ is required for decay and $s>1$ introduces oscillation. At $s=3$ it sends 0 to 3 and then to $-3$. Backward Euler uses $h^+$ in the derivative, giving $(h+sv)/(1+s)$ and positive retention. At $s=3$ it yields 0.75 on step one, compared with the exact 0.95021. Stability alone does not ensure accuracy.

With nonlinear coupling one can subdivide $\Delta$ into $K$ steps and reevaluate the field. Classical RK4 takes four evaluations per substep. Its global error at fixed horizon is order four for smooth, well-resolved dynamics. The [pendulum generator](benchmark_protocol.md#2-driven-pendulum) holds the forcing fixed within an interval, so the step never straddles a forcing change. A refinement check and a simple exact solution test the solver. Training through $K$ unrolled substeps increases both compute and saved activations, while adaptive solvers can spend more evaluations on stiff intervals.

## 3. LTC and the published CfC cell

The [original LTC](https://arxiv.org/pdf/2006.04439#page=2), Eqs. 1–3, can be written coordinatewise as

$$
\dot h_i=-(\tau_i^{-1}+f_i(h,x))h_i+A_i f_i(h,x),\qquad
\tau_{\mathrm{eff},i}=(\tau_i^{-1}+f_i(h,x))^{-1}.
$$

With positive leak and nonnegative conductance, freezing $f_i$ gives equilibrium $A_i f_i/(\tau_i^{-1}+f_i)$. For $\tau=2,A=3$, increasing $f$ from 0.5 to 1.5 changes effective time constant from 1 to 0.5 and equilibrium from 1.5 to 2.25. When $f$ depends on $h$, these are local coefficients. The Jacobian includes $(A_i-h_i)\partial f_i/\partial h_j$, so the decay coefficient alone cannot certify contraction.

The fused step evaluates the gate on old state and treats the linear loss implicitly.

$$
h_i^+=\frac{h_i+\delta A_i f_i(h,x)}{1+\delta(\tau_i^{-1}+f_i(h,x))}.
$$

In the [conductance implementation](https://github.com/raminmh/liquid_time_constant_networks/blob/master/experiments_with_ltcs/ltc_model.py#L145-L170), a leak $g_L$ toward $E_L$, synapses $g_j$ toward $E_j$ and capacitance $C$ give numerator $(C/\delta)h+g_LE_L+\sum_j g_jE_j$ and denominator $C/\delta+g_L+\sum_j g_j$. The code folds the step scaling into its capacitance term. Nonnegative weights make this a weighted average. Repeated substeps refresh gates. That argument bounds states when the reversal potentials are bounded, without bounding parameter gradients.

The [CfC article](https://cap.csail.mit.edu/sites/default/files/research-pdfs/Closed-form%20continuous-time%20neural%20networks.pdf#page=3) starts with a scalar, no-self-connection approximation. More generally, for exogenous $a,b$ the integrating factor gives

$$
h(t)=e^{-\int_0^t a(s)\,ds}h(0)+
\int_0^t e^{-\int_s^t a(q)\,dq}b(s)\,ds .
$$

A current sample alone generally cannot recover those integrals. In the coupled LTC, $a,b$ themselves depend on the unknown trajectory. CfC Eq. 4 turns the scalar motivation into a learned interpolation between two functions of state and input. We reproduce the [authors' default gated CfcCell](https://github.com/raminmh/CfC/blob/main/torch_cfc.py#L55-L146) with one SiLU backbone layer, no dropout and no mixed memory. For width $d$,

$$
\begin{aligned}
z_t&=\mathrm{SiLU}(W[x_t,h_{t-1}]+b), & W&\in\mathbb R^{d\times 2d},\\
[p_t,q_t,a_t,b_t]&=V z_t+c,& V&\in\mathbb R^{4d\times d},\\
g_t&=\sigma(a_t\Delta_t+b_t),&
h_t&=(1-g_t)\odot\tanh p_t+g_t\odot\tanh q_t .
\end{aligned}
$$

Stacking the four projections is algebraically identical to the separate code heads. The article writes the complementary sigmoid on the first branch, with no separate gate intercept in the displayed equation. The released implementation includes the intercept. The slope $a_t$ can have either sign and depends on previous state. With branch values 0.2 and 0.8, $a=2,b=-1,\Delta=0.5$ gives $g=0.5,h^+=0.5$. At zero elapsed time it would still give about 0.361. Three consequences matter for this experiment.

- The default CfC has bounded hidden coordinates and nonlinear feedback. It generally lacks the identity at zero and the subdivision property of an exact ODE flow.
- At constant $\Delta$, $a_t\Delta+b_t$ collapses to a single affine head on $z_t$. Time-specific effects then cannot be identified. Only the switching task varies $\Delta$ here.
- A bounded cell still permits exploding gradients, residual streams and rollout errors. Check gradient norms before clipping and measure free-running predictions.

## 4. Which updates scan?

For an input-known affine map $F_t(h)=A_t h+b_t$, represent a segment by a pair. Appending segment 2 to segment 1 gives

$$
(A_2,b_2)\circ(A_1,b_1)=(A_2 A_1,\ A_2 b_1+b_2).
$$

Both parenthesizations of three segments yield $A_3A_2A_1$ and $A_3A_2b_1+A_3b_2+b_3$. A prefix scan can therefore return all states with logarithmic parallel depth and linear work in sequence length, assuming parallel hardware and fixed-size pair operations. Dense matrix products cost $O(d^3)$ per composition, diagonal ones $O(d)$. In finite precision the evaluation order matters.

For $F_1(h)=0.5h+1$, $F_2(h)=0.2h-1$, composition gives $0.1h-0.8$. At $h_0=2$ both serial steps and the pair yield $-0.6$. A reset with zero starting state can set $A_t=0$ on a segment's first item. Attention also needs a segment mask and new positions. This pilot keeps sequences separate with one row per example.

- **A, affine control.** Set $r_t=\mathrm{softplus}(W_r x_t+b_r)$, $v_t=W_v x_t+b_v$, $A_t=\operatorname{diag}(e^{-r_t\Delta_t})$, $b_t=(I-A_t)v_t$. This solves the held-coefficient relaxation exactly. Use $-\mathrm{expm1}(-r\Delta)$ to avoid cancellation for small products.
- **Mamba.** After its local causal input processing, $\Delta_t,B_t,C_t$ are known from the input. For $\dot h=Ah+B_t x_t$, zero-order hold gives $\bar A_t=e^{\Delta_t A}$ and $\bar B_t=\int_0^{\Delta_t}e^{sA}B_t\,ds$. The [reference scan](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L126-L181) uses $\Delta_t B_t x_t$ for the drive and exponential retention. Both are affine in the old state. Mamba's learned interval need not represent seconds.
- **B, sequential primary.** The CfC above uses the unknown $h_{t-1}$ even to compute $g_t$. Arbitrary functions still compose associatively, but a pair of fixed-size coefficients no longer represents the segment. For example, two generic quadratic maps compose to degree four. A fixed-size exception must be proved for the specific family.
- **C, deferred.** First compute $s_t=P(x_t)s_{t-1}+q(x_t)$. Then let $r_t=r(x_t,s_t)$ in A. Each pass admits a scan. The second waits for the required summaries. A pair of stacked affine layers is the natural control.
- **D, deferred.** For each token independently initialize $u^0_t=x_t$ and apply $u^{j+1}_t=u^j_t+\delta F_\theta(u^j_t,x_t)$. The index $j$ is depth. Compare to an equally deep weight-tied residual MLP. A dependence on $u^j_t$ does not convey information from token $t-1$.

## 5. Parallel nonlinear recurrence and the hypothesis

For $h_t=F_t(h_{t-1})$, stack residuals $R_t=h_t-F_t(h_{t-1})$. Newton's method solves the block bidiagonal linearization. About a proposed trajectory $\hat h$, the next trajectory satisfies

$$
h^{\rm new}_t=J_t h^{\rm new}_{t-1}+
F_t(\hat h_{t-1})-J_t\hat h_{t-1},
\qquad J_t=F'_t(\hat h_{t-1}).
$$

Each *iteration* now has an affine scan. DEER uses this structure. ELK penalizes large changes in the least-squares update. The exact damped step corresponds to Gaussian smoothing. The [practical algorithm](https://arxiv.org/pdf/2407.19115#page=6) uses parallel filtering so each estimate uses observations only through that time. Quasi variants approximate Jacobians. ParaRNN adapts recurrent matrices to diagonal or small-block structure. LrcSSM designs a diagonal Jacobian by restricting state coupling in the first place. See [solver sources and counterexamples](literature.md#parallel-evaluation).

For $K$ iterations, dense scan work can reach $O(KTd^3)$ with $O(Td^2)$ Jacobian storage per iteration. Unpredictable dynamics or feedback from generated inputs can make $K$ large. Convergence to the discrete trajectory, integration accuracy against an ODE, and prediction under distribution shift are three separate questions. A future parallel implementation should compare states, input and parameter gradients, wall time and memory to serial evaluation at each length and tolerance.

**Falsifiable expectation.** Gated retention may help across a long gap. A measured interval could help encode how far a hidden subsystem evolves between observations. Conversely, a fully observed Markov step might need only a good pointwise nonlinear map. A GRU can learn both retention and regime dependence. A positive diagonal decay can struggle with sign changes that even a simple signed recurrence can represent. The [protocol](benchmark_protocol.md) separates these cases and gives failure criteria. Neither a time argument nor bounded hidden states imply extrapolation.
