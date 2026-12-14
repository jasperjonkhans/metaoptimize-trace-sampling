# Square-root sampling for adaptive learning rates

Jasper Jonkhans · Research exposé - paper in progress · [Implementation](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py) · [Data and methods](data/)

**Do we need the entire training gradient to estimate the meta-gradient of a learning rate reliably?**

I built a sampling variant of [MetaOptimize](https://proceedings.mlr.press/v267/sharifnassab25a.html) and tested it on CIFAR-10 with Lion for both the weight and learning-rate updates. The weight update still uses the full gradient. I sample only the terms in the inner product that sets the next learning rate.

On the largest ResNet-18, with 21.1 million weights, my estimator (Xraw) reached a relative RMS error below 0.50 with **10.3% of the coordinates**. Uniform sampling took 42.6%. At the stricter target of 0.25, the two figures were 24.1% and 75.2%.

![Across ten ResNet-18 widths, sampling by tensor (Xraw) consistently needs a smaller share of the weights than uniform sampling at both error targets.](figures/budget-share.png)

*Each point shows the smallest of 128 sample sizes that met the target on all three seeds. I compared both estimators against the same full meta-gradient at 400 steps per run. NRMSE is the RMS error divided by the RMS of that reference. Always predicting zero scores 1.* [Measurements](data/resnet.csv.gz)

In a separate ResNet-18 experiment, I let a fixed uniform sample of [5,333 out of 11,173,962 traces](#trace-storage-and-training-loss) set the learning rate. That cut additional optimizer state by 99.93% and gave lower final test loss than the full trace on all three paired seeds, even though the learning rates took different paths.

## What determines the sample size?

A sensitivity trace $H_i$ estimates how weight $i$ responds to a change in the log learning rate. Just before each update, I multiply the Hessian-free trace by the current loss gradient $g_i$. The full meta-gradient $G$ is the signed sum of these products:

$$
c_i=H_i g_i,\qquad G=\sum_i c_i,\qquad L=\sum_i |c_i|,\qquad B=\sum_i c_i^2.
$$

When $B\ne 0$, the signal fraction $q$ separates into an effective count and a cancellation term:

$$
n_{\mathrm{eff}}=\frac{L^2}{B},\qquad r=\frac{|G|}{L},\qquad q=\frac{G^2}{nB}=\frac{n_{\mathrm{eff}}}{n}r^2.
$$

The effective count $n_{\mathrm{eff}}$ equals the number of nonzero terms when their magnitudes are equal. It falls when a few weights carry most of the magnitude. The ratio $r$ measures how much survives cancellation. It is 1 when all nonzero terms agree in sign and 0 when they cancel exactly.

On a fixed training path, draw a uniform subset $I$ of size $k$ without replacement. Then $\widehat G=(n/k)\sum_{i\in I}c_i$ is unbiased. For $n\ge 2$ and $G\ne 0$, we can solve exactly for the smallest $k$ that keeps the relative RMS error at or below a positive tolerance $\varepsilon$:

$$
\frac{\mathbb E[(\widehat G-G)^2]}{G^2}=\frac{n-k}{k(n-1)}\left(\frac1q-1\right),
$$

$$
k_{\min}(\varepsilon)=\max\left(1,\left\lceil\frac{n(1-q)}{1-q+(n-1)q\varepsilon^2}\right\rceil\right).
$$

For example, suppose 100 of 10,000 weights contribute equally and with the same sign. At 20% relative RMS error, 1,985 samples suffice. Reverse the sign of 25 contributions and $n_{\mathrm{eff}}$ stays at 100, but $r$ halves. The budget rises to 4,994.

For a whole run, the same formulas hold with $q_{\mathrm{agg}}=\sum_t G_t^2/(n\sum_t B_t)$ in place of $q$. This avoids dividing by a near-zero meta-gradient at individual steps. Relative error is undefined if the signal vanishes throughout.

## Xraw: sampling within tensors

A small tensor can contribute heavily to $G$ yet receive few samples in a global draw. My stratified estimator, Xraw, reserves up to two places per tensor, then allocates the remaining places using tensor size and the first gradient's squared norm. Within tensor $j$, I draw $k_j$ of its $N_j$ coordinates uniformly and keep those indices throughout training.

$$
\widehat G_{\mathrm{Xraw}}=\sum_j\frac{N_j}{k_j}\sum_{i\in I_j}c_i,\qquad \sum_j k_j=k.
$$

Because each tensor has a fixed quota, differences between tensor means no longer contribute to sampling variance. The remaining error depends on the spread *within* each tensor and the [allocation of samples](data/README.md#xraw-allocation-and-error).

## How closely do the learning rates track the full trace?

Meta-Lion changes the log learning rate by a fixed step in a direction set by the current estimate and momentum $z_t$:

$$
\log\alpha_{t+1}=\log\alpha_t-\eta\operatorname{sign}(0.9z_t+0.1\widehat G_t),\qquad z_{t+1}=0.99z_t+0.01\widehat G_t.
$$

An error in magnitude can leave the next rate unchanged if the mixture keeps its sign. It can still affect later decisions through momentum.

![At 32 and 64 times the square root of the parameter count, Xraw tracks the decline of the full learning rate much more closely than either small sample.](figures/resnet-rates.png)

*ResNet-18, 11,173,962 weights. Lines show mean learning rates relative to initialization. Bands span the two paired seeds. The same full-trace reference appears in each panel.* [Epoch data](resnet-xraw-epochs.csv)

At $64\sqrt n$, Xraw stored 1.91% of the traces. On [two dense reference runs](data/README.md#learning-rate-comparisons), the relative RMS error over possible samples was 1.58. Yet when Xraw controlled training, its rate differed from the full rate by a median of **9.9%** across 40 paired epoch ends. At $32\sqrt n$ the corresponding figures were 2.28 and 18.2%. At $\sqrt n$ the schedules diverged.

In a separate four-seed experiment on Walker Walk, I [drew a fresh sample at each update](figures/schedules.png), keeping all traces to measure the error on the sampled optimizer's own path. For the critic, $\lceil\sqrt n\rceil=412$ terms gave an NRMSE of 5.36 but a median learning-rate gap of 8.7% relative to full training. The actor's gap was 32.4% under the same rule.

## Trace storage and training loss

With $m$ meta-parameters, the dense sensitivity matrix has $nm$ entries. Keeping the same $k$ rows throughout training takes $km$ entries plus $k$ indices. The Hessian-free recurrence can update each retained row directly from the corresponding weight step. For fixed $C$ and $k=\lceil C\sqrt n\rceil$, trace storage and trace work per update fall from $O(nm)$ to $O(m\sqrt n)$. Backpropagation and the $O(n)$ base Lion update remain dense.

For scalar Lion + Lion, I used a [fixed uniform sample](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py) with $C=254/\sqrt{25348}\approx1.595$. I matched initialization and minibatch order within each pair. The table gives mean test cross-entropy after 10,000 updates, first for the original three seeds and then including two more.

| CIFAR-10 ResNet-18 | Stored traces | Extra optimizer state | Test CE, seeds 1 to 3 | Test CE, seeds 1 to 5 |
|:--|--:|--:|--:|--:|
| Full trace | 11,173,962 | 89,391,708 B | 0.9037 | 0.9178 |
| Uniform sample | 5,333 | 64,004 B | 0.8572 | 0.8504 |
| Fixed-rate Lion | 0 | 0 B | 0.7803 | 0.7936 |

The **99.93% reduction** counts persistent tensors beyond base Lion, including an unused second-moment buffer in the full implementation and indices in the sampled one. It is not a reduction in total GPU memory. Final test loss was lower with the sample than with the full trace in all five pairs. Fixed-rate Lion had the lowest loss. [Paired results](paired-endpoints.csv) · [Byte counts](data/README.md#storage-and-training-protocol)

## When does a square-root budget suffice?

For uniform sampling at fixed positive tolerance, the minimum grows at most as fast as $\sqrt n$ precisely when the effective count, discounted for cancellation, grows at least that fast:

$$
k_{\min}=O(\sqrt n)\quad\Longleftrightarrow\quad K=n_{\mathrm{eff}}r^2=\Omega(\sqrt n).
$$

If $K\sim D\sqrt n$, then $k_{\min}\sim\sqrt n/(D\varepsilon^2)$. The coefficient matters: halving the tolerated error quadruples the leading budget. A model with $n=d^2$ weights and one active row of $d$ equal, same-sign contributions has $K=d$. At $\varepsilon=0.50$ it needs about $4\sqrt n$ samples.

![In linear regression the required uniform budget depends on how many coordinates contribute. On Cheetah Run the square-root fit to the first three actors predicts both larger budgets.](figures/root-law.png)

*Left: median analytical minimum over eight seeds per size, at NRMSE 0.50. Right: first tested Xraw budget meeting the same target on all three seeds. The two filled points were held out.* [Controlled moments](data/controlled-moments.csv) · [Frozen predictions](data/panel-forecasts.csv)

In the one-row regression experiment, contributions varied in magnitude. A budget of $6\sqrt n$ covered the analytical uniform minimum in all 80 runs. For Xraw on Cheetah Run, I fitted $22.35\sqrt n$ to three small PPO actors. It predicted 5,995 and 11,720 traces for the two larger actors. The first passing budgets were 6,650 and 12,649.

Cheetah was the only one of five control tasks to pass the [held-out exponent test](figures/transfer.png). For ResNet-18, all ten observed Xraw minima at 0.50 were below $472\sqrt n$. That bound uses all ten widths. Fitting the first seven gave $291\sqrt n$, too small on all three held-out widths.

A fixed budget can still work across tasks without predicting the minimum. At $32\sqrt n$, Xraw met the 0.50 target in **22 of 25** combinations of control task and actor width. Uniform sampling met it in 8.
