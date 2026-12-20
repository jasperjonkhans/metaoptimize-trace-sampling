# How much memory does MetaOptimize need?

Jasper Jonkhans · Research exposé · [Implementation](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py) · [Data and methods](data/)

Meta-gradient methods are gradient-based methods for hyperparameter learning. In recent years, research has shown that in many settings, learning discount factors and learning rates can substantially affect how quickly a model learns and how well it performs.

These performance gains can come with substantial increases in memory use and running time. In the Hessian-free variant of [MetaOptimize](https://proceedings.mlr.press/v267/sharifnassab25a.html) we study, the full method tracks how each model parameter responds to changes in each meta-parameter. With $n$ model parameters and $m$ meta-parameters, storing these sensitivities takes $\Theta(nm)$ space. The full method performs $\Theta(nm)$ operations per training step to update them and compute the meta-gradient.

This research exposé investigates how closely we can reproduce the meta-parameters learned by the full method if we approximate the meta-gradient using only a small subset of the $n$ model parameters. We call the size of this subset $k$. We still update all $n$ model parameters.

We present a framework that relates properties of the learning problem and the learner to the minimum sample size $k_{\min}$ needed to stay within a given error $\epsilon_0$. For each positive meta-parameter, we compare its logarithm with that of the corresponding meta-parameter in the full method. Our error measure is the root mean square of this difference over training steps and paired runs.

We use this framework to derive asymptotic bounds on $k_{\min}$. In one regression problem, reproducing the learning rate requires $\Theta(\sqrt n)$ samples, while estimating the meta-gradient to a fixed relative accuracy requires $\Theta(n)$. On CIFAR-10, we tested our sampling method, Xraw, across a 63-fold increase in the number of ResNet-18 weights. Tracking $\lceil160\sqrt n\rceil$ sensitivities sufficed for a learning-rate error factor of 1.18 at all four widths. It missed our original target of 1.10 at the two largest widths.

## What determines the sample size?

Let $\lambda_{j,t}^{(k)}$ be the value of meta-parameter $j$ used at step $t$ when a fixed sample of $k$ weights controls training. Full uses all $n$ weights. Starting both runs from the same model and using the same minibatches, we compare the values they actually apply:

$$
D_j(n,k)=\sqrt{\mathbb E\left[\frac{1}{T}\sum_{t=0}^{T-1}
\left(\log\frac{\lambda_{j,t}^{(k)}}{\lambda_{j,t}^{\mathrm{Full}}}\right)^2\right]},
\qquad k_{\min,j}(n,\epsilon_0)=\min\{k:D_j(n,k)\le\epsilon_0\}.
$$

The expectation includes the random sample and the training seed. In our CIFAR-10 experiments, the only meta-parameter is the global learning rate $\alpha$. We report the error as a factor $F=\exp(D)$, so a target of 1.18 corresponds to $\epsilon_0=\log(1.18)$. A learning rate that is always 1.18 times Full's gives the same factor as one that is always $1/1.18$ times Full's. Individual steps, including the last, can differ by more. The factor does not bound test loss.

### Why the learner matters

For each weight $i$, a sensitivity trace $H_{ti}$ estimates how the weight responds to a change in the log learning rate. Multiplying it by the current loss gradient $g_{ti}$ gives the weight's contribution $c_{ti}=H_{ti}g_{ti}$ to the full meta-gradient $G_t=\sum_i c_{ti}$.

[Meta-Lion](https://proceedings.mlr.press/v267/sharifnassab25a.html) uses the sign of a mixture of the estimated meta-gradient and its momentum $z_t$:

$$
b_t=\text{sign}(0.9z_t+0.1\widehat G_t),\qquad
\log\alpha_{t+1}=\log\alpha_t-\eta b_t,\qquad
z_{t+1}=0.99z_t+0.01\widehat G_t.
$$

With zero initial momentum, multiplying every meta-gradient by the same positive constant scales the momentum by that constant. Every sign decision stays the same, so the learner follows exactly the same learning-rate schedule.

More generally, let $E$ be the event that the sampled and full learners make different sign decisions at least once before the last applied rate. Until the first disagreement, the weights and retained traces coincide. We can therefore identify that first disagreement on Full's trajectory. After it, the two runs can follow different paths.

For a fixed meta-step size $\eta$ without clipping, the first disagreement creates a log gap of at least $\eta$. Each later step can add at most $2\eta$ to the gap. This gives bounds on the tracking error:

$$
\frac{\eta^2}{T}\Pr(E)\le D^2(n,k)\le (2\eta T)^2\Pr(E).
$$

For fixed $T$ and $\eta>0$, the tracking error tends to zero exactly when the probability of a disagreement tends to zero. The following example gives the minimum sample size at a fixed, nonzero tolerance.

### Same regression, different exponents

Take $n=d^2$ weights in one tensor and the loss $\ell(w)=(a^\top w-0.75)^2/2$. Only one row of $d$ coefficients is nonzero. One coefficient is $1/2$ and the remaining $d-1$ each equal $1/[2(d-1)]$. We draw a uniform sample $I$ without replacement and keep it for 1,000 updates. We use Lion and Meta-Lion with zero initial weights, traces and moments, $\alpha_0=\eta=10^{-3}$, discount 1 and no weight decay.

All active gradients are positive multiples of the same residual. Lion gives the active weights identical updates, so their traces stay equal. If the sample hits the row, the estimated meta-gradient equals Full's multiplied by the same positive factor $(n/k)\sum_{i\in I}a_i$ at every step. The learning rates match exactly. If the sample misses the row, the learning rate stays at its initial value, at a log RMS distance $D_0\approx0.4015704$ from Full.

The squared tracking error is therefore $D_0^2$ times the probability of missing the row:

$$
D^2(n,k)=D_0^2\frac{\binom{n-d}{k}}{\binom nk}
=D_0^2\prod_{i=0}^{k-1}\left(1-\frac{d}{n-i}\right)
\longrightarrow D_0^2 e^{-C}\quad\text{for } k\sim C\sqrt n.
$$

The miss probability decreases with $k$. For $0<\epsilon_0<D_0$, inverting this limit gives

$$
k_{\min}(n,\epsilon_0)\sim 2\log\left(\frac{D_0}{\epsilon_0}\right)\sqrt n.
$$

Any active coordinate gives the right direction. Estimating the magnitude of the meta-gradient requires accounting for the single coordinate that carries half the mass. On Full's trajectory, $c_{ti}=a_iG_t$ and $\sum_i a_i^2\to1/4$. Substituting these into the [sampling variance](#when-does-a-square-root-budget-suffice) gives $k_{\min}^{G}/n\to1/(1+4\varepsilon^2)$ at fixed normalized root mean square error (NRMSE) $\varepsilon$.

| Requirement | Leading budget | Exact minimum at 1,048,576 weights |
|:--|--:|--:|
| Learning-rate factor 1.18 | $1.77265\sqrt n$ | 1,813 |
| Learning-rate factor 1.30 | $0.85130\sqrt n$ | 871 |
| Meta-gradient NRMSE 0.50 | $n/2$ | 524,544 |

## Xraw: sampling within tensors

A small tensor can contribute heavily to the meta-gradient yet receive few samples in a global draw. Xraw reserves up to two places per tensor, then allocates the remaining places according to tensor size and the squared norm of the first gradient. Within each tensor $j$, we draw $k_j$ of its $N_j$ coordinates uniformly without replacement and keep their indices throughout training. We estimate the meta-gradient by expanding each sample sum to the size of its tensor:

$$
\widehat G_t=\sum_j\frac{N_j}{k_j}\sum_{i\in I_j}c_{ti},\qquad \sum_j k_j=k.
$$

On an independent reference path, the sampling variance now depends on the spread of contributions *within* tensors and on [how we allocate the sample](data/README.md#xraw-allocation-and-error). In the tracking experiments, this estimate directly controls the learning rate.

## How closely do the learning rates track the full trace?

We trained ResNet-18 on CIFAR-10 at widths 8, 16, 32 and 64, ranging from 176,402 to 11,173,962 weights. Each of 16 seed blocks included Full and two Xraw budgets at each width, plus two diagnostic runs. In total, we trained 224 models for 20 epochs each and recorded the learning rate applied at every one of the 10,000 updates.

At $\lceil160\sqrt n\rceil$, the observed error factor rose from 1.0711 at width 8 to 1.1506 at width 64. The table gives the worst result across widths for each budget. We also repeated the analysis leaving out one seed block at a time.

| Traces sampled | Observed factor | Simultaneous 95% upper bound | Worst upper bound with one block omitted |
|:--|--:|--:|--:|
| $\lceil160\sqrt n\rceil$ | 1.1506 | 1.1737 | 1.1764 |
| $\lceil64\sqrt n\rceil$ | 1.2295 | 1.2688 | 1.2729 |

The larger budget met the prespecified secondary target of 1.20 at all four widths. We obtained 1.18 by rounding up the largest upper bound after the experiment. At width 64, the smaller budget missed 1.18 even at its lower confidence bound of 1.1915. If we allow a factor of 1.30, the smaller budget suffices at all four widths with 60% fewer traces.

We estimated simultaneous bands by resampling whole seed blocks 10,000 times across ten Xraw comparisons and four constant-rate controls. With 16 blocks the bands are approximate. These results tell us which budgets worked at the tested sizes. They do not establish how the minimum scales on CIFAR-10.

At width 64, 534,840 traces sufficed for a learning-rate factor of 1.18. Reaching NRMSE 0.50 for the meta-gradient on the pooled Full trajectories required 1,321,436 traces under the same Xraw allocation rule.

The [earlier learning-rate plots](figures/resnet-rates.png) show two seeds and use a different statistic. Across 40 [paired epoch ends](resnet-xraw-epochs.csv), the median relative learning-rate gap was 9.9% at $64\sqrt n$ and 18.2% at $32\sqrt n$. The corresponding [reference NRMSEs](data/README.md#learning-rate-comparisons) were 1.58 and 2.28. In a separate [Walker Walk experiment](figures/schedules.png) we kept all traces and drew a fresh sample each step.

## Trace storage and test loss

With one FP32 trace per weight, Full uses $4n$ bytes. Xraw stores one FP32 trace and one 64-bit index per sampled weight, or $12k$ bytes. At width 64, the smaller panel kept 213,936 traces and used 2.57 MB instead of 44.70 MB. Its mean test cross-entropy was 0.9227, compared with 0.9274 for Full.

We evaluated each model on all 10,000 CIFAR-10 test images after epoch 20. The last two columns compare the smaller panel with Full.

| Width | Full | $160\sqrt n$ | $64\sqrt n$ | Lower test loss than Full | Trace and index bytes / Full |
|--:|--:|--:|--:|--:|--:|
| 8 | 1.2269 | 1.2252 | **1.2083** | 13/16 | 45.72% |
| 16 | 1.2297 | 1.2405 | **1.2212** | 10/16 | 22.92% |
| 32 | **1.0777** | 1.0789 | 1.0803 | 8/16 | 11.48% |
| 64 | 0.9274 | 0.9248 | **0.9227** | 9/16 | 5.74% |

The smaller panel had lower mean loss than Full at three of four widths. At width 64, the mean paired difference was $-0.0047$ with a standard deviation of 0.0294 across seeds. The test losses are descriptive. The confidence bands in Figure 1 apply only to learning-rate tracking. The constant-rate control compared schedules without training a separate model.

### Can sampling beat both Full and fixed-rate Lion?

Two earlier CIFAR-10 experiments trained all three methods. Base used a fixed learning rate. The sampled optimizer used a fixed, globally uniform sample of about $1.6\sqrt n$ traces rather than Xraw. The table gives mean final test cross-entropy over all [paired seeds](paired-endpoints.csv).

| Model | Updates | Traces sampled | Base | Full | Sampled | Sampled beat both |
|:--|--:|--:|--:|--:|--:|--:|
| CNN, 156,074 weights | 2,048 | 631 | 0.8861 | **0.8621** | 0.8675 | 2/6 |
| ResNet-18, 11,173,962 weights | 10,000 | 5,333 | **0.7936** | 0.9178 | 0.8504 | 0/5 |

With 631 traces, the CNN beat both baselines on seeds 1 and 2. On average, it beat Base but lost to Full. The sampled ResNet beat Full in all five pairs and lost to Base in all five. The ranking was the same on the original three seeds: 0.7803 for Base, 0.8572 for sampling and 0.9037 for Full. Neither experiment showed a lower mean test loss than both baselines.

In the five-seed ResNet experiment, the [original Full implementation](data/README.md#storage-and-training-protocol) used 89,391,708 extra bytes and the sampled implementation used 64,004. That 99.93% reduction includes an unused full-size buffer in Full. The 16-block comparison above counts only traces and indices. Neither measures total GPU memory.

## When does a square-root budget suffice?

For the separate question of estimating the meta-gradient on a fixed training path, we can solve for the minimum under uniform sampling. Write $G=\sum_i c_i$, $L=\sum_i|c_i|$ and $B=\sum_i c_i^2$ at one step. The signal fraction $q$ separates concentration from cancellation:

$$
q=\frac{G^2}{nB}=\frac{n_{\mathrm{eff}}}{n}r^2,\qquad
n_{\mathrm{eff}}=\frac{L^2}{B},\qquad r=\frac{|G|}{L}.
$$

A few large contributions reduce the effective count $n_{\mathrm{eff}}$. Opposing signs reduce the fraction $r$ that survives cancellation. Both increase the sample size needed for a given relative accuracy.

For a uniform sample $I$ drawn without replacement, independently of the path, $\widehat G=(n/k)\sum_{i\in I}c_i$ is unbiased. For $n\ge2$ and $G\ne0$, the [finite-population variance](https://doi.org/10.1080/01621459.1952.10483446) gives

$$
\frac{\mathbb E[(\widehat G-G)^2]}{G^2}=\frac{n-k}{k(n-1)}\left(\frac1q-1\right),\qquad
k_{\min}^{G}=\max\left(1,\left\lceil\frac{n(1-q)}{1-q+(n-1)q\varepsilon^2}\right\rceil\right).
$$

If 100 of 10,000 weights contribute equally with the same sign, 1,985 samples suffice at 20% relative RMS error. Reverse 25 signs and the same effective count now requires 4,994 samples.

For a whole run, we sum the expected squared errors over time, divide by $\sum_t G_t^2$ and take the square root to obtain NRMSE. The same formula holds with $q_{\mathrm{agg}}=\sum_t G_t^2/(n\sum_t B_t)$ when the signal is nonzero. At a fixed positive tolerance, $k_{\min}^{G}=O(\sqrt n)$ exactly when $K=nq_{\mathrm{agg}}=\Omega(\sqrt n)$. If $K\sim A\sqrt n$, then $k_{\min}^{G}\sim\sqrt n/(A\varepsilon^2)$. Halving the tolerated error quadruples the leading budget in this case.

![Uniform sampling error against the share of weights sampled for ten ResNet-18 widths.](figures/uniform-error.png)

*Figure 2. Meta-gradient estimation error on Full's trajectory. Each curve covers 128 sample sizes. The sampled estimates do not control training here.* [First 1%](figures/uniform-detail.png) · [Measurements](data/resnet.csv.gz)

### Does the budget transfer to larger models?

![Uniform minima in controlled regression and a square-root prediction for Xraw on larger Cheetah Run actors.](figures/root-law.png)

*Figure 3. Left: median analytical minimum over eight seeds per size at NRMSE 0.50. Right: first tested Xraw budget meeting that target on all three seeds. The two filled points were held out.* [Controlled moments](data/controlled-moments.csv) · [Frozen predictions](data/panel-forecasts.csv)

In a separate one-row regression experiment, $6\sqrt n$ covered the uniform minimum in all 80 runs. On Cheetah Run, fitting $22.35\sqrt n$ to three small PPO actors predicted 5,995 and 11,720 traces for two larger actors. The first passing budgets were 6,650 and 12,649. Cheetah was the only one of five control tasks to pass the [held-out exponent test](figures/transfer.png). For ResNet-18, the fit to seven widths underestimated all three held-out minima at NRMSE 0.50.

At $32\sqrt n$, Xraw met the 0.50 target in 22 of 25 combinations of control task and actor width. Uniform sampling met it in 8. These experiments measured the error of the meta-gradient estimate. They did not test how closely a sampled PPO learner reproduces the full learning rate.

## From one learning rate to many meta-parameters

With $m$ meta-parameters, the sensitivity matrix has one row per model weight and one column per meta-parameter. If we can update the selected rows independently of the rest, all $m$ columns can share one index per sampled weight. For FP32 sensitivities and 64-bit indices the storage in bytes is

$$
S_{\mathrm{Full}}=4nm,\qquad S_{\mathrm{sample}}=4km+8k,\qquad
\frac{S_{\mathrm{sample}}}{S_{\mathrm{Full}}}=\frac{k}{n}\left(1+\frac{2}{m}\right).
$$

With one learning rate, the sample and its indices take less space than Full only if $3k<n$. At width 8 the larger panel used more memory than Full. At width 64, keeping the same 213,936 rows for 16 meta-parameters would take 15.40 MB instead of 715.13 MB. This is a storage calculation. The CIFAR-10 experiments used $m=1$.

The open question is how many rows a single sample needs to track every meta-parameter within its tolerance as $m$ grows. We plan to vary $n$ and $m$ independently, choose sample sizes on validation data and compare test loss against Full and Base on fresh paired seeds. If $O(\sqrt n)$ shared rows suffice uniformly in $m$, sensitivity storage falls from $\Theta(nm)$ to $O(m\sqrt n)$. If a fixed fraction of all rows is necessary, it remains $\Theta(nm)$.
