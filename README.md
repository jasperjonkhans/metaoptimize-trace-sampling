# How much memory does MetaOptimize need?

Jasper Jonkhans · Research exposé · Work in progress · [Implementation](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py) · [Data and methods](data/)

**2.57 MB instead of 44.70 MB for sensitivity traces and indices.** On a CIFAR-10 ResNet-18 with 11,173,962 weights, I used 213,936 traces to adapt the learning rate. Mean final test cross-entropy was 0.9227 with sampling and 0.9274 with the full trace across 16 paired seeds. Yet the sampled learning rates missed the original tracking target.

How small can the sample be? That depends on what it must preserve. In the [same regression problem](#same-regression-different-exponents), matching the learning rate takes $\Theta(\sqrt n)$ traces while estimating the magnitude of the meta-gradient takes $\Theta(n)$. A low [test loss](#trace-storage-and-training-loss) is a third objective. The distinction matters most when we [learn several hyperparameters at once](#from-one-learning-rate-to-many-meta-parameters).

## What determines the sample size?

[MetaOptimize](https://proceedings.mlr.press/v267/sharifnassab25a.html) adapts hyperparameters during training. For a single global learning rate, the **Full** optimizer maintains a sensitivity trace $H_i$ for each weight: an estimate of how the weight responds to a change in the log learning rate. I keep a fixed sample of $k$ traces instead. Backpropagation and the base Lion update still use all $n$ weights.

For an error metric $M$ and tolerance $\tau$, the object of interest is the **smallest** passing budget:

$$
k_{\min}^{M}(n,\tau)=\min\{k:M(n,k)\le\tau\}.
$$

Finding a working budget gives an upper bound on this minimum. It does not tell us how the minimum scales.

### Estimating the meta-gradient on a fixed path

Let $g_i$ be the current loss gradient and $c_i=H_i g_i$ the contribution of weight $i$. The full meta-gradient is $G=\sum_i c_i$. With $B=\sum_i c_i^2$ and $L=\sum_i|c_i|$, the signal fraction $q$ separates concentration from cancellation:

$$
q=\frac{G^2}{nB}=\frac{n_{\mathrm{eff}}}{n}r^2,\qquad
n_{\mathrm{eff}}=\frac{L^2}{B},\qquad r=\frac{|G|}{L}.
$$

A few large contributions reduce the effective count. Opposing signs reduce $r$. Both make estimation harder. For a uniform sample $I$ drawn without replacement, independently of the path, $\widehat G=(n/k)\sum_{i\in I}c_i$ is unbiased. For $n\ge2$ and $G\ne0$, finite-population variance gives

$$
\frac{\mathbb E[(\widehat G-G)^2]}{G^2}=\frac{n-k}{k(n-1)}\left(\frac1q-1\right),\qquad
k_{\min}^{G}=\max\left(1,\left\lceil\frac{n(1-q)}{1-q+(n-1)q\varepsilon^2}\right\rceil\right).
$$

Here $\varepsilon>0$ bounds relative RMS error. For example, if 100 of 10,000 weights contribute equally with the same sign, 1,985 samples suffice at 20% error. Reverse 25 signs and the same effective count now requires 4,994 samples.

For a whole run, divide the summed mean squared error by $\sum_t G_t^2$ before taking the square root (NRMSE). The same formula holds with $q_{\mathrm{agg}}=\sum_t G_t^2/(n\sum_t B_t)$ when the signal is nonzero. This evaluates samples **on Full's path**. Once a sample controls the learning rate, the path itself depends on the draw, so the fixed-path calculation no longer applies directly.

![Uniform sampling error against the share of weights sampled, on linear axes for ten ResNet-18 widths and three seeds.](figures/uniform-error.png)

*Each curve covers 128 budgets. The horizontal axis is the fraction of weights sampled, not the fraction of memory used.* [Zoom into the first 1%](figures/uniform-detail.png) · [Measurements](data/resnet.csv.gz)

## When does a square-root budget suffice?

For uniform sampling at fixed positive tolerance, the exact formula implies

$$
k_{\min}^{G}=O(\sqrt n)\quad\Longleftrightarrow\quad K=nq=\Omega(\sqrt n).
$$

If $K\sim A\sqrt n$, then $k_{\min}^{G}\sim\sqrt n/(A\varepsilon^2)$. Halving the tolerated error quadruples the leading budget. If $K$ stays bounded, the minimum is linear in $n$.

## Why tracking the learning rate can be cheaper

Meta-Lion updates the log learning rate using the **sign** of a mixture of the current estimate and momentum:

$$
\log\alpha_{t+1}=\log\alpha_t-\eta\operatorname{sign}(0.9z_t+0.1\widehat G_t),\qquad z_{t+1}=0.99z_t+0.01\widehat G_t.
$$

Multiplying the entire sequence of meta-gradients by one positive constant scales the momentum by the same amount and leaves every decision unchanged. To compare the learning rates actually applied in paired runs, I use

$$
D^2(n,k)=\mathbb E\left[\frac1T\sum_{t=1}^T\log^2\left(\frac{\alpha_t^{(k)}}{\alpha_t^{\mathrm{Full}}}\right)\right],\qquad k_{\min}^{\mathrm{LR}}(n,F)=\min\{k:\exp(D(n,k))\le F\}.
$$

A ratio of 1.30 at every step, or its reciprocal, gives a factor of 1.30. This is **not** a 30% cap on the last step, any single seed, or test loss.

### Same regression, different exponents

Take $n=d^2$ weights and loss $\ell(w)=(a^\top w-0.75)^2/2$. Only one row is active. One coefficient is $1/2$ and the other $d-1$ each equal $1/[2(d-1)]$. Use one fixed uniform sample, zero initial weights and moments, Hessian-free Lion and Meta-Lion, no weight decay, $\alpha_0=\eta=10^{-3}$, discount 1 and 1,000 updates.

All active gradients are positive multiples of the same residual. Lion therefore gives those weights identical updates and traces. If the sample hits the row, the estimated meta-gradient is Full's multiplied by $(n/k)\sum_{i\in I}a_i>0$ at every step. By induction the learning rates match exactly. A miss freezes the rate at its initial value, giving log-RMS distance $D_0\approx0.4015704$ from Full.

$$
D^2(n,k)=D_0^2 P_0,\qquad P_0=\frac{\binom{n-d}{k}}{\binom nk}=\prod_{j=0}^{k-1}\left(1-\frac d{n-j}\right)\longrightarrow e^{-C}\quad\text{when } k\sim C\sqrt n.
$$

The miss probability decreases with $k$. Inverting it gives the first limit below for $1<F<e^{D_0}$. For the second, the contributions on Full's path are $a_iG_t$ and $\sum_i a_i^2\to1/4$. Substitution into the variance formula gives

$$
\frac{k_{\min}^{\mathrm{LR}}(n,F)}{\sqrt n}\longrightarrow 2\log\frac{D_0}{\log F},\qquad
\frac{k_{\min}^{G}(n,\varepsilon)}{n}\longrightarrow\frac{1}{1+4\varepsilon^2}.
$$

| Requirement | Leading budget | Exact minimum at 1,048,576 weights |
|:--|--:|--:|
| Learning-rate factor 1.18 | $1.77265\sqrt n$ | 1,813 |
| Learning-rate factor 1.30 | $0.85130\sqrt n$ | 871 |
| Meta-gradient NRMSE 0.50 | $n/2$ | 524,544 |

Hitting any active coordinate is enough to get the direction right. Estimating the magnitude requires accounting for the coordinate that carries half the mass. These constants belong to the regression, not to CIFAR-10.

## Xraw: sampling within tensors

A small tensor can contribute heavily to $G$ yet receive few samples in a global draw. **Fixed Xraw** reserves up to two places per tensor, then allocates the remaining places using tensor size and the first gradient's squared norm. Within tensor $j$, the optimizer draws $k_j$ of its $N_j$ coordinates uniformly without replacement, keeps the indices throughout training and uses

$$
\widehat G_{\mathrm{Xraw}}=\sum_j\frac{N_j}{k_j}\sum_{i\in I_j}c_i,\qquad \sum_j k_j=k.
$$

On an independent reference path, the variance now depends on the spread *within* tensors and the [allocation of samples](data/README.md#xraw-allocation-and-error). The global uniform formula does not give the Xraw minimum.

## How closely do the learning rates track the full trace?

I tested two fixed budgets on four CIFAR-10 ResNet-18 widths. Each of 16 paired seed blocks contained Full, both budgets at each width, and two additional diagnostic runs: **224 trainings**, each with 20 epochs and 10,000 updates. Initial weights and minibatch order matched within each pair. The sampled optimizer controlled its own learning rate.

**The original target was a factor of 1.10. Even the larger budget failed at widths 32 and 64.** The table instead asks how much tolerance makes each tested rule sufficient. Each column takes the worst of the four widths.

| Fixed budget | Observed factor | Simultaneous 95% upper bound | Worst bound including leave-one-block-out | Rounded up |
|:--|--:|--:|--:|--:|
| $\lceil160\sqrt n\rceil$ | 1.1506 | 1.1737 | 1.1764 | **1.18** |
| $\lceil64\sqrt n\rceil$ | 1.2295 | 1.2688 | 1.2729 | **1.28** |

At **1.18**, the smaller rule fails at width 64 (lower bound 1.1915). At **1.30**, it suffices with **60% fewer traces**. These thresholds were read off after the experiment. The approximate bands use 10,000 bootstrap resamples of whole seed blocks across ten active comparisons and four constant-rate controls. They do not establish a minimum or an asymptotic exponent for ResNet-18.

The distinction between the two metrics also shows up in the data. At width 64, tracking within a factor of 1.18 took at most **534,840 traces**. Reaching NRMSE 0.50 on the pooled Full trajectories required **1,321,436 traces** under the same Xraw allocation rule.

The earlier [two-seed learning-rate plots](figures/resnet-rates.png) use a different statistic: the median relative gap at 40 paired epoch ends. At $64\sqrt n$ that gap was 9.9%, despite a reference NRMSE of 1.58. [Epoch data](resnet-xraw-epochs.csv) · [Definitions](data/README.md#learning-rate-comparisons) · [Separate Walker Walk study with fresh draws](figures/schedules.png)

## Trace storage and training loss

### Does a smaller sample hurt final test loss?

In the 16-block study, the smaller panel had lower mean test cross-entropy than Full at **three of four widths**. I evaluated each model on all 10,000 CIFAR-10 test images after epoch 20. The last two columns compare the smaller panel with Full.

| Width | Full | $160\sqrt n$ | $64\sqrt n$ | Lower loss than Full | Trace and index bytes / Full |
|--:|--:|--:|--:|--:|--:|
| 8 | 1.2269 | 1.2252 | **1.2083** | 13/16 | 45.72% |
| 16 | 1.2297 | 1.2405 | **1.2212** | 10/16 | 22.92% |
| 32 | **1.0777** | 1.0789 | 1.0803 | 8/16 | 11.48% |
| 64 | 0.9274 | 0.9248 | **0.9227** | 9/16 | 5.74% |

At width 64 the mean paired difference was −0.0047, with a standard deviation of 0.0294 across seeds. Test loss was descriptive. The learning-rate bands do not apply to it. The constant-rate control compared schedules only; it was not a separately trained baseline. The 16-block results are reported here in aggregate, separately from the earlier runs in this repository.

### Can sampling beat both Full and fixed-rate Lion?

Two earlier CIFAR-10 studies trained all three methods. **Base** is Lion with a fixed learning rate. **Sampled** uses a fixed, globally uniform panel rather than Xraw. The budgets were about $1.6\sqrt n$. The table reports all paired seeds, not just the runs where sampling won.

| Model | Updates | Traces sampled | Base | Full | Sampled | Sampled beat both |
|:--|--:|--:|--:|--:|--:|--:|
| CNN, 156,074 weights | 2,048 | 631 | 0.8861 | **0.8621** | 0.8675 | 2/6 |
| ResNet-18, 11,173,962 weights | 10,000 | 5,333 | **0.7936** | 0.9178 | 0.8504 | 0/5 |

With **631 traces**, the CNN beat both baselines on seeds 1 and 2. On average, it beat Base but not Full. The sampled ResNet beat Full in all five pairs and lost to Base in all five. Neither study establishes a lower mean test loss than both baselines. [Paired endpoints](paired-endpoints.csv)

In the five-seed ResNet study, Full used 89,391,708 extra bytes and the uniform sample used 64,004. That **99.93% reduction** includes an unused full-size buffer in the original Full optimizer. The opening comparison uses a tighter baseline: one FP32 trace per weight, no spare buffer. Neither comparison measures total GPU memory. [Storage and training protocol](data/README.md#storage-and-training-protocol)

## Does the budget transfer to larger models?

![Uniform minima in controlled regression and a square-root prediction for Xraw on larger Cheetah Run actors.](figures/root-law.png)

*Left: median analytical minimum over eight seeds per size at NRMSE 0.50. Right: first tested Xraw budget meeting that target on all three seeds. The two filled points were held out.* [Controlled moments](data/controlled-moments.csv) · [Frozen predictions](data/panel-forecasts.csv)

In the controlled one-row experiment, $6\sqrt n$ covered the uniform minimum in all 80 runs. On Cheetah Run, fitting $22.35\sqrt n$ to three small PPO actors predicted 5,995 and 11,720 traces for two larger actors. The first passing budgets were 6,650 and 12,649. Cheetah was the only one of five control tasks to pass the [held-out exponent test](figures/transfer.png). For ResNet-18 the fit to seven widths underestimated all three held-out minima.

A rule can still be useful without predicting the minimum. At $32\sqrt n$, Xraw met the 0.50 target in 22 of 25 combinations of control task and actor width. Uniform sampling met it in 8.

## From one learning rate to many meta-parameters

A dense sensitivity matrix has one row per model weight and one column per meta-parameter, with $H_{ij}=\partial w_i/\partial\lambda_j$. The meta-gradient contribution is $H^\top\nabla_w\ell$. If the recurrence can update selected rows without the rest of the matrix, the columns can share a single index per sampled row. With FP32 sensitivities and 64-bit indices, the storage in bytes is

$$
S_{\mathrm{Full}}=4nm,\qquad S_{\mathrm{sample}}=4km+8k,\qquad
\frac{S_{\mathrm{sample}}}{S_{\mathrm{Full}}}=\frac{k}{n}\left(1+\frac{2}{m}\right).
$$

With one learning rate, sampling saves trace memory only if $3k<n$. At width 8 the larger panel actually used **more** bytes than Full. At width 64, keeping 213,936 rows for 16 meta-parameters would take **15.40 MB instead of 715.13 MB**. This is a storage calculation, not an experiment with 16 meta-parameters. The CIFAR-10 runs used $m=1$.

The next test is to vary $n$ and $m$ independently, choose budgets on validation data, then compare final test loss against both Full and Base on fresh paired seeds. The key question is whether the required number of rows stays small as more hyperparameters are learned. If $k_{\min}=O(\sqrt n)$ uniformly in $m$, trace storage falls from **$\Theta(nm)$ to $O(m\sqrt n)$**. If the metric requires a fixed fraction of all rows, it remains **$\Theta(nm)$**. The weights, base optimizer and backpropagation remain dense in either case.
