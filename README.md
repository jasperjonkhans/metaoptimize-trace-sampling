# Sampled sensitivity traces for MetaOptimize

Jasper Jonkhans · Research exposé - paper in progress

A model with 11.2 million weights needs only one scalar meta-gradient to adapt a global learning rate. How much of the model's sensitivity trace does the optimizer need to estimate that scalar? I tested this by varying which traces I retained while continuing to train every weight.

On CIFAR-10 ResNet-18, increasing a fixed, stratified sample from 3,343 to 106,968 coordinates cut the **mean squared deviation from the full-trace learning-rate schedule by a factor of 45**. Yet the smaller sample had the lower final test loss on both paired seeds. To understand that distinction, I measured estimator accuracy and training performance in separate experiments.

## What Xraw estimates

I use scalar, Hessian-free Lion+Lion from [MetaOptimize (Sharifnassab, Salehkaleybar and Sutton, ICML 2025)](https://proceedings.mlr.press/v267/sharifnassab25a.html). Before a weight update, the optimizer takes the inner product of the existing sensitivity trace $h_t$ and the current gradient $g_t$. My original baseline draws a single uniform sample of $r$ out of $n$ coordinates and scales the sampled sum by $n/r$.

**Xraw** instead allocates a fixed budget across parameter tensors using the first training gradient. It gives each tensor up to two initial places, then assigns spare places using tensor size and gradient energy. Within tensor $j$, it draws $r_j$ of $n_j$ coordinates uniformly without replacement. Those coordinates remain fixed. The raw estimate passed to Meta-Lion is

$$
\widehat z_t=\sum_j\frac{n_j}{r_j}\sum_{i\in S_j}h_{t,i}\,g_{t,i}.
$$

There is no clipping, shrinkage or trace reset. For $r=\lceil c\sqrt n\rceil$, the number of stored trace entries grows as $O(\sqrt n)$ at fixed $c$; backpropagation, weights and base Lion momentum remain dense. I implemented one sensitivity column per weight. The storage argument extends to $O(rm)$ for $m$ columns, but the experiments here use $m=1$.

## Two tests of the same estimator

**1. Hold the training path fixed.** On six teacher–student seeds I ran both Xraw budgets as observers of the same full-trace optimizer. Neither observer could change the gradients it would later see. At $n=1{,}120{,}260$, raising the budget from $\lceil\sqrt n\rceil$ to $\lceil32\sqrt n\rceil$ reduced the median normalized RMS error from **3.37 to 0.51** over 2,048 updates. An error of 1 on this scale is the error of predicting zero throughout. Sign agreement with the dense meta-gradient rose from **61.0% to 81.6%** (median across seeds, excluding zero reference values). The larger panel beat the constant-zero estimate on all six seeds; the smaller panel did so on none. [Per-seed oracle comparisons](teacher-xraw.csv).

**2. Let the estimate control training.** On ResNet-18, I let each Xraw estimate drive its own learning rate for 20 epochs (10,000 updates). Runs within each seed share initialization, batch order and data. Weights can diverge after different meta-updates, so the resulting loss and LR differences compare training paths; they do not measure error against a same-path oracle. I report the two budgets above (0.030% and 0.957% of the coordinates). The sweep also included 64√n and 128√n; one of the two 128√n fits stopped before the final epoch.

| CIFAR-10 ResNet-18 · seeds 1 and 2 | Trace entries | Extra state | Final test CE, seed 1 | Final test CE, seed 2 | Mean LR-MSE vs. full |
|---|---:|---:|---:|---:|---:|
| Full trace | 11,173,962 | 89,391,708 B | 0.8860 | 0.9161 | 0 |
| Historical uniform sample (≈1.60√n) | 5,333 | 64,004 B | 0.8367 | 0.8473 | 9.27 × 10⁻¹⁰ |
| **Xraw · √n** | **3,343** | **40,124 B** | **0.8815** | **0.8788** | **4.40 × 10⁻¹⁰** |
| **Xraw · 32√n** | **106,968** | **1,283,624 B** | **0.9190** | **0.9116** | **9.73 × 10⁻¹²** |

LR-MSE is the mean of the squared learning-rate differences at the 20 matched epoch ends, computed within seed and then averaged across the two seeds. Extra state is persistent optimizer tensor storage beyond base Lion, including sample indices, not peak GPU memory. The historical uniform arm differs from Xraw in both selection and sample size.

### Xraw · √n

![Xraw at √n: training and test cross-entropy, learning rate, signed meta-gradient, LR difference and cumulative LR-MSE for both seeds on a grey background.](figures/xraw-1sqrt.png)

### Xraw · 32√n

![Xraw at 32√n: the same six measurements and axis limits; learning rates track the full-trace baseline more closely on both seeds.](figures/xraw-32sqrt.png)

Solid lines show Xraw; dashed lines in the top row show the paired full-trace run. The signed meta-gradient is the mean of the 500 raw values used in each epoch. The historical reference runs did not log those values, so I show no inferred reference gradients. [Epoch-level data](resnet-xraw-epochs.csv) · [Rebuild the figures](plot_xraw.py) with `python plot_xraw.py` (NumPy and Matplotlib).

**Interpretation.** Meta-Lion changes the log learning rate according to the sign of a mixture of the current meta-gradient and its running momentum. Two estimates can therefore produce the same next LR update despite different magnitudes. Conversely, faithfully reproducing the dense schedule means reproducing a particular optimizer, not necessarily minimizing held-out loss. Here, $32\sqrt n$ tracked that schedule more closely on both seeds, while $\sqrt n$ finished with lower test cross-entropy on both. Two seeds establish the paired observation, not a general preference for a noisier controller.

## Earlier uniform-sampling benchmarks

My original square-root rule used a different calibration: 254 sampled entries at 25,348 weights, or $r(n)=\min(n,\lceil 1.595\ldots\sqrt n\rceil)$. The table below reports the uniform baseline on its original seed sets, not Xraw on the two-seed subset above.

| Benchmark | Paired seeds | Sampled entries | Final test loss ratio | One-sided 95% upper bound | Extra state, full → sampled |
|---|---:|---:|---:|---:|---:|
| Teacher–student regression, 2,048 updates | 6 | 1,689 | 0.882 | 0.942 | 8,962,092 → 20,276 B |
| CIFAR-10 CNN, 2,048 updates | 6 | 631 | 1.006 | 1.035 | 1,248,604 → 7,580 B |
| CIFAR-10 ResNet-18, 20 epochs | 5 | 5,333 | 0.926 | descriptive | 89,391,708 → 64,004 B |

Ratios are geometric means of within-seed sampled/full loss ratios (MSE for regression, cross-entropy for CIFAR-10). Bounds use a one-sided t interval on paired log ratios. [Per-seed endpoints](paired-endpoints.csv) include fixed-rate controls. Historical ResNet state counts without logs follow the optimizer's tensor layout.

In the original end-to-end search, the uniform square-root rule was the lowest-state adaptive configuration tested that met the prespecified 5% loss margin on both six-seed tasks. At the main regression width it matched the dense Meta-Lion update direction in 90.5% of nonzero comparisons in a frozen-checkpoint screen (quarter-power: 85.0%, same anchor). On ResNet-18 it beat the full trace on final test loss on all five original seeds, but fixed-rate Lion still had the lowest loss on each.

## What would establish a scaling law?

Changing $c$ at one width tests a memory budget, not the exponent in $r(n)=\lceil c n^\alpha\rceil$. For a frozen population of products $x_i=h_i g_i$ with nonzero mean, uniform sampling without replacement gives relative variance $(1/r-1/n)s_x^2/\bar x^2$, where $s_x^2$ uses denominator $n-1$. I would use this relation to screen budgets at several widths, then identify the smallest budget that meets a prespecified **validation-loss** margin in paired training runs. Predicting that budget at a held-out width would be a stronger test of $\alpha=1/2$ than fitting the widths used to choose it.
