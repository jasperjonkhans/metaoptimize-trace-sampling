# Measurements and methods

[Research exposé](../README.md) · [Analysis](../results.py) · [Figures](../figures.py)

From the repository root, run `python results.py`, then `python figures.py` and `python plot_xraw.py`. These commands check the numerical comparisons and render the figures as PNG and vector PDF. They use the tables and arrays in this repository, without retraining. Tested with Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.2. The figures use Liberation Sans and STIX math.

The unit of replication is one training seed. Different samples, grid points and updates from one run are not independent training runs. An observer estimates the meta-gradient on a fixed path. A sample that controls the optimizer changes that path. The reports below keep the two measurements separate.

## Error at a fixed budget

[ResNet-18 measurements](resnet.csv.gz) · [Uniform error curves](../figures/uniform-error.pdf) · [First 1%](../figures/uniform-detail.pdf) · [Threshold comparison](../figures/budget-share.pdf) · [PPO actor measurements](actors.csv.gz)

The opening plot shows the three uniform sampling curves for each ResNet width on shared linear axes. The vertical guides mark $k=\sqrt n$ and $k=n^{3/4}$. The first 1% of the horizontal range contains the square-root budget at every width. The detail view expands that region without changing the vertical scale. Neither plot measures storage or shows the paths of the sampled optimizer.

On CIFAR-10 the dense optimizer ran for 10,000 updates per seed. I recorded 400 pre-update observations at indices 0, 25, ..., 9,975. Each method used three independent draws of a fixed panel of coordinates per seed. Different budgets within one draw share coordinates. For budget $k$ and seed $s$, the reported NRMSE is

$$
E_s(k)=\sqrt{\frac{\sum_{a=1}^{3}\sum_t(\widehat G_{sta}(k)-G_{st})^2}{3\sum_t G_{st}^2}}.
$$

The grid minimum $k_\star$ is the smallest tested budget with $E_s(k)\le\varepsilon$ on **every** seed. This need not equal the analytical minimum $k_{\min}$ for the expected squared sampling error. I applied the threshold directly to the measurements, without smoothing, interpolation or averaging seed-specific minima.

The CIFAR-10 sweep used seeds 11, 22 and 33. At the largest width, $n=21{,}117{,}282$, the first passing budgets were:

| Target NRMSE | Xraw | Uniform |
|:--|--:|--:|
| 0.50 | 2,168,012 | 8,993,358 |
| 0.25 | 5,090,704 | 15,887,881 |

## Xraw allocation and error

For each tensor $j$, let $N_j$ be its size and $w_j=\sqrt{N_j\sum_{i\in j}g_{0i}^2}$ its score from the first training gradient. Start at $k_j=\min(2,N_j)$. Give the next slot to the non-full tensor with the largest $w_j/[k_j(k_j+1)]$. If all remaining scores vanish, use $N_j^2$ in place of $w_j$. Ties go to the first tensor. Draw uniformly without replacement within each tensor and keep those indices. Xraw uses the expanded sum directly, without clipping or shrinkage.

On a path independent of the draws, the contributions from independently sampled tensors have additive variances. Let $V_{tj}$ denote the population variance of the coordinate products in tensor $j$ at time $t$, with divisor $N_j$. Then

$$
\sum_t\mathbb E[(\widehat G_t-G_t)^2]=\sum_{j:k_j\ne N_j}\frac{N_j^2(N_j-k_j)}{k_j(N_j-1)}\sum_t V_{tj}.
$$

[ResNet reference moments](resnet-moments.csv) give the sums of these variances over all 10,000 steps for two dense width-64 runs, seeds 1 and 2. Each seed has 62 tensor rows, with quotas `k1`, `k32`, `k64` for the three Xraw budgets, plus an `all` row for global uniform sampling. Use either the tensor rows or the global row, never both. `signal2` on the global row is the sum of squared dense meta-gradients.

Sum numerator and denominator across seeds, divide, then take the square root. Reusing the sample over time does not change this expectation on a fixed path, although it can correlate errors across steps.

## Learning-rate comparisons

[Epoch data](../resnet-xraw-epochs.csv) · [Learning rates](../figures/resnet-rates.pdf) · [Loss and storage](../figures/fixed-panel.pdf) · [Seed plots at √n](../figures/xraw-1sqrt.pdf) and [32√n](../figures/xraw-32sqrt.pdf)

The rate gap is the median of $|\alpha_{\mathrm{sample}}/\alpha_{\mathrm{full}}-1|$ at matched seed and epoch, excluding initialization. All four comparisons use 20 epoch ends on each of seeds 1 and 2. The NRMSE column integrates over draws on the separate dense reference paths above. It is not a comparison of gradients from differently trained models.

| Sample | Coordinates | Reference NRMSE | Median rate gap | Mean final test CE |
|:--|--:|--:|--:|--:|
| Full | 11,173,962 | 0 | 0 | 0.9010 |
| Uniform, 1.595√n | 5,333 | 19.51 | 280.96% | 0.8420 |
| Xraw, √n | 3,343 | 13.17 | 176.63% | 0.8802 |
| Xraw, 32√n | 106,968 | 2.28 | 18.18% | 0.9153 |
| Xraw, 64√n | 213,936 | 1.58 | 9.86% | 0.9200 |

At 32√n, mean squared deviation from the full schedule fell by a factor of 45 relative to √n, yet test loss rose on both seeds. The sweep also attempted 128√n. One of those runs stopped before epoch 8, so there is no complete pair at that budget.

## Storage and training protocol

[Paired endpoints](../paired-endpoints.csv) · [Dense optimizer](https://github.com/jasperjonkhans/MetaOptimize/tree/5e8c69304c979263d5e6daf223ad82c784ee7c2c) · [Fixed uniform implementation](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py)

The CIFAR-10 experiment uses the scalar, Hessian-free Lion + Lion variant of [Sharifnassab, Salehkaleybar and Sutton (ICML 2025, §7.1)](https://proceedings.mlr.press/v267/sharifnassab25a.html). I initialized the adaptive rate at $10^{-4}$ rather than the $10^{-6}$ in their Table 2. The runs used 20 epochs, batches of 100, no augmentation, FP32, meta-step size 0.001, weight decay 0.1, discount 1 and one meta-update per step.

The fixed baseline used a learning rate of 0.0001. Evaluation used the 10,000 CIFAR-10 test images, with no checkpoint selection. The reported losses are arithmetic means of final cross-entropies. Seeds 1, 2 and 3 form the original comparison; seeds 4 and 5 extend it.

State counts exclude model weights, activations, gradients and base Lion momentum. `stock_full` allocates an FP32 trace, an unused full-size second-moment buffer and three FP32 scalars: $8n+12$ bytes. `sqrt_anchor` stores one FP32 trace entry and an int64 index per sampled weight plus two FP32 scalars: $12k+8$ bytes. Here $k=\lceil254\sqrt{n/25348}\rceil$. At $n=11{,}173{,}962$, the implementations use 89,391,708 and 64,004 bytes respectively. Removing the unused buffer would also reduce the dense baseline. The trace alone falls from $n$ entries to $k$.

The same table includes earlier teacher-student and CIFAR CNN trials. Their geometric mean sampled/full loss ratios were 0.882 and 1.006. The [teacher-student Xraw observations](../teacher-xraw.csv) measured a fixed path and never controlled training.

## Testing a square-root rule

[Controlled experiment](controlled.csv.gz) · [Moments](controlled-moments.csv) · [Scaling figure](../figures/root-law.pdf) · [Frozen predictions](panel-forecasts.csv) · [All held-out comparisons](../figures/transfer.pdf)

For fixed positive tolerance, write $K=nq$. If $K$ remains bounded, the uniform minimum grows linearly. If $K$ grows without bound but $K/n$ tends to zero, the minimum is asymptotic to $n/(K\varepsilon^2)$. When $K$ is proportional to $n$, a constant budget suffices. Together these give $k_{\min}=\Theta(\min(n,1/q))$ for nonzero signal. For $n_{\mathrm{eff}}\asymp n^a$ and $r\asymp n^{-b}$, the budget exponent is $\min(1,1-a+2b)$.

In one-step SGD on linear regression with $n=d^2$ coefficients, training and validation share an active coordinate, a row or the entire matrix. The uniform sampler does not see this choice. Each of eight seeds per size supplies 128 pairs.

`K_global` is the ratio of summed signal energy to summed coordinate energy. Use $q=K_{\mathrm{global}}/n$ for the analytical minimum. `expected_r_at_0.50` is a grid crossing, not the exact integer minimum. The row case needed at most 5.969√n analytically on the tested sizes. The realized samples did not pass the held-out exponent test below.

For each candidate power 0, ¼, ½, ¾ and 1, I fitted the coefficient by least squares in log space and froze predictions before measuring the held-out models. For ResNet-18 I used widths 6, 10, 14, 20, 26, 36 and 48 to fit, reserving 56, 72 and 88. For each of five PPO tasks I used the three smallest actors to predict the two largest. The [returns](actor-returns.csv) belong to the dense policies, not the sampled observers.

A rule had to minimize RMS log error and come within a factor of 1.25 of every held-out minimum. The same rule had to pass with each minimum replaced by the preceding tested budget. NRMSE 0.50 was the primary target. On ResNet-18 no power passed there. At 0.25 the winning power was ¾, and at 1.00 it was ½. `results.py` independently reconstructs the calibration fits and checks the frozen predictions before scoring them.

## Further measurements with fresh draws

[Dense moments](dense.csv) · [Uniform forecasts](uniform-forecasts.csv) · [Precision](../figures/precision.pdf) · [Applied learning rates](../figures/schedules.pdf) · [Paired outcomes](../figures/paired-effects.pdf)

The seven-width study used a Fashion-MNIST MLP, a CIFAR-10 WRN-16 and separate Walker Walk actor and critic networks. This is distinct from the fixed ResNet-18 experiment. For each network, width and seed, `dense.csv` records $P=\sum_t G_t^2$, $B=\sum_t B_t$, $D=\sum_t L_t^2$ and $A=\sum_t s_t B_t$, where $s_t$ counts nonzero products. Sum each column across seeds before computing $q=P/(nB)$. Its three factors $A/(nB)$, $D/A$ and $P/D$ measure active share, magnitude uniformity and sign agreement by magnitude. The forecasts predict error at √n on the seventh width, not the budget.

In [paired.csv](paired.csv), each sampled run uses a fresh uniform draw at every step. The realized NRMSE is the square root of summed `error2` divided by summed `signal2` on that run's own path, pooling over seeds 11, 22, 33 and 44. `score` is test accuracy as a fraction or deterministic return over five Walker evaluation episodes. Both Walker rates changed together and share the same return. The [rate arrays](rates.npz) have keys `{series}_{variant}`, for example `critic_sqrt1`. Rows follow `seeds`. Columns are 12,000, 15,000 or 20,000 consecutive pre-update rates. The median relative rate gap uses all matched updates, not epoch means.
