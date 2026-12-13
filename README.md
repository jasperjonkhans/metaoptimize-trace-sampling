# Square-root sampling for adaptive learning rates

Jasper Jonkhans · Research exposé · Paper in progress

[Paper (PDF, 5 pages)](paper.pdf) · [Paired training results](#4-when-the-sample-controls-learning) · [Data and reproduction](#data-and-reproduction)

**Abstract.** I trained a CIFAR-10 ResNet-18 with **3,343 sensitivity traces for 11,173,962 parameters**. This is exactly $\lceil\sqrt n\rceil$, or 0.030% of the coordinates. The sample controlled the learning rate for all 10,000 updates. Final test loss was lower than with the full trace on both paired seeds. In a separate four-seed WRN-16 experiment, I kept the traces dense and sampled 1,901 terms per update. Mean test accuracy fell by 0.35 percentage points despite a large change in the learning-rate schedule.

Can a square-root rule also predict the sample size needed to estimate the meta-gradient accurately? On Cheetah Run, a rule fitted to three small actors predicted the required budget at two unseen widths to within a factor of 1.11. The other four control tasks failed the same test.

## 1. Training with a fixed set of traces

[MetaOptimize](https://proceedings.mlr.press/v267/sharifnassab25a.html) can adapt a single learning rate by tracking how each weight responds to its logarithm. The controller needs one number: the inner product of that sensitivity trace $h_t$ and the current training gradient $g_t$.

I use a stratified estimator, *Xraw*. Each parameter tensor receives a quota $k_j$ based on its size and first gradient. I draw $k_j$ of its $n_j$ coordinates uniformly without replacement, store their indices and update only those traces. The same coordinates stay in the panel throughout training.

$$
G_t=\sum_{i=1}^{n}h_{ti}g_{ti},\qquad
\widehat G_t=\sum_j\frac{n_j}{k_j}\sum_{i\in S_j}h_{ti}g_{ti},\qquad
\sum_j k_j=\lceil C\sqrt n\rceil.
$$

The raw estimate drives Meta-Lion. At fixed $C$, the stored traces and indices take $O(\sqrt n)$ space. All weights still learn. Backpropagation and base Lion momentum remain dense.

![ResNet-18 learning rates diverge most at the smaller budget, yet its two final test losses are lower. Extra state ranges from 39.2 KiB to 85.3 MiB.](figures/fixed-panel.png)

*Figure 1. CIFAR-10 ResNet-18, seeds 1 and 2.* Thin curves show individual seeds; heavy curves show their mean. Open and filled circles identify the seeds on the right. Horizontal marks show mean loss. [Vector figure](figures/fixed-panel.pdf) · [Epoch measurements](resnet-xraw-epochs.csv)

| Controller | Stored traces | Extra optimizer state | Test CE, seed 1 | Test CE, seed 2 | Schedule MSE vs. Full |
|:--|--:|--:|--:|--:|--:|
| Full trace | 11,173,962 | 89,391,708 B | 0.8860 | 0.9161 | 0 |
| Xraw, √n | 3,343 | 40,124 B | 0.8815 | 0.8788 | 4.40 × 10⁻¹⁰ |
| Xraw, 32√n | 106,968 | 1,283,624 B | 0.9190 | 0.9116 | 9.73 × 10⁻¹² |
| Fixed-rate Lion | 0 | 0 B | 0.7786 | 0.7650 | n/a |

Increasing the sample cut the mean squared deviation from the full learning-rate schedule by a factor of 45, yet raised test loss on both seeds. Fixed-rate Lion had the lowest loss. State counts refer to persistent optimizer tensors beyond base Lion in these implementations, including indices, not total GPU memory. The schedule comparison uses 20 matched epoch ends per seed. The wider sweep included 64√n and 128√n; one 128√n fit did not finish.

Per-seed training loss, test loss and learning rates: [Xraw at √n](figures/xraw-1sqrt.pdf) · [Xraw at 32√n](figures/xraw-32sqrt.pdf)

## 2. Predicting a budget at unseen widths

Here the full optimizer controls training. Sampled panels observe the same gradients without changing the model. I measured the normalized RMS error (NRMSE) of the signed sum, averaging squared errors over three fixed panels per seed. The target budget is the smallest **tested** value that meets the threshold on all three seeds. Predicting zero throughout scores 1.

I fitted five powers, $k=cn^p$ with $p\in\lbrace 0,1/4,1/2,3/4,1\rbrace$, then froze their predictions before training wider models. To win, a rule had to minimize RMS log error and come within a factor of 1.25 at every held-out width. It also had to win when the preceding grid points replaced the measured minima.

![The Cheetah square-root forecast tracks both held-out widths. Other tasks range from a 2.67-fold overprediction to a 4.57-fold underprediction.](figures/transfer.png)

*Figure 2. Xraw budget forecasts.* Each row on the right shows observed divided by predicted budgets. Filled points mark the largest held-out widths. The shaded interval is 0.8 to 1.25. Actor rows use NRMSE ≤ 0.50; ResNet labels give the threshold. [Vector figure](figures/transfer.pdf) · [Frozen predictions](data/panel-forecasts.csv)

On **Cheetah Run**, the fit $22.35\sqrt n$ predicted 5,995 and 11,720 coordinates. The first passing budgets were 6,650 and 12,649. Cheetah was the only one of five PPO tasks to pass the primary exponent test.

A fixed budget can still cover many tasks even if it does not predict the minimum. At 32√n, Xraw reached NRMSE ≤ 0.50 on **22 of 25** actor and width combinations, compared with 8 of 25 for global uniform sampling. All three Xraw misses were Walker actors. At √n neither estimator met the target in any of the 25 cases.

Stratification reduced the smallest passing budget in all 25 comparisons. The median ratio of uniform to Xraw budgets was 6.18. These are estimation tests, not returns from sampled policies.

For CIFAR-10 ResNet-18, the square-root rule underestimated the required budget at all three held-out widths at the primary threshold of 0.50. It won at the looser threshold of 1.00. At 0.25, the winning power was ¾.

## 3. When square-root scaling follows from the data

For a fixed trajectory, write $x_{ti}=h_{ti}g_{ti}$. The quantity $q$ measures how much of the coordinate energy survives summation. With nonzero signal energy and global uniform sampling without replacement, the relative mean squared error is exactly:

$$
q=\frac{\sum_t G_t^2}{n\sum_{t,i}x_{ti}^2},\qquad
\varepsilon^2(k)=\frac{n-k}{k(n-1)}\frac{1-q}{q}.
$$

For fixed positive error tolerance, $q=\Theta(n^{-1/2})$ implies $k_{\min}=\Theta(\sqrt n)$. One example has $n=d^2$ weights and $d$ equal, same-sign contributions per step. Then $q=1/d$ and the exact minimum is $\lceil n/[1+\varepsilon^2(d+1)]\rceil$. Concentration of magnitudes or cancellation between signs can make the same number of active weights much harder to sample.

![Uniform sampling error across seven widths. Support and magnitude dominate the Fashion result; cancellation dominates the CIFAR and Walker actor slopes.](figures/precision.png)

*Figure 3. Uniform estimation on 84 dense training runs.* Open symbols mark the seventh, held-out size. The bars decompose the fitted decay of q over the first six sizes. The dashed line marks the square-root regime. [Vector figure](figures/precision.pdf) · [Per-seed moments](data/dense.csv)

At the largest widths, achieving ε ≤ 0.50 required 96.76% of the Fashion-MNIST MLP, 46.08% of the CIFAR-10 WRN-16, 74.49% of the Walker actor and 20.90% of the critic. The uniform formula does not describe stratified Xraw. Nor does an error target specify which schedules learn well.

## 4. When the sample controls learning

I paired 24 new training runs with 12 existing Full references. This time I drew a **fresh uniform sample before every update** and used its estimate for both the Meta-Lion direction and momentum. I retained all traces so a newly sampled coordinate had its complete history. This isolates the effect of noisy feedback; it does not save trace memory.

![In four paired seeds, fresh sampling weakens the drop in both classifier rates and the rise in the Walker actor rate. Critic rates stay closer together.](figures/schedules.png)

*Figure 4. Applied learning rates relative to initialization.* Thin curves show seeds 11, 22, 33 and 44. Heavy curves are their means. All 804,000 pre-update rates enter the plots without temporal smoothing. [Vector figure](figures/schedules.pdf) · [Rate arrays](data/rates.npz)

Meta-Lion uses the sign of a mixture of the current estimate and momentum. On CIFAR-10, the excess of downward over upward rate changes was 36.64% of all observed transitions for Full and just 0.75% for √n. The sampled rate stayed near its starting value. With **1,901 of 3,611,539 terms per update**, mean test accuracy finished 0.35 percentage points below Full.

| Mean final performance, four paired seeds | Full | √n | 32√n |
|:--|--:|--:|--:|
| Fashion-MNIST, test accuracy | 88.66% | 84.42% | 86.40% |
| CIFAR-10 WRN-16, test accuracy | 87.04% | 86.69% | 86.26% |
| Walker Walk, deterministic return | 161.97 | 205.07 | 171.32 |

![Paired differences against Full. At the square-root budget all four Walker returns improve and all four Fashion accuracies decline. CIFAR differences are less than one percentage point.](figures/paired-effects.png)

*Figure 5. Sampled minus Full.* Each line joins comparisons using the same reference seed. Diamonds show means. Walker uses five deterministic evaluation episodes per seed. [Vector figure](figures/paired-effects.pdf) · [Paired measurements](data/paired.csv)

At √n, mean Walker return rose by 26.6%, with gains in all four pairs. Fashion-MNIST accuracy fell in every pair. Both Walker learning rates changed together, so the gain cannot be attributed to the actor alone. Increasing the budget brought the mean last rate closer to Full in all four networks, but improved the mean task score only on Fashion-MNIST.

The evidence supports square-root sampling as a practical budget for specific learning problems. It does not establish a universal exponent for accurate meta-gradients. The next comparison needs a fixed-rate control and a validation-loss margin set before evaluating new widths. Four seeds at one width per task cannot establish equivalence.

## Data and reproduction

The [paper](paper.pdf) gives the estimator, training protocols, exact error inversion and held-out comparisons. The [data directory](data/) contains the numerical inputs to the figures. Training code and checkpoints are not required to reproduce the plots.

- Run `python results.py` to reconstruct the common budgets, check frozen predictions against calibration-only fits and compute paired outcomes. Run `python figures.py` for the five paper figures and `python plot_xraw.py` for the two per-seed supplements. Both write vector PDFs and GitHub PNGs. Tested with Python 3.12, NumPy 2.4.6 and Matplotlib 3.11.2. The plots use Liberation Sans and STIX math.
- Run `latexmk -xelatex paper.tex` with STIX Two Text and STIX Two Math installed to build the [paper source](paper.tex).
- [Earlier paired endpoints](paired-endpoints.csv) include a fixed uniform rule with a different coefficient (about 1.60√n). Its geometric mean sampled/full loss ratios were 0.882 for teacher-student regression, 1.006 for a CIFAR CNN and 0.926 for ResNet-18. [Teacher-student Xraw observations](teacher-xraw.csv) measure error on a fixed path. Neither dataset is pooled with the new training runs.
- [MetaOptimize, ICML 2025](https://proceedings.mlr.press/v267/sharifnassab25a.html) · [Dense optimizer revision](https://github.com/jasperjonkhans/MetaOptimize/tree/5e8c69304c979263d5e6daf223ad82c784ee7c2c) · [Fixed uniform implementation](https://github.com/jasperjonkhans/MetaOptimize/blob/cfc83d3cc4b4e65a79e30c98bc8e08f678786424/meta_optimize/trace_sampling.py)
