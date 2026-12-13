# Measurements for the paper

The unit of replication is one training seed. Grid points, panel draws, episodes, optimizer updates and the two networks in one PPO agent are not additional seeds. All exported tables use numeric measurements and study labels. The scripts rebuild the analysis, not the training runs.

## Fixed panels and held-out predictions (Figures 1 and 2)

[ResNet epochs](../resnet-xraw-epochs.csv) and [paired endpoints](../paired-endpoints.csv) contain the fixed-panel experiments. Figure 1 matches `xraw1` and `xraw32` to `stock_full` on seeds 1 and 2. Epoch 0 is initialization and is excluded from schedule MSE. `sqrt_anchor` is the earlier uniform rule with coefficient 254/√(25,348), not Xraw. The [six-seed teacher-student observations](../teacher-xraw.csv) never controlled training. For 1,120,260 parameters, moving from √n to 32√n reduced median normalized error from 3.37 to 0.51 and raised median sign agreement from 61.0% to 81.6%, excluding zero reference signs.

[actors.csv.gz](actors.csv.gz) and [resnet.csv.gz](resnet.csv.gz) give per-seed errors for each coordinate budget on dense trajectories. `nrmse` is the square root of the mean squared-error sum over three fixed panels divided by the dense signal sum of squares. For each width, first take the worst seed at each common budget, then take the smallest passing budget. Do not average the individual minima. [actor-returns.csv](actor-returns.csv) records the dense policies' mean returns over five deterministic episodes. This is a separate PPO protocol from Figures 3 to 5.

[panel-forecasts.csv](panel-forecasts.csv) contains unrounded predictions frozen before evaluating the held-out widths. The columns `constant`, `quarter`, `sqrt`, `three_quarters` and `linear` correspond to powers 0, 0.25, 0.5, 0.75 and 1. The target is 0.50; 0.25 and 1.00 are secondary. `results.py` independently refits each power on the calibration widths and checks the predictions before scoring them.

[controlled.csv.gz](controlled.csv.gz) and [controlled-moments.csv](controlled-moments.csv) cover the synthetic one-step SGD check in Appendix A, with eight panel draws. `coordinate`, `row` and `dense` activate one, √n and n coordinates respectively. `K_global` equals nq. The expected-error minimum at 0.50 integrates over uniform sampling; the passing grid budget uses realized panels.

## Uniform sampling on dense trajectories (Figure 3)

[dense.csv](dense.csv) contains one row per network, width and seed, with the four full-run sums in equations (3) and (4). For coordinate products x, let G be their signed sum, L the sum of absolute values, m the nonzero count and Bₜ the sum of squares at step t. The columns are P = Σ G², B = Σ Bₜ, D = Σ L² and A = Σ m Bₜ. Add each column across seeds before computing ratios. [uniform-forecasts.csv](uniform-forecasts.csv) gives the frozen predictions of relative RMS error at ⌈√n⌉ on the seventh width. These predict an error, not a budget.

## Fresh sampling during training (Figures 4 and 5)

[paired.csv](paired.csv) records `full`, `sqrt1` and `sqrt32` for each of four seeds. For each network and budget, the realized relative RMS error is √(Σ error2 / Σ signal2), using the dense sum on that variant's own path. `score` is test accuracy as a fraction for classifiers or deterministic return for Walker. The actor and critic share a return. Subtract the matching Full score before summarizing changes; multiply accuracy differences by 100 for percentage points.

[rates.npz](rates.npz) contains `seeds` and twelve arrays keyed by `{series}_{variant}`, for example `cifar_sqrt1`. Rows follow `seeds`; columns are consecutive **pre-update** learning rates, not epoch means. Each row has 12,000, 15,000 or 20,000 entries. The direction statistic in Section 4 is (downward transitions minus upward transitions) divided by all recorded transitions. The rate after the last update is not observed.
