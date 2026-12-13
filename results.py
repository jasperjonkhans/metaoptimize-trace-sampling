"""Recompute the contrasts and holdout tests in the research note from released data."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
NETWORKS = ('fashion', 'cifar', 'actor', 'critic')
VARIANTS = ('full', 'sqrt1', 'sqrt32')
POWERS = ('constant', 'quarter', 'sqrt', 'three_quarters', 'linear')


def read(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as stream:
        return list(csv.DictReader(stream))


def resnet():
    epochs = read(ROOT / 'resnet-xraw-epochs.csv')
    endpoints = read(ROOT / 'paired-endpoints.csv')
    curves = {}
    for variant, arm in zip(VARIANTS, ('stock_full', 'xraw1', 'xraw32'), strict=True):
        rows = sorted((r for r in epochs if r['arm'] == arm),
                      key=lambda r: (int(r['seed']), int(r['epoch'])))
        assert [(int(r['seed']), int(r['epoch'])) for r in rows] == [(s, i) for s in (1, 2) for i in range(21)]
        panel = sorted((r for r in endpoints if r['benchmark'] == 'cifar10-resnet18'
                        and r['arm'] == arm and r['seed'] in ('1', '2')), key=lambda r: r['seed'])
        state, = {int(r['extra_optimizer_tensor_bytes']) for r in panel}
        loss = np.array([float(r['test_ce']) for r in rows if r['epoch'] == '20'])
        np.testing.assert_allclose(loss, [float(r['final_test_loss']) for r in panel])
        rates = np.array([float(r['learning_rate']) for r in rows]).reshape(2, 21)
        curves[variant] = rates, state, loss
    return curves


def panels():
    """Use a common budget across seeds, without smoothing non-monotone errors."""
    grids = defaultdict(lambda: defaultdict(dict))
    for study in ('actors', 'resnet', 'controlled'):
        for r in read(DATA / f'{study}.csv.gz'):
            key = r.get('task', study), r['method'], int(r['n'])
            grids[key][int(r['budget'])][int(r['seed'])] = float(r['nrmse'])
    minima = defaultdict(dict)
    successes = defaultdict(int)
    for (task, method, n), grid in grids.items():
        seeds = set(range(101, 109)) if task == 'controlled' else {11, 22, 33}
        assert all(set(values) == seeds for values in grid.values())
        worst = {k: max(grid[k].values()) for k in sorted(grid)}
        assert worst[n] < 1e-10
        for eps in (.25, .5, 1.):
            k = next(k for k in worst if worst[k] <= eps)
            previous = max((j for j in worst if j < k), default=0)
            minima[task, method, eps][n] = k, previous
        if task not in ('resnet', 'controlled'):
            for c in (1, 32):
                successes[method, c] += int(worst[int(np.ceil(c * np.sqrt(n)))] <= .5)

    frozen = defaultdict(dict)
    for r in read(DATA / 'panel-forecasts.csv'):
        key = r['task'], r['method'], float(r['epsilon'])
        frozen[key][int(r['n'])] = [float(r[p]) for p in POWERS]
    assert frozen.keys() == minima.keys()
    results = {}
    for key, sizes in minima.items():
        n = np.array(sorted(sizes))
        k, previous = np.array([sizes[i] for i in n]).T
        fit = len(n) - len(frozen[key])
        assert list(n[fit:]) == sorted(frozen[key])
        basis = n[:, None] ** np.arange(0., 1.01, .25)
        c = np.exp(np.log(k[:fit, None] / basis[:fit]).mean(axis=0))
        pred = np.array([frozen[key][i] for i in n[fit:]])
        np.testing.assert_allclose(c * basis[fit:], pred, rtol=1e-12)

        def winner(target):
            if np.any(target == 0):
                return None
            err = np.log(target[:, None] / pred)
            rms = np.sqrt(np.mean(err ** 2, axis=0))
            first, second = np.argsort(rms)[:2]
            if rms[second] - rms[first] > 1e-10 and np.max(np.abs(err[:, first])) <= np.log(1.25):
                return POWERS[first]

        best = winner(k[fit:])
        robust = best if best == winner(previous[fit:]) else None
        results[key] = dict(n=n, k=k, fit=fit, c=c[2], ratio=k[fit:] / pred[:, 2], winner=robust)
    assert [successes[m, c] for m in ('xraw', 'global_uniform') for c in (1, 32)] == [0, 22, 0, 8]
    return results


def dense():
    """Sum signal and energy across seeds before taking ratios."""
    totals = defaultdict(lambda: np.zeros(4))
    rows = read(DATA / 'dense.csv')
    assert len({(r['series'], r['seed'], r['n']) for r in rows}) == len(rows) == 112
    for r in rows:
        totals[r['series'], int(r['n'])] += [float(r[f]) for f in ('P', 'B', 'D', 'A')]
    result = {}
    for r in read(DATA / 'uniform-forecasts.csv'):
        name = r['series']
        n = np.array(sorted(m for s, m in totals if s == name))
        assert len(n) == 7 and n[-1] == int(r['n_test'])
        p, b, d, a = np.array([totals[name, i] for i in n]).T
        factors = np.stack([a / (n * b), d / a, p / d], axis=1)
        q = p / (n * b)
        np.testing.assert_allclose(q, factors.prod(axis=1))
        slopes = -np.polyfit(np.log(n[:-1]), np.log(factors[:-1]), 1)[0]
        k = np.ceil(np.sqrt(n))
        error = np.sqrt((n - k) / (k * (n - 1)) * (1 / q - 1))
        fit = np.polyfit(np.log(n[:-1]), np.log(error[:-1]), 1)
        forecast = float(r['prediction'])
        np.testing.assert_allclose(np.exp(np.polyval(fit, np.log(n[-1]))), forecast)
        required = np.maximum(1, np.ceil(n * (1 - q) / (1 - q + (n - 1) * q * .5**2)))
        larger = np.minimum(n, np.ceil(32 * np.sqrt(n)))
        error32 = np.sqrt((n - larger) / (larger * (n - 1)) * (1 / q - 1))
        result[name] = dict(n=n, error=error, error32=error32, slopes=slopes, forecast=forecast, fraction=required / n)
    return result


def live():
    rows = read(DATA / 'paired.csv')
    assert len(rows) == 48
    groups = {}
    with np.load(DATA / 'rates.npz') as rates:
        for name in NETWORKS:
            for arm, c in zip(VARIANTS, (None, 1, 32), strict=True):
                run = sorted((r for r in rows if (r['series'], r['variant']) == (name, arm)),
                             key=lambda r: int(r['seed']))
                np.testing.assert_array_equal([int(r['seed']) for r in run], rates['seeds'])
                n, = {int(r['n']) for r in run}
                k, = {int(r['k']) for r in run}
                assert k == (n if c is None else int(np.ceil(c * np.sqrt(n))))
                lr = rates[f'{name}_{arm}']
                assert all(int(r['steps']) == lr.shape[1] for r in run)
                np.testing.assert_array_equal(lr[:, -1], [float(r['lr_last']) for r in run])
                err, signal = np.sum([[float(r['error2']), float(r['signal2'])] for r in run], axis=0)
                score = np.array([float(r['score']) for r in run])
                groups[name, arm] = dict(lr=lr, score=score, k=k, epsilon=np.sqrt(err / signal))
    for arm in VARIANTS:
        np.testing.assert_array_equal(groups['actor', arm]['score'], groups['critic', arm]['score'])
    return groups


if __name__ == '__main__':
    fixed = resnet()
    for arm, (lr, state, loss) in fixed.items():
        mse = np.mean((lr[:, 1:] - fixed['full'][0][:, 1:]) ** 2)
        print(f'ResNet {arm:6}: {state:8} B, mean CE {loss.mean():.5f}, LR-MSE {mse:.4g}')
    transfer = panels()
    for (task, method, eps), r in sorted(transfer.items()):
        if (method == 'xraw' and (eps == .5 or task == 'resnet')) or (method == 'row' and eps == .5):
            print(f'{task} ({eps:.2f}): c={r["c"]:.3f}, observed/predicted {r["ratio"].round(3)}, winner {r["winner"]}')
    ratios = [transfer[t, 'global_uniform', e]['k'] / v['k'] for (t, m, e), v in transfer.items()
              if m == 'xraw' and t != 'resnet' and e == .5]
    print(f'Actor budgets: median uniform/Xraw {np.median(ratios):.2f} across {np.size(ratios)} comparisons')
    for name, r in dense().items():
        print(f'{name:7} beta={sum(r["slopes"]):.3f}, forecast={r["forecast"]:.2f}, '
              f'held-out errors {r["error"][-1]:.2f}, {r["error32"][-1]:.2f}, k/n={r["fraction"][-1]:.2%}')
    for (name, arm), r in live().items():
        imbalance = -np.sign(np.diff(r['lr'], axis=1)).mean()
        print(f'{name:7} {arm:6} score={r["score"].mean():.6f}, down-up={imbalance:+.2%}, '
              f'realized error={r["epsilon"]:.2f}')
