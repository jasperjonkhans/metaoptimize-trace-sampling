"""Render the exposé and supplementary figures from the released measurements."""

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from results import DATA, ROOT, NETWORKS, VARIANTS, controlled, dense, live, panels, read, resnet

BG, INK = '#0d1117', '#f0f6fc'
BLUE, RUST, GREEN = '#66baff', '#ffb56b', '#64d8bc'
MUTED, RULE, SOFT = '#b7c3d0', '#8696a9', '#303b49'
COLORS = dict(zip(VARIANTS, (INK, BLUE, RUST), strict=True))
LABELS = {'full': 'Full', 'sqrt1': r'$\sqrt{n}$', 'sqrt32': r'$32\sqrt{n}$'}
TITLES = ('Fashion-MNIST', 'CIFAR-10', 'Walker actor', 'Walker critic')
WIDTH = 6.35
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
    'font.size': 8.5, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .55,
    'axes.edgecolor': RULE, 'text.color': INK, 'axes.labelcolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2.3, 'ytick.major.pad': 2.3,
    'xtick.major.width': .5, 'ytick.major.width': .5, 'axes.labelpad': 3,
    'legend.frameon': False, 'legend.fontsize': 7.6, 'lines.solid_capstyle': 'round',
    'axes.axisbelow': True, 'figure.facecolor': BG, 'savefig.facecolor': BG, 'axes.facecolor': BG,
    'grid.color': SOFT, 'grid.linewidth': .48, 'legend.labelcolor': INK,
})


def save(fig, name):
    base = ROOT / 'figures' / name
    base.parent.mkdir(exist_ok=True)
    fig.savefig(base.with_suffix('.pdf'), metadata={'CreationDate': None})
    fig.savefig(base.with_suffix('.png'), dpi=340)
    plt.close(fig)


def title(ax, letter, text):
    ax.set_title(f'({letter})  {text}', loc='left', fontsize=9, weight='bold', pad=6)


def rates(ax, x, paths, arm, marks=False):
    color = COLORS[arm]
    for y in paths:
        ax.plot(x, y, color=color, alpha=.43, lw=.52)
    line, = ax.plot(x, paths.mean(axis=0), lw=1.35, color=color,
                    ls='-' if arm != 'sqrt32' else (0, (3.4, 1.4)),
                    marker='o' if marks else None, ms=2.9, markevery=5, label=LABELS[arm])
    return line


def uniform_error(rows, end, name):
    models = sorted({(int(r['width']), int(r['n'])) for r in rows})
    fig, grid = plt.subplots(2, 5, figsize=(WIDTH, 3.52), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.144, top=.781, wspace=.27, hspace=.66)
    for ax, (width, n) in zip(grid.flat, models, strict=True):
        part = [r for r in rows if int(r['n']) == n]
        ax.set_title(f'Width {width}', loc='left', fontsize=8.4, weight='bold', pad=13)
        ax.text(0, 1.053, f'n = {n:,}', transform=ax.transAxes, fontsize=7.1, color=MUTED)
        ax.grid(axis='y')
        ax.spines[['left', 'bottom']].set_visible(False)
        ax.tick_params(length=0, labelsize=6.9, pad=3)
        ax.set_yticks(range(0, 126, 25))
        ax.set_ylim(-2, 140)
        ax.set_xticks([0, end / 2, end], ['0%', f'{end / 2:g}%', f'{end}%'])
        ax.set_xlim(-.025 * end, 1.035 * end)
        for p, label, style in [(.5, r'$\sqrt{n}$', (0, (1, 1.8))), (.75, r'$n^{3/4}$', (0, (4, 2)))]:
            position = 100 * n**(p - 1)
            if position <= end:
                ax.axvline(position, color=MUTED, lw=.66, ls=style, label=label)
        for seed, color in zip((11, 22, 33), (BLUE, RUST, GREEN), strict=True):
            curve = sorted((int(r['budget']), float(r['nrmse'])) for r in part if int(r['seed']) == seed)
            assert len(curve) == 128 and curve[-1][0] == n
            k, error = np.array(curve).T
            ax.plot(100 * k / n, error, lw=.85, marker='.', ms=1.8, mew=0, color=color, label=f'Seed {seed}')
    fig.text(.085, .95, 'CIFAR-10   /   Uniform sampling', fontsize=9.6, va='center', weight='bold')
    lines = grid[0, 0].lines
    fig.legend(handles=[*lines[-3:], *lines[:-3]], loc='center right', bbox_to_anchor=(.996, .95),
               ncols=5, handlelength=1.28, fontsize=7.6, handletextpad=.4, columnspacing=.94)
    fig.text(.012, .462, 'NRMSE', rotation=90, va='center', color=MUTED)
    fig.text(.535, .022, 'Share of weights sampled', ha='center', color=MUTED)
    save(fig, name)


def budget_shares(data):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.48), sharey=True)
    fig.subplots_adjust(left=.101, right=.916, bottom=.202, top=.762, wspace=.28)
    for ax, eps in zip(axes, (.5, .25), strict=True):
        ax.set_title(f'NRMSE ≤ {eps:.2f}', loc='left', fontsize=9.6, weight='bold', pad=7)
        ax.set(xscale='log', xlim=(8.8e4, 2.25e7), ylim=(0, 104))
        ax.set_xticks([1e5, 5e5, 2e6, 6e6, 21117282], ['100k', '500k', '2M', '6M', '21.1M'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(0, 101, 25), [f'{t}%' for t in range(0, 101, 25)])
        ax.grid(axis='y')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=5)
        for method, label, color, marker in [('xraw', 'Xraw', BLUE, 'o'), ('global_uniform', 'Uniform', RUST, 's')]:
            r = data['resnet', method, eps]
            share = 100 * r['k'] / r['n']
            ax.plot(r['n'], share, color=color, lw=1.5, marker=marker, ms=4.4, mew=.7, mec=BG, label=label)
            ax.annotate(f'{share[-1]:.1f}%', (r['n'][-1], share[-1]), xytext=(5, 0), textcoords='offset points',
                        va='center', color=color, weight='bold', fontsize=8.4)
    axes[0].set_ylabel('Share of weights sampled')
    fig.text(.103, .933, 'CIFAR-10   /   ResNet-18', fontsize=10, weight='bold', va='center')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center right', bbox_to_anchor=(.983, .933),
               ncols=2, handlelength=1.9, fontsize=8.7, handletextpad=.6, columnspacing=1.5)
    fig.text(.51, .028, 'Trainable weights  (log scale)', ha='center', color=MUTED)
    save(fig, 'budget-share')


def resnet_schedules():
    data = resnet()
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.37), sharey=True)
    fig.subplots_adjust(left=.095, right=.984, top=.695, bottom=.207, wspace=.16)
    epochs = np.arange(21)
    for ax, arm, name in zip(axes, ('uniform', 'sqrt1', 'sqrt32', 'sqrt64'),
                             ('Uniform', r'Xraw, $\sqrt{n}$', r'Xraw, $32\sqrt{n}$', r'Xraw, $64\sqrt{n}$'), strict=True):
        color = RUST if arm == 'uniform' else BLUE
        ax.set_title(name, loc='left', weight='bold', color=color, fontsize=9.2, pad=16)
        k = data[arm][3]
        ax.text(0, 1.075, f'{k:,} traces', transform=ax.transAxes, fontsize=7.8, color=MUTED)
        ax.set(yscale='log', xlim=(0, 20), ylim=(.032, 1.13), xticks=[0, 10, 20])
        ax.set_yticks([.05, .1, .2, .5, 1], ['0.05', '0.1', '0.2', '0.5', '1'])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y')
        ax.tick_params(axis='y', length=0, pad=5)
        ax.spines['left'].set_visible(False)
        for key, col in [(arm, color), ('full', INK)]:
            lr = data[key][0] / data[key][0][:, :1]
            ax.fill_between(epochs, lr.min(axis=0), lr.max(axis=0), color=col, alpha=.19, linewidth=0)
            ax.plot(epochs, lr.mean(axis=0), lw=1.45 if key == arm else 1.06, color=col,
                    ls='-' if key == arm else (0, (3, 1.9)))
    axes[0].set_ylabel(r'Learning rate  $\alpha_t\,/\,\alpha_0$')
    fig.text(.095, .944, 'CIFAR-10   /   ResNet-18', fontsize=10, weight='bold', va='center')
    fig.legend([axes[0].lines[1], axes[0].lines[0], axes[1].lines[0]], ['Full trace', 'Uniform', 'Xraw'],
               loc='center right', bbox_to_anchor=(.994, .944), ncols=3, handlelength=1.9,
               fontsize=8.5, handletextpad=.55, columnspacing=1.3)
    fig.text(.54, .024, 'Epoch', ha='center', color=MUTED)
    save(fig, 'resnet-rates')


def scaling(data):
    n, budgets = controlled()
    fig = plt.figure(figsize=(WIDTH, 2.51))
    a = fig.add_axes([.087, .199, .305, .65])
    b = fig.add_axes([.625, .199, .35, .65])
    a.set_title('Uniform sampling  /  Linear regression', fontsize=9.2, loc='left', weight='bold', pad=10)
    b.set_title('Xraw  /  Cheetah Run', fontsize=9.2, loc='left', weight='bold', pad=10)
    a.set(xscale='log', yscale='log', xlim=(215, 18700), ylim=(1.75, 23500),
          ylabel=r'Exact minimum $k_{\min}$', xlabel=r'Weights $n$')
    a.set_xticks([256, 1024, 4096, 16384], ['256', '1,024', '4,096', '16,384'])
    a.set_yticks([3, 30, 300, 3000], ['3', '30', '300', '3k'])
    a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_minor_locator(NullLocator())
    a.grid(axis='y')
    for pattern, label, col in [('coordinate', 'One weight', MUTED), ('row', 'One row', RUST), ('dense', 'All', GREEN)]:
        k = np.median(budgets[pattern], axis=1)
        a.plot(n, k, 'o-', color=col, ms=3.5, mew=.55, mec=BG, lw=1.26)
        a.annotate(label, (n[-1], k[-1]), xytext=(5, 0), textcoords='offset points', va='center', color=col, fontsize=8)
    cheetah(b, data['cheetah_run', 'xraw', .5])
    save(fig, 'root-law')


def fixed_panel():
    data = resnet()
    fig = plt.figure(figsize=(WIDTH, 2.13))
    a = fig.add_axes([.09, .215, .348, .657])
    b = fig.add_axes([.635, .215, .34, .657])
    title(a, 'a', 'Learning-rate schedules')
    title(b, 'b', 'Storage and final loss')
    a.set(yscale='log', xlim=(0, 20.25), ylim=(.032, 1.1), xticks=range(0, 21, 5),
          xlabel='Epoch', ylabel=r'Learning rate  ($\times\,10^{-4}$)')
    a.set_yticks([.05, .1, .2, .5, 1], ['0.05', '0.1', '0.2', '0.5', '1'])
    a.yaxis.set_minor_locator(NullLocator())
    b.set(xscale='log', xlim=(11, 280000), ylim=(.869, .936), yticks=[.87, .89, .91, .93],
          xlabel='Additional optimizer state (log scale)', ylabel='Test cross-entropy')
    b.set_xticks([data[v][1] / 1024 for v in ('sqrt1', 'sqrt32', 'full')], ['39.2 KiB', '1.22 MiB', '85.3 MiB'])
    b.xaxis.set_minor_locator(NullLocator())
    b.grid(axis='y', color=SOFT, lw=.37)
    for arm in VARIANTS:
        lr, state, loss, _ = data[arm]
        c = COLORS[arm]
        rates(a, np.arange(21), lr * 1e4, arm, marks=True)
        a.annotate(LABELS[arm], (20, lr[:, -1].mean() * 1e4), xytext=(5, 0),
                   textcoords='offset points', va='center', color=c, fontsize=9)
        x = state / 1024
        b.plot([x, x], loss, lw=.8, color=c)
        b.plot(x, loss[0], 'o', ms=3.5, mec=c, mfc=BG, mew=.9)
        b.plot(x, loss[1], 'o', ms=3.5, mec=c, mfc=c, mew=.7)
        for side in (-1, 1):
            b.annotate('', (x, np.mean(loss)), xytext=(side * 7.5, 0), textcoords='offset points',
                       arrowprops=dict(arrowstyle='-', color=c, lw=1.4, shrinkA=0, shrinkB=2.8))
        b.annotate(LABELS[arm], (x, max(loss)), xytext=(0, 6), ha='center',
                   textcoords='offset points', color=c, fontsize=9)
    save(fig, 'fixed-panel')


def cheetah(a, case):
    n, k, fit = case['n'], case['k'], case['fit']
    a.set(xscale='log', yscale='log', xlabel=r'Actor parameters $n$', ylabel=r'Minimum tested budget $k_\star$',
          xlim=(n[0] / 1.28, n[-1] * 1.28), ylim=(530, 18000))
    a.set_xticks([2000, 10000, 50000, 250000], ['2k', '10k', '50k', '250k'])
    a.set_yticks([1000, 2000, 4000, 8000, 16000], ['1k', '2k', '4k', '8k', '16k'])
    a.yaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_locator(NullLocator())
    a.plot(n, case['c'] * np.sqrt(n), lw=1.15, color=BLUE, label=rf'${case["c"]:.2f}\sqrt{{n}}$')
    a.plot(n[:fit], k[:fit], 'o', ms=5, mfc=BG, mec=INK, mew=1, label='Calibration')
    a.plot(n[fit:], k[fit:], 'o', ms=5.6, mfc=BLUE, mec=BG, mew=.65, label='Held out')
    a.legend(loc='lower right', handlelength=1.7, handletextpad=.45, borderaxespad=.2, labelspacing=.3)


def transfer(data):
    fig = plt.figure(figsize=(WIDTH, 2.52))
    a = fig.add_axes([.092, .19, .337, .696])
    b = fig.add_axes([.645, .19, .336, .696])
    title(a, 'a', 'Cheetah Run')
    title(b, 'b', 'Held-out widths')
    cheetah(a, data['cheetah_run', 'xraw', .5])
    b.set(xscale='log', xlim=(.32, 5.3), ylim=(-.55, 7.92), xlabel=r'Measured $k_\star$ / predicted $k_\star$')
    b.axvspan(.8, 1.25, color='#192e43', lw=0)
    b.axvline(1, color=BLUE, lw=.68, ls=(0, (2, 1.6)))
    b.axhline(2.65, color=SOFT, lw=.6)
    b.spines['left'].set_visible(False)
    b.set_xticks([.5, 1, 2, 4], ['0.5', '1', '2', '4'])
    b.xaxis.set_minor_locator(NullLocator())
    tasks = [('cartpole_swingup', 'Cartpole Swingup'), ('cartpole_swingup_sparse', 'Cartpole Sparse'),
             ('reacher_easy', 'Reacher Easy'), ('cheetah_run', 'Cheetah Run'), ('walker_walk', 'Walker Walk')]
    cases = [(task, .5, label) for task, label in tasks] + [
        ('resnet', eps, f'ResNet  {eps:.2f}') for eps in (.25, .50, 1.)]
    y = [7.4, 6.4, 5.4, 4.4, 3.4, 2, 1, 0]
    b.set_yticks(y, [label for _, _, label in cases])
    b.tick_params(axis='y', length=0, pad=5)
    for pos, (task, eps, _) in zip(y, cases, strict=True):
        ratios = data[task, 'xraw', eps]['ratio']
        yy = pos + np.linspace(.24, -.24, len(ratios))
        b.plot(ratios, yy, lw=.72, color=RULE)
        for i, (r, h) in enumerate(zip(ratios, yy, strict=True)):
            b.plot(r, h, 'o', ms=4.1, mew=.9, mec=BLUE, mfc=BLUE if i == len(yy) - 1 else BG)
    save(fig, 'transfer')


def precision():
    data = dense()
    fig = plt.figure(figsize=(WIDTH, 2.39))
    a = fig.add_axes([.084, .185, .318, .704])
    b = fig.add_axes([.636, .185, .348, .704])
    title(a, 'a', r'Uniform sampling at $\sqrt{n}$')
    title(b, 'b', r'Contributions to $\beta$')
    a.set(xscale='log', yscale='log', xlim=(315, 1.85e7), ylim=(1, 225),
          xlabel=r'Parameters $n$', ylabel=r'Relative RMS error $\varepsilon$')
    a.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6, 1e7]))
    a.set_yticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100'])
    a.yaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_locator(NullLocator())
    names = ('Fashion', 'CIFAR', 'Actor', 'Critic')
    for network, label, c, mk in zip(NETWORKS, names, (INK, BLUE, RUST, GREEN), 'os^D', strict=True):
        n, err = data[network]['n'], data[network]['error']
        a.plot(n, err, color=c, lw=1.05)
        a.plot(n[:-1], err[:-1], mk, ms=3.35, color=c, mew=.45)
        a.plot(n[-1], err[-1], mk, ms=4.3, mfc=BG, mec=c, mew=1)
        shift = (4, -7) if network == 'actor' else (4, 0)
        a.annotate(label, (n[-1], err[-1]), xytext=shift, textcoords='offset points',
                   va='center', color=c, annotation_clip=False, fontsize=7.6)
    b.set(xlim=(0, 1.32), ylim=(-.58, 4.26), xlabel=r'Decay exponent in $q\,\propto\,n^{-\beta}$')
    b.set_xticks([0, .25, .5, .75, 1, 1.25], ['0', '0.25', '0.5', '0.75', '1', '1.25'])
    b.set_yticks(range(3, -1, -1), names)
    b.tick_params(axis='y', length=0, pad=4)
    b.spines['left'].set_visible(False)
    left = np.zeros(4)
    for values, label, color in zip(np.array([data[s]['slopes'] for s in NETWORKS]).T,
                                    ('Support', 'Magnitude', 'Cancellation'),
                                    (GREEN, BLUE, RUST), strict=True):
        b.barh(range(3, -1, -1), values, left=left, height=.54, color=color,
               edgecolor=BG, linewidth=.5, label=label)
        left += values
    b.vlines(.5, -.57, 3.53, colors=BG, lw=1.5)
    b.vlines(.5, -.57, 3.53, colors=INK, linestyles=(0, (2, 1.5)), lw=.7)
    b.legend(loc='upper right', ncol=3, borderaxespad=0, borderpad=0, columnspacing=.92,
             fontsize=7.05, handlelength=.85, handletextpad=.35)
    save(fig, 'precision')


def schedules(data):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.96))
    fig.subplots_adjust(left=.077, right=.987, top=.725, bottom=.242, wspace=.34)
    for ax, name, label, letter in zip(axes, NETWORKS, TITLES, 'abcd', strict=True):
        title(ax, letter, label)
        ax.axhline(1, color=RULE, ls=(0, (2, 2)), lw=.55)
        lines = []
        for arm in VARIANTS:
            lr = data[name, arm]['lr']
            x = np.arange(1, lr.shape[1] + 1) / 1000
            lines.append(rates(ax, x, lr / lr[:, :1], arm))
        ax.set(xlim=(0, x[-1]), xticks=np.linspace(0, x[-1], 4 if x[-1] < 20 else 5))
        ax.set_ylim(*{'fashion': (.1, 1.22), 'cifar': (.31, 1.26), 'actor': (.78, 2.08), 'critic': (.6, 1.23)}[name])
        ax.set_yticks({'fashion': [.2, .6, 1], 'cifar': [.4, .7, 1], 'actor': [1, 1.5, 2],
                       'critic': [.6, .8, 1, 1.2]}[name])
    axes[0].set_ylabel(r'Relative rate $\alpha_t\,/\,\alpha_0$')
    fig.legend(lines, [h.get_label() for h in lines], loc='upper center', bbox_to_anchor=(.53, 1.005),
               ncol=3, handlelength=2.2, fontsize=8.6, borderpad=0, columnspacing=2.1, handletextpad=.6)
    fig.text(.53, .028, 'Optimizer updates (thousands)', ha='center')
    save(fig, 'schedules')


def paired_effects(data):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.68))
    fig.subplots_adjust(left=.07, right=.983, top=.834, bottom=.204, wspace=.36)
    tasks = [('fashion', 'Fashion-MNIST', [-6, -4, -2, 0]), ('cifar', 'CIFAR-10', [-1, -.5, 0, .5]),
             ('actor', 'Walker Walk', [-40, 0, 40, 80])]
    for ax, (network, label, ticks), letter in zip(axes, tasks, 'abc', strict=True):
        title(ax, letter, label)
        base = data[network, 'full']['score']
        delta = np.stack([data[network, arm]['score'] - base for arm in VARIANTS[1:]])
        if network != 'actor':
            delta *= 100
        ax.axhline(0, color=RULE, lw=.65, ls=(0, (3, 2)))
        jitter = np.linspace(-.046, .046, 4)
        ax.plot([jitter, 1 + jitter], delta, lw=.66, color=RULE)
        for j, arm in enumerate(VARIANTS[1:]):
            color = COLORS[arm]
            ax.plot(j + jitter, delta[j], 'o', mec=color, mew=.85, mfc=BG, ms=3.9)
            avg = delta[j].mean()
            side = -1 if j == 0 else 1
            x = j + side * .17
            ax.plot(x, avg, 'D', color=color, ms=4)
            ax.annotate(f'{avg:+.2f}'.replace('-', '−'), (x, avg), xytext=(side * 4, 0),
                        textcoords='offset points', ha='right' if j == 0 else 'left',
                        va='center', color=color, fontsize=7.45)
        ax.set_xlim(-.95, 1.95)
        ax.set_ylim(ticks[0] - .15 * (ticks[1] - ticks[0]), ticks[-1] + .23 * (ticks[1] - ticks[0]))
        ax.set_yticks(ticks)
        ax.set_xticks([0, 1], [LABELS[a] for a in VARIANTS[1:]], fontsize=9)
        ax.tick_params(axis='x', length=0, pad=4)
        ax.spines['bottom'].set_visible(False)
        ax.set_ylabel('Δ return' if network == 'actor' else 'Δ accuracy (pp)')
    save(fig, 'paired-effects')


if __name__ == '__main__':
    grids = panels()
    uniform = [r for r in read(DATA / 'resnet.csv.gz') if r['method'] == 'global_uniform']
    uniform_error(uniform, 100, 'uniform-error')
    uniform_error(uniform, 1, 'uniform-detail')
    budget_shares(grids)
    resnet_schedules()
    scaling(grids)
    fixed_panel()
    transfer(grids)
    precision()
    study = live()
    schedules(study)
    paired_effects(study)
