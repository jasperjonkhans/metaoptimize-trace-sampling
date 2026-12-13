"""Per-seed ResNet supplements at the original figure URLs: python plot_xraw.py."""

import numpy as np

from figures import COLORS, INK, LABELS, WIDTH, plt, save, title
from results import ROOT, read


def supplement(rows, factor):
    arm = f'sqrt{factor}'
    fig, grid = plt.subplots(2, 3, figsize=(WIDTH, 3.14), sharex=True, sharey='col')
    fig.subplots_adjust(left=.10, right=.985, bottom=.145, top=.8, hspace=.23, wspace=.28)
    for ax, name, letter in zip(grid[0], ('Training CE', 'Test CE', 'Learning rate'), 'abc', strict=True):
        title(ax, letter, name)
    grid[0, 0].set(yscale='log', ylim=(.003, 1.5), yticks=[.01, .1, 1])
    grid[0, 1].set(ylim=(.4, 2.4), yticks=[.5, 1, 1.5, 2])
    grid[0, 2].set(yscale='log', ylim=(3e-6, 1.2e-4), yticks=[1e-5, 1e-4])
    for seed, axes in enumerate(grid, start=1):
        axes[0].set_ylabel(f'Seed {seed}')
        for source, variant in [('stock_full', 'full'), (f'xraw{factor}', arm)]:
            selected = sorted((r for r in rows if r['arm'] == source and int(r['seed']) == seed),
                              key=lambda r: int(r['epoch']))
            assert [int(r['epoch']) for r in selected] == list(range(21))
            for ax, key in zip(axes, ('train_ce', 'test_ce', 'learning_rate'), strict=True):
                values = np.array([float(r[key]) if r[key] else np.nan for r in selected])
                ax.plot(range(21), values, color=COLORS[variant], lw=1.16,
                        ls='-' if factor == 1 or variant == 'full' else (0, (3.4, 1.4)))
                ax.set(xlim=(0, 20), xticks=range(0, 21, 5))
                ax.minorticks_off()
    fig.legend(grid[0, 0].lines, ['Full trace', f'Xraw, {LABELS[arm]}'], loc='upper center',
               bbox_to_anchor=(.54, 1.01), ncol=2, fontsize=8.5, labelcolor=INK, borderpad=0)
    fig.text(.54, .02, 'Epoch', ha='center')
    save(fig, f'xraw-{factor}sqrt')


if __name__ == '__main__':
    rows = read(ROOT / 'resnet-xraw-epochs.csv')
    for factor in (1, 32):
        supplement(rows, factor)
