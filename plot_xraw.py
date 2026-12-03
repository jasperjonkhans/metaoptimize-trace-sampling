"""Render the two public ResNet figures from epoch summaries: python plot_xraw.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
GREY, INK = '#e6e6e6', '#252525'
COLORS = ('#006960', '#a3431f')


def series(rows, arm, seed):
    sample = sorted((r for r in rows if r['arm'] == arm and int(r['seed']) == seed),
                    key=lambda r: int(r['epoch']))
    epochs = [int(r['epoch']) for r in sample]
    if epochs != list(range(21)):
        raise ValueError(f'Incomplete epoch grid for {arm}, seed {seed}')
    return {key: np.array([float(r[key]) if r[key] else np.nan for r in sample])
            for key in ('train_ce', 'test_ce', 'learning_rate', 'meta_gradient_mean')}


def render(rows, factor, n_traces):
    ep = np.arange(21)
    fig, grid = plt.subplots(2, 3, figsize=(11.5, 6.4), facecolor=GREY)
    fig.subplots_adjust(left=.077, right=.985, bottom=.125, top=.775, hspace=.66, wspace=.34)
    train, test, rate, meta, difference, mse = grid.flat
    titles = ('Training cross-entropy', 'Test cross-entropy', 'Learning rate  (×10⁻⁵)',
              'Signed meta-gradient', 'LR minus full  (×10⁻⁵)', 'Cumulative LR-MSE')
    for ax, title in zip(grid.flat, titles, strict=True):
        ax.set_facecolor(GREY)
        ax.set_title(title, loc='left', fontsize=11, fontweight='semibold', color=INK)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#929292')
        ax.tick_params(length=0, pad=4, colors='#414141', labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#fafafa', linewidth=1)
        ax.set(xticks=[0,5,10,15,20], xlim=(0,20))
    for ax in grid[-1]:
        ax.set_xlabel('Epoch', fontsize=9, color=INK)
    # Use the same axes in both figures so panel sizes can be compared visually.
    train.set(yscale='log', ylim=(.003,1.4)); test.set_ylim(.4,2.4); rate.set_ylim(0,10.5)
    meta.set_ylim(-.085,.125); meta.axhline(0, color='#919191', lw=.8)
    difference.set_ylim(-.15,3.3); mse.set(yscale='log', ylim=(1e-14,1e-9))
    for seed, color in enumerate(COLORS, start=1):
        sampled = series(rows, f'xraw{factor}', seed)
        full = series(rows, 'stock_full', seed)
        for ax, key, scale in ((train,'train_ce',1), (test,'test_ce',1), (rate,'learning_rate',1e5)):
            ax.plot(ep, full[key]*scale, color=color, ls='--', lw=1.3, alpha=.72)
            ax.plot(ep, sampled[key]*scale, color=color, lw=2)
        delta = sampled['learning_rate']-full['learning_rate']
        meta.plot(ep[1:], sampled['meta_gradient_mean'][1:], color=color, lw=1.8)
        difference.plot(ep, delta*1e5, color=color, lw=1.8)
        mse.plot(ep[1:], np.cumsum(delta[1:]**2)/ep[1:], color=color, lw=1.8)
    label = '√n' if factor == 1 else f'{factor}√n'
    fig.text(.063,.954,'CIFAR-10   /   RESNET-18', fontsize=10, color='#4c5756', weight='bold')
    fig.text(.063,.885,f'Xraw at {label}   ·   {n_traces:,} trace coordinates', fontsize=21, color=INK, weight='semibold')
    handles = [Line2D([],[],color=c,lw=2,label=f'Seed {i}') for i,c in enumerate(COLORS,1)]
    handles += [Line2D([],[],color=INK,ls=ls,label=t) for ls,t in (('-', 'Xraw'),('--', 'Full trace'))]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985,.99), frameon=False, ncol=4, fontsize=9)
    fig.text(.063,.026,'Train loss and signed meta-gradient: mean over 500 updates.  •  Paired LR errors: epoch-end checkpoints.', fontsize=9, color='#454545')
    dest = ROOT/'figures'/f'xraw-{factor}sqrt.png'
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest, dpi=150, facecolor=GREY, metadata={'Title':f'Xraw at {label}, CIFAR-10 ResNet-18'})
    plt.close(fig)


if __name__ == '__main__':
    with (ROOT/'resnet-xraw-epochs.csv').open() as f:
        rows = list(csv.DictReader(f))
    for factor in (1,32):
        counts = {int(r['trace_entries']) for r in rows if r['arm'] == f'xraw{factor}'}
        count, = counts
        render(rows, factor, count)
