"""Figure for the Gram-Schmidt subspace analysis (subspace_probes.py, 60/20/20 split).

Rows: LeWM, DINO-WM. Columns:
  (1) overlap: max principal-angle cosine between the position / velocity / acceleration
      probe subspaces (1 = shared directions, 0 = orthogonal);
  (2) velocity test R^2: original, after removing a random subspace of the same size
      (control), after Gram-Schmidt removal of the position subspace;
  (3) acceleration test R^2: same, plus after removing position + velocity.
Hollow markers = position removal hit the iteration cap (position still decodable at
val R^2 >= stop_r2), so the "after removal" value there is an upper bound on what
survives a complete removal... read as partial removal.
Dashed grey horizontals in (2)/(3) = raw-pixel 3-frame window, after position removal.
-> figures/layerwise_602020/subspace_gram_schmidt.png (+ .pdf)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
OUT = J / 'figures/layerwise_602020'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
YELLOW, MAGENTA, GREEN = '#f2a600', '#ee7fac', '#008a17'   # overlap panels
INK, INK2, GRID, CTRL = '#1f1f1f', '#6b6b6b', '#e6e6e6', '#8a8a8a'
MODELS = [('lewm', 'LeWM'), ('dinowm', 'DINO-WM')]


def load(m):
    return json.loads((J / f'results/layerwise/subspace_{m}_602020.json').read_text())


def line(ax, x, y, c, filled, ls='-', label=None):
    ax.plot(x, y, ls, color=c, lw=2, zorder=3, label=label)
    for xi, yi, f in zip(x, y, filled):
        ax.plot(xi, yi, 'o', ms=5.5, mfc=c if f else 'white', mec=c if not f else 'white',
                mew=1.4 if not f else 1, zorder=4)


def main():
    raw = load('raw')['layers']['raw_window']
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'text.color': INK, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharey=True)
    for r, (m, name) in enumerate(MODELS):
        d = load(m)
        stop = d['stop_r2']
        L = d['layers']
        layers = list(L)
        x = list(range(len(layers)))
        conv = [L[l]['position_val_r2_history'][-1] < stop for l in layers]
        n_enc = sum(l.startswith('enc') for l in layers)
        g = lambda f: [f(L[l]) for l in layers]

        # (1) overlap
        ax = axes[r, 0]
        for key, lab, c in [('position~velocity', 'position vs velocity', YELLOW),
                            ('position~acceleration', 'position vs acceleration', MAGENTA),
                            ('velocity~acceleration', 'velocity vs acceleration', GREEN)]:
            line(ax, x, g(lambda v: v['principal_cos'][key]['max']), c, [True] * len(x), label=lab)
        ax.set_title(f'{name}: subspace overlap (max principal-angle cos)', loc='left', fontsize=10)

        # (2) velocity
        ax = axes[r, 1]
        line(ax, x, g(lambda v: v['test_r2']['velocity']), BLUE, [True] * len(x))
        ax.plot(x, g(lambda v: v['test_r2_after_removing_random_same_dim']['velocity']), '--',
                color=CTRL, lw=1.6, zorder=2)
        line(ax, x, g(lambda v: v['test_r2_after_removing_position']['velocity']), ORANGE, conv)
        ax.axhline(raw['test_r2_after_removing_position']['velocity'], color=CTRL, ls=':', lw=1.2)
        ax.set_title(f'{name}: velocity test R² after removing position', loc='left', fontsize=10)

        # (3) acceleration
        ax = axes[r, 2]
        line(ax, x, g(lambda v: v['test_r2']['acceleration']), BLUE, [True] * len(x))
        ax.plot(x, g(lambda v: v['test_r2_after_removing_random_same_dim']['acceleration']), '--',
                color=CTRL, lw=1.6, zorder=2)
        line(ax, x, g(lambda v: v['test_r2_after_removing_position']['acceleration']), ORANGE, conv)
        line(ax, x, g(lambda v: v['acceleration_test_r2_after_removing_position_and_velocity']), AQUA, conv)
        ax.axhline(raw['test_r2_after_removing_position']['acceleration'], color=CTRL, ls=':', lw=1.2)
        ax.set_title(f'{name}: acceleration test R² after removal', loc='left', fontsize=10)

        for ax in axes[r]:
            ax.axvline(n_enc - 0.5, color=INK2, lw=0.8, ls='-', alpha=0.5)
            ax.text(n_enc - 0.6, 1.0, 'encoder ', ha='right', va='top', fontsize=7.5, color=INK2)
            ax.text(n_enc - 0.4, 1.0, ' predictor', ha='left', va='top', fontsize=7.5, color=INK2)
            ax.set_xticks(x)
            ax.set_xticklabels(layers, rotation=60, fontsize=7.5)
            ax.set_ylim(-0.02, 1.04)
            ax.grid(axis='y', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
        axes[r, 0].set_ylabel('cosine / test R²')

    mk = dict(marker='o', ms=5.5, mec='white', lw=2)
    h = [Line2D([], [], color=YELLOW, label='overlap: position vs velocity', **mk),
         Line2D([], [], color=MAGENTA, label='overlap: position vs acceleration', **mk),
         Line2D([], [], color=GREEN, label='overlap: velocity vs acceleration', **mk),
         Line2D([], [], color=BLUE, label='original probe', **mk),
         Line2D([], [], color=CTRL, ls='--', lw=1.6, label='random subspace of same size removed (control)'),
         Line2D([], [], color=ORANGE, label='position subspace removed', **mk),
         Line2D([], [], color=AQUA, label='position + velocity removed', **mk),
         Line2D([], [], color=INK2, marker='o', ms=5.5, mfc='white', lw=0,
                label='hollow = removal hit iteration cap (partial)'),
         Line2D([], [], color=CTRL, ls=':', lw=1.2, label='raw pixels (3 frames), position removed')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle('Gram-Schmidt subspace analysis on PushT (60/20/20 episode split, test set)\n'
                 'A gap between the grey dashed control and orange = motion information that lives in '
                 'the position directions (DINO-WM: the control removes 360 of ~6500 dims and sits on the blue line)', fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'subspace_gram_schmidt.{ext}', dpi=150)
    print(OUT / 'subspace_gram_schmidt.png')


if __name__ == '__main__':
    main()
