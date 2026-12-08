"""Figure for the causal subspace-ablation planning runs (LeWM, PushT).

Reads results/ablation/eval/{h1,h3}/summary.json (summarize_ablation.py) and the bases
(results/ablation/basis_*.npz) -> figures/ablation/ablation_success.png (+ .pdf).
One panel per goal distance. Per property: bar = success rate with the property's
linear subspace removed; grey bar = same-size random subspace removed (control);
dots = individual seeds, whisker = std over seeds; black tick = unablated baseline
for that planner setting. Under each group: dims removed and the share of the layer's
variance each edit removes (property vs random), since the two are not variance-matched.
Re-run after more results land; missing conditions are drawn as 'pending'.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
OUT = J / 'figures/ablation'
PROP, CTRL, INK, INK2, GRID = '#257de0', '#b5b5b5', '#1f1f1f', '#6b6b6b', '#e6e6e6'
# (label, results dir, property condition key, random condition key or None, basis stem, site file)
GROUPS = [
    ('Position\nlatent (proj)\nall latents', 'h1', 'proj_position__property__encode+pred',
     'proj_position__random__encode+pred', 'proj_position', 'proj'),
    ('Position\nlatent (proj)\ncontext+goal only', 'h1', 'proj_position__property__encode', None,
     'proj_position', 'proj'),
    ('Velocity\npred_05\nper token', 'h1', 'pred_05_velocity__property__-', 'pred_05_velocity__random__-',
     'pred_05_velocity', 'pred_05'),
    ('Acceleration\npred_02\nper token', 'h1', 'pred_02_acceleration__property__-',
     'pred_02_acceleration__random__-', 'pred_02_acceleration', 'pred_02'),
    ('Velocity\npred_05\nwhole layer*', 'h3', 'pred_05_joint_velocity__property__-',
     'pred_05_joint_velocity__random__-', 'pred_05_joint_velocity', 'pred_05'),
    ('Acceleration\npred_02\nwhole layer*', 'h3', 'pred_02_joint_acceleration__property__-',
     'pred_02_joint_acceleration__random__-', 'pred_02_joint_acceleration', 'pred_02'),
]


def var_removed(stem, site):
    """% of the layer's (standardised) variance removed by Q and by Q_random."""
    b = np.load(J / f'results/ablation/basis_{stem}.npz')
    idx = np.load(J / 'results/layerwise/index_602020.npz')
    rows = np.where(idx['split'] == 0)[0][:30000]
    X = np.load(J / f'results/layerwise/cache/lewm/{site}.npy', mmap_mode='r')[rows].astype(np.float32)
    X = X.reshape(len(X), -1)
    if b['Q'].shape[0] == b['mu'].size:             # one vector per sample (proj, or joint 3-token)
        Z = (X - b['mu'].reshape(1, -1)) / b['sd'].reshape(1, -1)
    else:                                          # per-token basis: each token is a sample
        Z = ((X.reshape(len(X), -1, 192) - b['mu'].reshape(-1, 192)) / b['sd'].reshape(-1, 192)).reshape(-1, 192)
    Z = Z - Z.mean(0)
    tot = (Z ** 2).sum()
    return [100 * ((Z @ b[k]) ** 2).sum() / tot for k in ('Q', 'Q_random')], b['Q'].shape[1], Z.shape[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = {h: json.loads((J / f'results/ablation/eval/{h}/summary.json').read_text())
         for h in ('h1', 'h3') if (J / f'results/ablation/eval/{h}/summary.json').exists()}
    info = [var_removed(g[4], g[5]) for g in GROUPS]
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'xtick.color': INK, 'ytick.color': INK2,
                         'text.color': INK, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), sharey=True)
    w = 0.36
    for ax, off in zip(axes, ('25', '50')):
        for i, (lab, h, kp, kr, stem, site) in enumerate(GROUPS):
            base = S.get(h, {}).get(f'baseline__offset{off}')
            if base:
                ax.hlines(base['mean'], i - 0.48, i + 0.48, color=INK, lw=1.6, zorder=4)
                if i in (0, 4):
                    ax.text(i - 0.48, base['mean'] + 1.2, f"baseline {base['mean']:.0f}%"
                            + (' (history 3)' if h == 'h3' else ' (history 1)'),
                            fontsize=7.5, color=INK, ha='left', va='bottom')
            for j, (key, col) in enumerate([(kp, PROP), (kr, CTRL)]):
                if key is None:
                    continue
                x = i + (j - 0.5) * w if kr else i
                r = S.get(h, {}).get(f'{key}__offset{off}')
                if not r:
                    ax.text(x, 2, 'pending', rotation=90, ha='center', va='bottom', fontsize=7.5, color=INK2)
                    continue
                n = len(r['per_seed'])
                ax.bar(x, r['mean'], w * 0.92, color=col, zorder=2)
                ax.errorbar(x, r['mean'], yerr=r['std'], color=INK, lw=1, capsize=0, zorder=3)
                ax.scatter(np.full(len(r['per_seed']), x) + np.linspace(-0.05, 0.05, len(r['per_seed'])),
                           r['per_seed'], s=9, color=INK, zorder=5, lw=0)
                ax.text(x, r['mean'] + r['std'] + 1.2, f"{r['mean']:.0f}" + (f'\n({n}/3 seeds)' if n < 3 else ''),
                        ha='center', va='bottom', fontsize=8 if n == 3 else 7, color=INK)
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels([f'{g[0]}\n{n} dims\nvar {v[0]:.0f}% | rand {v[1]:.0f}%'
                            for g, (v, n, d) in zip(GROUPS, info)], fontsize=7.3)
        ax.set_ylim(0, 100)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.axvline(3.5, color=INK2, lw=0.8, ls=':')
        ax.set_title(f"Goal offset {off} steps (budget {2 * int(off)})"
                     + (' - normal distance' if off == '25' else ' - 2x distance'), loc='left', fontsize=11)
    axes[0].set_ylabel('planning success rate (%)\n3 seeds x 100 episodes')
    h = [Patch(color=PROP, label='property subspace removed (linear probe test R² → 0.01)'),
         Patch(color=CTRL, label='random subspace, same number of dims (control; NOT variance-matched)'),
         Line2D([], [], color=INK, lw=1.6, label='unablated baseline'),
         Line2D([], [], color=INK, marker='o', ms=3, lw=0, label='individual seeds')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle('LeWM on PushT: planning success after removing a property\'s linear subspace inside the model\n'
                 '* whole layer = basis over all 3 predictor tokens; needs history_len=3, so it has its own baseline. '
                 '"var" = share of the layer\'s variance removed by the edit.', fontsize=10.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'ablation_success.{ext}', dpi=150)
    print(OUT / 'ablation_success.png')


if __name__ == '__main__':
    main()
