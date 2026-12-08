"""Line graph: LeWM linear-probe TEST R^2 across layers (60/20/20 split).

One panel per target group; colour = entity (agent / block position / block angle),
held fixed across panels. Dashed horizontal line in the same colour = raw-pixel
3-frame baseline for that target. Shaded bands mark encoder / projector / predictor.
Reads results/layerwise/probes_{lewm,raw}_602020.json ->
figures/layerwise_602020/lewm_linear_layers.png (+ .pdf)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
OUT = J / 'figures/layerwise_602020'
AGENT, BLOCK, ANGLE = '#257de0', '#f47230', '#00b894'   # categorical slots 1-3
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
PANELS = [
    ('State at t', [('agent_pos', 'agent position', AGENT), ('block_pos', 'block position', BLOCK),
                    ('block_angle', 'block angle', ANGLE)]),
    ('Velocity at t', [('agent_vel', 'agent velocity', AGENT), ('block_vel', 'block velocity', BLOCK),
                       ('block_angvel', 'block angular vel.', ANGLE)]),
    ('Acceleration at t', [('agent_acc', 'agent acceleration', AGENT),
                           ('block_acc', 'block acceleration', BLOCK)]),
    ('Next step (t+5)', [('next_agent_pos', 'agent position', AGENT),
                         ('next_block_pos', 'block position', BLOCK),
                         ('next_block_angle', 'block angle', ANGLE)]),
]


def main():
    d = json.loads((J / 'results/layerwise/probes_lewm_602020.json').read_text())['layers']
    raw = json.loads((J / 'results/layerwise/probes_raw_602020.json').read_text())['layers']['raw_window']
    layers = list(d)
    x = range(len(layers))
    n_enc = sum(l.startswith('enc') for l in layers)
    i_proj, i_out = layers.index('proj'), layers.index('pred_out')

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, (title, series) in zip(axes.flat, PANELS):
        for lo, hi, lab in [(-0.5, n_enc - 0.5, 'encoder'), (i_proj - 0.5, i_proj + 0.5, 'proj'),
                            (i_proj + 0.5, i_out - 0.5, 'predictor'), (i_out - 0.5, i_out + 0.5, 'out')]:
            if lab in ('proj', 'out'):
                ax.axvspan(lo, hi, color='#f2f2f2', lw=0, zorder=0)
            ax.text((lo + hi) / 2, 1.04, lab, ha='center', va='bottom', fontsize=7.5, color=INK2)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for k, name, c in series:
            y = [d[l]['ridge_test'][k] for l in layers]
            ax.plot(x, y, '-o', color=c, lw=2, ms=4.5, mec='white', mew=1, label=name, zorder=3)
            ax.axhline(raw['ridge_test'][k], color=c, ls='--', lw=1.2, alpha=0.9, zorder=2)
        ax.set_title(title, loc='left', fontsize=11, color=INK, pad=16)
        ax.set_ylim(-0.02, 1.02)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks(list(x))
        ax.set_xticklabels(layers, rotation=60, fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('linear probe test R²')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=2, marker='o', ms=4.5, mec='white', label=l) for c, l in
         [(AGENT, 'agent (position / velocity / acceleration)'), (BLOCK, 'block (position / velocity / acceleration)'),
          (ANGLE, 'block angle (angle / angular velocity)')]]
    h.append(Line2D([], [], color=INK2, ls='--', lw=1.2, label='raw-pixel baseline, same colour'))
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle('LeWM on PushT: what each layer linearly encodes (60/20/20 episode split, test set)\n'
                 'raw-pixel baseline = linear probe on frames t-10, t-5, t (16x16 RGB)',
                 fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'lewm_linear_layers.{ext}', dpi=150)
    print(OUT / 'lewm_linear_layers.png')


if __name__ == '__main__':
    main()
