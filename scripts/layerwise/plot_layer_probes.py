"""Plots for the layer-wise probing study (results/layerwise/probes_<model>.json).

  layer_r2.png    : validation R^2 vs layer (encoder -> predictor) per target,
                    LeWM and DINO-WM side by side; solid = linear, dotted = MLP.
  layer_gain.png  : information gain per layer, R^2(l) - R^2(l-1) (linear probe),
                    one heatmap per model (rows = targets, columns = layers).
  summary.json    : for each model/target, the layer with the largest gain and
                    the best layer.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
FIG = J / 'figures/layerwise'
FIG.mkdir(parents=True, exist_ok=True)
GROUPS = {
    'position': ['agent_pos', 'block_pos', 'block_angle'],
    'velocity': ['agent_vel', 'block_vel', 'block_angvel'],
    'acceleration': ['agent_acc', 'block_acc'],
    'next step (t+5)': ['next_agent_pos', 'next_block_pos', 'next_block_angle'],
}
MODELS = {'lewm': 'LeWM (18M, end-to-end)', 'dinowm': 'DINO-WM (frozen DINOv2 + predictor)'}


def load():
    return {m: json.loads((J / f'results/layerwise/probes_{m}.json').read_text())
            for m in MODELS if (J / f'results/layerwise/probes_{m}.json').exists()}


def main():
    runs = load()
    targets = next(iter(runs.values()))['targets']
    # --- R^2 vs layer
    fig, axes = plt.subplots(len(GROUPS), len(runs), figsize=(8 * len(runs), 3.4 * len(GROUPS)),
                             squeeze=False, sharey=True)
    for c, (m, d) in enumerate(runs.items()):
        layers = list(d['layers'])
        x = np.arange(len(layers))
        n_enc = sum(l.startswith('enc') for l in layers)
        for r, (g, ts) in enumerate(GROUPS.items()):
            ax = axes[r, c]
            for t, col in zip(ts, plt.cm.tab10.colors):
                ax.plot(x, [d['layers'][l]['ridge_val'][t] for l in layers], '-o', ms=3, color=col, label=t)
                if 'mlp_val' in d['layers'][layers[0]]:
                    ax.plot(x, [d['layers'][l]['mlp_val'][t] for l in layers], ':', color=col)
            ax.axvline(n_enc - 0.5, color='k', lw=0.8, ls='--')
            ax.text(n_enc - 0.4, 0.02, 'predictor →', fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(layers, rotation=60, fontsize=7)
            ax.set_ylim(-0.05, 1.02)
            ax.axhline(0, color='k', lw=0.4)
            ax.set_title(f'{MODELS[m]}: {g}', fontsize=10)
            ax.legend(fontsize=7, loc='lower right')
            if c == 0:
                ax.set_ylabel('val R² (solid linear, dotted MLP)')
    fig.tight_layout()
    fig.savefig(FIG / 'layer_r2.png', dpi=120)
    plt.close(fig)

    # --- information gain heatmaps
    fig, axes = plt.subplots(1, len(runs), figsize=(9 * len(runs), 5), squeeze=False)
    summary = {}
    for c, (m, d) in enumerate(runs.items()):
        layers = list(d['layers'])
        R = np.array([[d['layers'][l]['ridge_val'][t] for l in layers] for t in targets])
        gain = np.diff(np.concatenate([np.zeros((len(targets), 1)), R], 1), axis=1)
        gain[:, 0] = np.nan  # no previous layer
        ax = axes[0, c]
        v = np.nanmax(np.abs(gain))
        im = ax.imshow(gain, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
        ax.set_yticks(range(len(targets)))
        ax.set_yticklabels(targets, fontsize=8)
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels(layers, rotation=60, fontsize=7)
        ax.set_title(f'{MODELS[m]}: R² gain vs previous layer (linear probe)')
        plt.colorbar(im, ax=ax, fraction=0.03)
        summary[m] = {t: {'largest_gain_layer': layers[int(np.nanargmax(gain[i]))],
                          'largest_gain': float(np.nanmax(gain[i])),
                          'best_layer': layers[int(np.argmax(R[i]))],
                          'best_r2': float(R[i].max())} for i, t in enumerate(targets)}
    fig.tight_layout()
    fig.savefig(FIG / 'layer_gain.png', dpi=120)
    plt.close(fig)
    (FIG / 'summary.json').write_text(json.dumps(summary, indent=2))
    for m, s in summary.items():
        print(f'== {m}')
        for t, v in s.items():
            print(f"  {t:17s} largest gain at {v['largest_gain_layer']:9s} (+{v['largest_gain']:.2f}); "
                  f"best {v['best_layer']:9s} R2={v['best_r2']:.2f}")


if __name__ == '__main__':
    main()
