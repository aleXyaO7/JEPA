"""Layer-wise probe figures under the 60/20/20 train/val/test protocol.

Reads results/layerwise/probes_{lewm,dinowm,raw}_602020.json (fit_layer_probes.py
--index index_602020.npz --tag 602020) and writes figures/layerwise_602020/:
  layer_r2_test.png : TEST R^2 vs layer per target group, one column per model.
                      solid = linear probe, dotted = MLP probe,
                      dashed grey = raw-pixel baseline (frame t), dash-dot = raw 3-frame window.
  summary_heatmap.png / summary.json : for each model x target, the layer chosen by
                      VALIDATION R^2 (linear probe) and its TEST R^2 (cf. "each cell uses
                      the layer selected by validation-set R^2"). Raw baselines included.
  layer_gain_test.png : test-R^2 gain of each layer over the previous one.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
FIG = J / 'figures/layerwise_602020'
FIG.mkdir(parents=True, exist_ok=True)
GROUPS = {
    'position': ['agent_pos', 'block_pos', 'block_angle'],
    'velocity': ['agent_vel', 'block_vel', 'block_angvel'],
    'acceleration': ['agent_acc', 'block_acc'],
    'next step (t+5)': ['next_agent_pos', 'next_block_pos', 'next_block_angle'],
}
MODELS = {'lewm': 'LeWM (18M, end-to-end)', 'dinowm': 'DINO-WM (frozen DINOv2 + predictor)'}


def load(m):
    p = J / f'results/layerwise/probes_{m}_602020.json'
    return json.loads(p.read_text()) if p.exists() else None


def main():
    runs = {m: d for m in MODELS if (d := load(m))}
    raw = load('raw')
    targets = next(iter(runs.values()))['targets']

    # ---- test R^2 vs layer
    fig, axes = plt.subplots(len(GROUPS), len(runs), figsize=(8 * len(runs), 3.4 * len(GROUPS)),
                             squeeze=False, sharey=True)
    for c, (m, d) in enumerate(runs.items()):
        layers = list(d['layers'])
        x = np.arange(len(layers))
        n_enc = sum(l.startswith('enc') for l in layers)
        for r, (g, ts) in enumerate(GROUPS.items()):
            ax = axes[r, c]
            for t, col in zip(ts, plt.cm.tab10.colors):
                ax.plot(x, [d['layers'][l]['ridge_test'][t] for l in layers], '-o', ms=3, color=col, label=t)
                if 'mlp_test' in d['layers'][layers[0]]:
                    ax.plot(x, [d['layers'][l]['mlp_test'][t] for l in layers], ':', color=col)
                if raw:
                    ax.axhline(raw['layers']['raw_frame']['ridge_test'][t], color=col, ls='--', lw=0.9, alpha=0.6)
                    ax.axhline(raw['layers']['raw_window']['ridge_test'][t], color=col, ls='-.', lw=0.9, alpha=0.6)
            ax.axvline(n_enc - 0.5, color='k', lw=0.8, ls='--')
            ax.set_xticks(x)
            ax.set_xticklabels(layers, rotation=60, fontsize=7)
            ax.set_ylim(-0.05, 1.02)
            ax.axhline(0, color='k', lw=0.4)
            ax.set_title(f'{MODELS[m]}: {g}', fontsize=10)
            ax.legend(fontsize=7, loc='lower right')
            if c == 0:
                ax.set_ylabel('TEST R² (solid linear, dotted MLP)')
    fig.suptitle('60/20/20 episode split; dashed = raw pixels (frame t), dash-dot = raw pixels (3 frames)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'layer_r2_test.png', dpi=120)
    plt.close(fig)

    # ---- val-selected layer -> test R^2 summary
    rows = [(MODELS[m], d) for m, d in runs.items()]
    if raw:
        rows.append(('raw pixels (frame t / 3-frame window)', raw))
    summary, M, labels = {}, [], []
    for name, d in rows:
        rr, ll = [], []
        summary[name] = {}
        for t in targets:
            best = max(d['layers'], key=lambda l: d['layers'][l]['ridge_val'][t])
            rec = d['layers'][best]
            summary[name][t] = {'layer_by_val': best, 'val_r2': rec['ridge_val'][t],
                                'test_r2': rec['ridge_test'][t],
                                'mlp_test_r2_same_layer': rec.get('mlp_test', {}).get(t)}
            rr.append(rec['ridge_test'][t])
            ll.append(best)
        M.append(rr)
        labels.append(ll)
    M = np.array(M)
    fig, ax = plt.subplots(figsize=(1.25 * len(targets) + 3, 1.0 * len(rows) + 1.5))
    im = ax.imshow(M, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}\n{labels[i][j]}', ha='center', va='center', fontsize=7,
                    color='w' if M[i, j] < 0.6 else 'k')
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(targets, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_title('Held-out TEST R² (linear probe); each cell uses the layer selected by VALIDATION R²', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(FIG / 'summary_heatmap.png', dpi=130)
    plt.close(fig)
    (FIG / 'summary.json').write_text(json.dumps(summary, indent=2))

    # ---- test-R^2 gain per layer
    fig, axes = plt.subplots(1, len(runs), figsize=(9 * len(runs), 5), squeeze=False)
    for c, (m, d) in enumerate(runs.items()):
        layers = list(d['layers'])
        R = np.array([[d['layers'][l]['ridge_test'][t] for l in layers] for t in targets])
        gain = np.diff(np.concatenate([np.zeros((len(targets), 1)), R], 1), axis=1)
        gain[:, 0] = np.nan
        ax = axes[0, c]
        v = np.nanmax(np.abs(gain))
        im = ax.imshow(gain, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
        ax.set_yticks(range(len(targets)))
        ax.set_yticklabels(targets, fontsize=8)
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels(layers, rotation=60, fontsize=7)
        ax.set_title(f'{MODELS[m]}: test-R² gain vs previous layer')
        plt.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / 'layer_gain_test.png', dpi=120)
    plt.close(fig)

    for name, s in summary.items():
        print(f'== {name}')
        for t, v in s.items():
            print(f"  {t:17s} layer(val) {v['layer_by_val']:10s} val {v['val_r2']:.2f}  TEST {v['test_r2']:.2f}"
                  + (f"  (MLP test {v['mlp_test_r2_same_layer']:.2f})" if v['mlp_test_r2_same_layer'] is not None else ''))


if __name__ == '__main__':
    main()
