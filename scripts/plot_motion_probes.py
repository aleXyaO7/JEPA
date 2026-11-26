"""Plot failure-mode-1 probe results (results/motion_probes/*.json).

One figure per environment: columns = position / velocity / acceleration,
x = env steps predicted ahead, y = linear-probe R^2 (test episodes).
  dashed = probe on TRUE-frame latents (information available at that time)
  solid  = probe on the model's ROLLOUT latents (information the model keeps)
  dotted = DINO-WM with its proprio input (carries velocity in PushT/PointMaze)
Plus an overview figure: rollout/true R^2 ratio for velocity and acceleration.

  python plot_motion_probes.py [results_dir] [fig_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(sys.argv[1] if len(sys.argv) > 1 else '/sfs/weka/scratch/qxe3fj/JEPA/results/motion_probes')
FIG = Path(sys.argv[2] if len(sys.argv) > 2 else '/sfs/weka/scratch/qxe3fj/JEPA/figures/motion_probes')
FIG.mkdir(parents=True, exist_ok=True)
QTY = ['position', 'velocity', 'acceleration']
COL = {'lewm': '#1f77b4', 'dinowm': '#d62728'}
NAME = {'lewm': 'LeWM (small, 15M, end-to-end)', 'dinowm': 'DINO-WM (large, frozen DINOv2)'}
ENV_ALIAS = {'wall_single': 'wall', 'point_maze': 'pointmaze'}


def load():
    runs = {}
    for f in sorted(RES.glob('*.json')):
        d = json.loads(f.read_text())
        model = d.get('model', 'lewm')
        env = ENV_ALIAS.get(d['env'], d['env'])
        runs.setdefault(env, {})[model] = d
    return runs


def series(d, key):
    x = np.array([r['env_steps_ahead'] for r in d['per_k']])
    y = np.array([r.get(key, np.nan) for r in d['per_k']])
    return x, y


def per_env(env, models):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, q in zip(axes, QTY):
        for m, d in models.items():
            c = COL[m]
            x, yt = series(d, f'{q}/window_true')
            _, yr = series(d, f'{q}/window_rollout')
            ax.plot(x, yt, '--', color=c, alpha=0.7, label=f'{NAME[m]}: true frames')
            ax.plot(x, yr, '-o', color=c, ms=3, label=f'{NAME[m]}: rollout')
            if m == 'dinowm':
                _, yp = series(d, f'{q}/window_rollout_with_proprio')
                ax.plot(x, yp, ':', color=c, label='DINO-WM rollout + proprio input')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_ylim(min(-0.1, ax.get_ylim()[0]), 1.02)
        ax.set_title(q)
        ax.set_xlabel('env steps predicted ahead')
        ax.set_ylabel('probe R² (test episodes)')
    pos = ', '.join(next(iter(models.values()))['positions'])
    hist = ', '.join(f"{m}: {d['history']} frames x {d['frameskip']} steps" for m, d in models.items())
    fig.suptitle(f'{env}: can motion be read from the latent? (positions: {pos}; context {hist})')
    axes[0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(FIG / f'{env}.png', dpi=130)
    plt.close(fig)


def overview(runs):
    rows = [(env, m, d) for env, ms in runs.items() for m, d in ms.items()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, q in zip(axes, ['velocity', 'acceleration']):
        for env, m, d in rows:
            x, yt = series(d, f'{q}/window_true')
            _, yr = series(d, f'{q}/window_rollout')
            ok = yt > 0.2  # ratio only meaningful where the info is present at all
            if ok.sum() < 2:
                continue
            ax.plot(x[ok], yr[ok] / yt[ok], '-o', ms=3, color=COL[m],
                    alpha=0.9, label=f'{m} / {env}')
            ax.annotate(env, (x[ok][-1], (yr[ok] / yt[ok])[-1]), fontsize=7, color=COL[m])
        ax.axhline(1, color='k', lw=0.5)
        ax.set_title(f'{q}: rollout R² / true-frame R²  (1 = nothing lost)')
        ax.set_xlabel('env steps predicted ahead')
    axes[0].set_ylabel('retention')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'overview_retention.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    runs = load()
    for env, models in runs.items():
        per_env(env, models)
    overview(runs)
    print(f'[plot] {len(runs)} envs -> {FIG}')
