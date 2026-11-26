"""Fit failure-mode-1 probes on saved DINO-WM features (extract_motion_dinowm.py).

Same probe definitions as probe_motion_lewm.py (imported from it), so teacher
and student numbers are directly comparable. Feature sets per rollout step k:
  visual window      (true / rollout / transfer) - comparable to LeWM (pixels only)
  visual+proprio win (true / rollout)            - DINO-WM's full latent; note the
                                                   proprio input carries velocity
                                                   for PushT and PointMaze
  python fit_motion_probes.py <features_dinowm_<env>.npz> [--mlp]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from probe_motion_lewm import mlp_probe, probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('features')
    ap.add_argument('--mlp', action='store_true')
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    Z, Zh, Zp, Zhp, P = d['Z'], d['Zhat'], d['Zp'], d['Zhat_p'], d['P']
    te = d['is_test']
    tr = ~te
    H, FS, K = int(d['H']), int(d['frameskip']), int(d['K'])
    env = Path(args.features).stem.replace('features_dinowm_', '')
    n = len(Z)
    res = {'env': env, 'model': 'dinowm', 'n_train': int(tr.sum()), 'n_test': int(te.sum()),
           'history': H, 'frameskip': FS, 'K': K, 'positions': d['positions'].tolist(),
           'sanity_mse_true_actions': float(d['sanity_mse_true_actions']),
           'sanity_mse_shuffled_actions': float(d['sanity_mse_shuffled_actions']),
           'per_k': []}
    print(f"[sanity] {env}: 1-step MSE true {res['sanity_mse_true_actions']:.4f} "
          f"vs shuffled {res['sanity_mse_shuffled_actions']:.4f}")
    for k in range(K + 1):
        i = H - 1 + k
        tgt = {'position': P[:, i], 'velocity': P[:, i] - P[:, i - 1],
               'acceleration': P[:, i] - 2 * P[:, i - 1] + P[:, i - 2]}
        w = lambda A: A[:, i - H + 1:i + 1].reshape(n, -1)
        vt, vh = w(Z), w(Zh)
        vpt, vph = np.concatenate([vt, w(Zp)], 1), np.concatenate([vh, w(Zhp)], 1)
        row = {'k': k, 'env_steps_ahead': k * FS}
        for name, y in tgt.items():
            a, t_ = probe(vt[tr], y[tr], vt[te], y[te], vh[te])
            row[f'{name}/window_true'] = a
            row[f'{name}/window_rollout_transfer'] = t_
            row[f'{name}/window_rollout'] = probe(vh[tr], y[tr], vh[te], y[te])
            row[f'{name}/frame_true'] = probe(Z[tr, i], y[tr], Z[te, i], y[te])
            row[f'{name}/frame_rollout'] = probe(Zh[tr, i], y[tr], Zh[te, i], y[te])
            row[f'{name}/window_true_with_proprio'] = probe(vpt[tr], y[tr], vpt[te], y[te])
            row[f'{name}/window_rollout_with_proprio'] = probe(vph[tr], y[tr], vph[te], y[te])
            if args.mlp:
                row[f'{name}/mlp_window_true'] = mlp_probe(vt[tr], y[tr], vt[te], y[te])
                row[f'{name}/mlp_window_rollout'] = mlp_probe(vh[tr], y[tr], vh[te], y[te])
        res['per_k'].append(row)
        print(f"k={k:2d} (+{k * FS:3d} env steps)  visual R2 true/rollout: "
              + '  '.join(f"{nm[:3]} {row[f'{nm}/window_true']:.2f}/{row[f'{nm}/window_rollout']:.2f}"
                          for nm in tgt)
              + '   +proprio: ' + '  '.join(
                  f"{nm[:3]} {row[f'{nm}/window_true_with_proprio']:.2f}/{row[f'{nm}/window_rollout_with_proprio']:.2f}"
                  for nm in tgt), flush=True)
    out = Path(args.features).parent / f'dinowm_{env}.json'
    out.write_text(json.dumps(res, indent=2))
    print(f'[probe] wrote {out}')


if __name__ == '__main__':
    main()
