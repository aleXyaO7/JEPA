"""Shared sample index + targets for the layer-wise probing study (PushT).

DINO-WM's pusht_noise and LeWM's pusht_expert_train are the SAME 18,685
trajectories (identical states and rendered frames, verified), so both models
are probed on exactly the same frames from pusht_expert_train.h5.

Split: 60% / 40% of EPISODES (train / validation; no episode in both).
Samples: up to N_PER_EP anchor steps t per episode, with t-10 and t-5 available
(3-frame history at frameskip 5, the context both models use) and t+5 (one
model step ahead, the predictor's target).

Targets (from the simulator state [agent x,y, block x,y, block angle, agent vx,vy]):
  agent_pos, block_pos, block_angle (sin,cos)            - at t
  agent_vel (simulator), block_vel, block_angvel         - at t (block: finite
                                                           difference over 5 steps)
  agent_acc, block_acc                                   - 2nd differences t-10,t-5,t
  next_agent_pos, next_block_pos, next_block_angle       - at t+5
Output: results/layerwise/index.npz
"""
import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (HDF5 filters)
import numpy as np

H5 = '/sfs/weka/scratch/qxe3fj/JEPA/stablewm_home/datasets/pusht_expert_train.h5'
FS = 5


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-ep', type=int, default=8)
    ap.add_argument('--train-frac', type=float, default=0.6)
    ap.add_argument('--val-frac', type=float, default=0.0,
                    help='split this fraction of episodes off the held-out part as validation '
                         '(0.2 -> 60/20/20 train/val/test). Samples are identical for any value, '
                         'so feature caches built for one split stay valid for the other.')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='/sfs/weka/scratch/qxe3fj/JEPA/results/layerwise/index.npz')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    h = h5py.File(H5, 'r')
    lens, offs = h['ep_len'][:], h['ep_offset'][:]
    state = h['state'][:]          # (N, 7), small
    action = h['action'][:]        # (N, 2) raw per-env-step actions
    n_ep = len(lens)
    perm = rng.permutation(n_ep)
    train_eps = np.zeros(n_ep, bool)
    n_tr = int(round(args.train_frac * n_ep))
    n_va = int(round(args.val_frac * n_ep))
    train_eps[perm[:n_tr]] = True
    split_ep = np.full(n_ep, 2, np.int8)          # 0 train, 1 val, 2 test
    split_ep[perm[:n_tr]] = 0
    split_ep[perm[n_tr:n_tr + n_va]] = 1

    ep, t = [], []
    for e in range(n_ep):
        lo, hi = 2 * FS, int(lens[e]) - 1 - FS          # need t-10 .. t+5
        if hi < lo:
            continue
        k = min(args.per_ep, hi - lo + 1)
        ts = np.sort(rng.choice(np.arange(lo, hi + 1), size=k, replace=False))
        ep += [e] * k
        t += ts.tolist()
    ep, t = np.array(ep), np.array(t)
    row = offs[ep] + t                                  # global row of frame t
    rows = np.stack([row - 2 * FS, row - FS, row, row + FS], 1)   # t-10, t-5, t, t+5
    S = state[rows]                                     # (n, 4, 7)
    ap_, bp, ang = S[..., 0:2], S[..., 2:4], S[..., 4]
    tg = {
        'agent_pos': ap_[:, 2], 'block_pos': bp[:, 2],
        'block_angle': np.stack([np.sin(ang[:, 2]), np.cos(ang[:, 2])], 1),
        'agent_vel': S[:, 2, 5:7],
        'block_vel': bp[:, 2] - bp[:, 1],
        'block_angvel': wrap(ang[:, 2] - ang[:, 1])[:, None],
        'agent_acc': ap_[:, 2] - 2 * ap_[:, 1] + ap_[:, 0],
        'block_acc': bp[:, 2] - 2 * bp[:, 1] + bp[:, 0],
        'next_agent_pos': ap_[:, 3], 'next_block_pos': bp[:, 3],
        'next_block_angle': np.stack([np.sin(ang[:, 3]), np.cos(ang[:, 3])], 1),
    }
    # action blocks leaving frames t-10, t-5, t (5 raw steps each), for the predictors
    act_rows = rows[:, :3, None] + np.arange(FS)[None, None]      # (n, 3, 5)
    act_blocks = action[act_rows].reshape(len(ep), 3, FS * action.shape[1])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, episode=ep, t=t, rows=rows, is_train=train_eps[ep], split=split_ep[ep],
             act_blocks=act_blocks.astype(np.float32),
             action_mean=action.mean(0), action_std=action.std(0),
             **{f'y_{k}': v.astype(np.float32) for k, v in tg.items()})
    sp = split_ep[ep]
    print(f'[index] episodes {n_ep}: train {(split_ep == 0).sum()} / val {(split_ep == 1).sum()} / '
          f'test {(split_ep == 2).sum()}; samples train {(sp == 0).sum()} / val {(sp == 1).sum()} / '
          f'test {(sp == 2).sum()} -> {args.out}')


if __name__ == '__main__':
    main()
