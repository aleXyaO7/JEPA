"""Failure mode 1 diagnostic: does a JEPA world model keep velocity and
acceleration information as it rolls out further into the future?

INFERENCE ONLY (pretrained LeWM checkpoints; only linear probes are fit).

For each clip of H + K frames (frameskip 5, as in training):
  * true latents   z_i  = encoder(frame_i)                       i = 0..H+K-1
  * rollout latents ẑ_i : ẑ_i = z_i for the H context frames, then the
    predictor is run autoregressively with the ground-truth actions.
At every rollout step k = 0..K (frame i = H-1+k) we build the predictor's
actual working state, the window of its last H latents, from
  (a) true latents  [z_{i-H+1} .. z_i]          -> information available
  (b) rollout       [ẑ_{i-H+1} .. ẑ_i]          -> information the model keeps
  (c) single frame  z_i  /  ẑ_i                 -> per-frame content
and fit ridge probes (fit per k, train/test split by episode) for
  position p_i, velocity v_i = p_i - p_{i-1}, acceleration a_i = p_i - 2p_{i-1} + p_{i-2}
(finite differences at the model's step = `frameskip` env steps, on Cartesian
positions, so no angle wrapping).  We also report a "transfer" probe trained
on (a) and applied to (b) at the same k (is the rollout still readable in the
same coordinates?).

Sanity check printed first: 1-step latent prediction error with the true
actions vs. with actions shuffled across clips.

  python probe_motion_lewm.py <env> [--n-clips 4000] [--k 12] [--out DIR]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

import stable_worldmodel as swm

ENVS = {
    # env: (checkpoint, dataset, [(position column, column slice, label)])
    'pusht': ('lewm-pusht', 'pusht_expert_train.h5',
              [('state', slice(0, 2), 'agent'), ('state', slice(2, 4), 'block')]),
    'tworoom': ('lewm-tworooms', 'tworoom.h5', [('pos_agent', slice(0, 2), 'agent')]),
    'reacher': ('lewm-reacher', 'reacher.h5', [('finger_pos', slice(0, 2), 'fingertip')]),
    'cube': ('lewm-cube', 'ogbench/cube_single_expert.h5',
             [('proprio_effector_pos', slice(0, 3), 'gripper'),
              ('privileged_block_0_pos', slice(0, 3), 'block')]),
}
H = 3          # LeWM predictor context (num_frames)
FRAMESKIP = 5  # env steps per model step (training config)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ALPHAS = np.logspace(-3, 4, 15)


def r2(y, yhat):
    """Mean over target dims of 1 - SSE/SST (on the test set)."""
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - ((y - yhat) ** 2).sum(0) / np.maximum(ss, 1e-12)))


def probe(Xtr, Ytr, Xte, Yte, Xte2=None):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
    m = RidgeCV(alphas=ALPHAS).fit((Xtr - mu) / sd, (Ytr - ym) / ys)
    out = r2((Yte - ym) / ys, m.predict((Xte - mu) / sd))
    if Xte2 is None:
        return out
    return out, r2((Yte - ym) / ys, m.predict((Xte2 - mu) / sd))


def mlp_probe(Xtr, Ytr, Xte, Yte, Xte2=None, seed=0, epochs=400):
    """2-layer MLP probe (nonlinear upper bound), early-stopped on 15% of train."""
    g = torch.Generator().manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
    f = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32, device='cuda')
    X, Y = f(Xtr), torch.tensor((Ytr - ym) / ys, dtype=torch.float32, device='cuda')
    n = len(X)
    perm = torch.randperm(n, generator=g)
    va, tr = perm[: max(1, n * 15 // 100)].cuda(), perm[max(1, n * 15 // 100):].cuda()
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(),
                              torch.nn.Linear(256, 256), torch.nn.GELU(),
                              torch.nn.Linear(256, Y.shape[1])).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state = float('inf'), None
    with torch.enable_grad():
        for _ in range(epochs):
            for b in tr[torch.randperm(len(tr), device='cuda')].split(256):
                opt.zero_grad()
                torch.nn.functional.mse_loss(net(X[b]), Y[b]).backward()
                opt.step()
            with torch.no_grad():
                v = torch.nn.functional.mse_loss(net(X[va]), Y[va]).item()
            if v < best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        pred = lambda x: net(f(x)).cpu().numpy()
        out = r2((Yte - ym) / ys, pred(Xte))
        return out if Xte2 is None else (out, r2((Yte - ym) / ys, pred(Xte2)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=sorted(ENVS))
    ap.add_argument('--n-clips', type=int, default=4000)
    ap.add_argument('--k', type=int, default=12, help='rollout steps (model steps)')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mlp', action='store_true', help='also fit MLP probes')
    ap.add_argument('--out', default='/sfs/weka/scratch/qxe3fj/JEPA/results/motion_probes')
    args = ap.parse_args()

    ckpt, dname, pos_spec = ENVS[args.env]
    T = H + args.k
    cols = sorted({c for c, _, _ in pos_spec})
    ds = swm.data.load_dataset(dname, num_steps=T, frameskip=FRAMESKIP,
                               keys_to_load=['pixels', 'action', *cols, ])
    # Action normalisation exactly as the planner does: z-score the raw
    # per-env-step action column, then group `frameskip` steps per block.
    raw = np.asarray(ds.get_col_data('action'), dtype=np.float64)
    raw = raw[~np.isnan(raw).any(1)]
    a_mu = torch.tensor(raw.mean(0), dtype=torch.float32)
    a_sd = torch.tensor(raw.std(0), dtype=torch.float32)
    A = raw.shape[1]

    model = swm.wm.utils.load_pretrained(ckpt).to('cuda').eval()

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(ds), size=min(args.n_clips, len(ds)), replace=False)
    ep_of = np.array([ds.clip_indices[i][0] for i in idx])

    Z, Zhat, P = [], [], []
    err_true, err_shuf = [], []
    for b0 in range(0, len(idx), args.batch):
        clips = [ds[int(i)] for i in idx[b0:b0 + args.batch]]
        pix = torch.stack([c['pixels'] for c in clips]).float() / 255.0  # (B,T,3,h,w)
        B = pix.shape[0]
        pix = ((pix.flatten(0, 1) - MEAN) / STD).view(B, T, *pix.shape[2:]).cuda()
        act = torch.stack([c['action'] for c in clips])                  # (B,T,F*A)
        act = ((act.view(B, T, FRAMESKIP, A) - a_mu) / a_sd).view(B, T, -1)
        act = torch.nan_to_num(act).cuda()
        pos = np.concatenate(
            [torch.stack([c[col] for c in clips])[..., sl].numpy() for col, sl, _ in pos_spec], -1
        )                                                                # (B,T,D)

        z = model.encode({'pixels': pix})['emb']                          # (B,T,192)
        a_emb = model.action_encoder(act)                                 # block leaving frame i
        lst = list(z[:, :H].unbind(1))
        for t in range(args.k):
            lst.append(model.predict(torch.stack(lst[-H:], 1), a_emb[:, t:t + H])[:, -1])
        zhat = torch.stack(lst, 1)

        # sanity: 1-step prediction with true vs. shuffled actions
        perm = torch.randperm(B)
        p_true = model.predict(z[:, :H], a_emb[:, :H])[:, -1]
        p_shuf = model.predict(z[:, :H], a_emb[perm, :H])[:, -1]
        err_true.append(((p_true - z[:, H]) ** 2).mean(1).cpu())
        err_shuf.append(((p_shuf - z[:, H]) ** 2).mean(1).cpu())

        Z.append(z.float().cpu().numpy())
        Zhat.append(zhat.float().cpu().numpy())
        P.append(pos)
    Z, Zhat, P = np.concatenate(Z), np.concatenate(Zhat), np.concatenate(P).astype(np.float64)
    e_t, e_s = torch.cat(err_true).mean().item(), torch.cat(err_shuf).mean().item()
    print(f'[sanity] 1-step latent MSE: true actions {e_t:.4f} vs shuffled {e_s:.4f}', flush=True)

    # episode-level split (no clip from a test episode is used for fitting)
    eps = np.unique(ep_of)
    rng.shuffle(eps)
    test_eps = set(eps[: max(1, len(eps) // 5)].tolist())
    te = np.array([e in test_eps for e in ep_of])
    tr = ~te

    res = {'env': args.env, 'checkpoint': ckpt, 'n_train': int(tr.sum()), 'n_test': int(te.sum()),
           'history': H, 'frameskip': FRAMESKIP, 'K': args.k,
           'positions': [lab for _, _, lab in pos_spec],
           'sanity_mse_true_actions': e_t, 'sanity_mse_shuffled_actions': e_s, 'per_k': []}
    for k in range(args.k + 1):
        i = H - 1 + k
        tgt = {'position': P[:, i],
               'velocity': P[:, i] - P[:, i - 1],
               'acceleration': P[:, i] - 2 * P[:, i - 1] + P[:, i - 2]}
        win_true = Z[:, i - H + 1:i + 1].reshape(len(Z), -1)
        win_hat = Zhat[:, i - H + 1:i + 1].reshape(len(Z), -1)
        row = {'k': k, 'env_steps_ahead': k * FRAMESKIP}
        for name, y in tgt.items():
            a, tr_ = probe(win_true[tr], y[tr], win_true[te], y[te], win_hat[te])
            row[f'{name}/window_true'] = a
            row[f'{name}/window_rollout_transfer'] = tr_
            row[f'{name}/window_rollout'] = probe(win_hat[tr], y[tr], win_hat[te], y[te])
            row[f'{name}/frame_true'] = probe(Z[tr, i], y[tr], Z[te, i], y[te])
            row[f'{name}/frame_rollout'] = probe(Zhat[tr, i], y[tr], Zhat[te, i], y[te])
            if args.mlp:
                row[f'{name}/mlp_window_true'] = mlp_probe(win_true[tr], y[tr], win_true[te], y[te])
                row[f'{name}/mlp_window_rollout'] = mlp_probe(win_hat[tr], y[tr], win_hat[te], y[te])
        res['per_k'].append(row)
        print(f"k={k:2d} (+{k * FRAMESKIP:3d} env steps)  R2 true-window/rollout-window: "
              + '  '.join(f"{n[:3]} {row[f'{n}/window_true']:.2f}/{row[f'{n}/window_rollout']:.2f}"
                          for n in tgt)
              + ('   MLP: ' + '  '.join(f"{n[:3]} {row[f'{n}/mlp_window_true']:.2f}/{row[f'{n}/mlp_window_rollout']:.2f}"
                                       for n in tgt) if args.mlp else ''), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'lewm_{args.env}.json').write_text(json.dumps(res, indent=2))
    print(f'[probe] wrote {out / f"lewm_{args.env}.json"}')


if __name__ == '__main__':
    main()
