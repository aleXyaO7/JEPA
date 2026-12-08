"""Fit the property subspace to REMOVE inside LeWM (causal ablation), and verify removal.

Sites (one 192-d vector per token, so the projection can be applied inside the model):
  proj      the 192-d latent (projector output). Every latent the planner sees lives
            here: context frames, the goal image, and (optionally) each predicted latent.
  pred_KK   output of predictor block KK, applied to all 3 history tokens with one shared
            basis. Fit on the stacked tokens, each against the state of its own frame
            (token k <-> frame t-10+5k).

Procedure (train split of index_602020.npz; alpha on val; report on TEST):
  1. standardise the site's activations with train mean/std (per token for pred_KK);
  2. iterative Gram-Schmidt removal of the property's linear-probe directions
     (subspace_probes.remove_until) until val R^2 < --stop-r2 -> orthonormal Q (d x r);
  3. the in-model edit is  z' = z - sd * (((z - mu) / sd) @ Q @ Q^T)
     (= exact projection in the standardised space, mapped back);
  4. verify on TEST: linear + MLP probe R^2 for every group before / after removal,
     and after removing a random orthonormal subspace of the same size (control).
Output: results/ablation/basis_<site>_<property>.npz (mu, sd, Q, Q_random) + .json report.

  python ablation_basis.py --site proj --property position
  python ablation_basis.py --site pred_03 --property velocity
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from subspace_probes import GROUPS, r2_mean, remove_until, ridge_fit  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
H5 = J / 'stablewm_home/datasets/pusht_expert_train.h5'
FS = 5


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def frame_targets(state, rows_f, valid_prev):
    """Targets for frames at global rows rows_f (n,), needing rows_f-5 and rows_f-10."""
    S0, S1, S2 = state[rows_f], state[rows_f - FS], state[rows_f - 2 * FS]
    ap, bp, ang = S0[:, 0:2], S0[:, 2:4], S0[:, 4]
    tg = {
        'agent_pos': ap, 'block_pos': bp, 'block_angle': np.stack([np.sin(ang), np.cos(ang)], 1),
        'agent_vel': S0[:, 5:7], 'block_vel': bp - S1[:, 2:4],
        'block_angvel': wrap(ang - S1[:, 4])[:, None],
        'agent_acc': ap - 2 * S1[:, 0:2] + S2[:, 0:2], 'block_acc': bp - 2 * S1[:, 2:4] + S2[:, 2:4],
    }
    return {g: np.concatenate([tg[t] for t in ts], 1).astype(np.float32) for g, ts in GROUPS.items()}


def mlp_r2(X, Y, tr, va, te, epochs=30, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(),
                              torch.nn.Linear(512, 512), torch.nn.GELU(),
                              torch.nn.Linear(512, Y.shape[1])).to(X.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xtr, Ytr = X[tr], Y[tr]
    best, state = 1e9, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr), device=X.device).split(1024):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(net(X[va]), Y[va]).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return r2_mean(Y[te], net(X[te]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', default='proj')
    ap.add_argument('--property', default='position', choices=list(GROUPS))
    ap.add_argument('--stop-r2', type=float, default=0.05)
    ap.add_argument('--max-iter', type=int, default=60)
    ap.add_argument('--no-mlp', action='store_true')
    ap.add_argument('--joint', action='store_true',
                    help='predictor sites: one basis over the CONCATENATED 3 tokens (576-d), so the '
                         'whole layer loses the property (cross-token differences included). '
                         'Applies only to 3-token windows (plan with history_len=3).')
    ap.add_argument('--fit-tokens', default=None,
                    help='predictor sites: history tokens used to FIT/verify the basis, e.g. "1,2". '
                         'Attention is causal, so token k has seen only frames <= k: velocity needs '
                         'k >= 1, acceleration k = 2. The edit is still applied to all tokens.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(0)

    idx = np.load(J / 'results/layerwise/index_602020.npz')
    split = idx['split']
    A = np.load(J / f'results/layerwise/cache/lewm/{args.site}.npy', mmap_mode='r')
    N = A.shape[0]
    if args.site in ('proj', 'pred_out') or args.joint:
        X = np.asarray(A, dtype=np.float32)[:, None]                       # (N, 1, 192 or 576)
        Ys = {g: np.concatenate([idx[f'y_{t}'] for t in ts], 1) for g, ts in GROUPS.items()}
        Ys = {g: y[:, None] for g, y in Ys.items()}
        ok = np.ones((N, 1), bool)
    else:                                                                  # predictor: 3 tokens
        X = np.asarray(A, dtype=np.float32).reshape(N, 3, 192)
        state = h5py.File(H5, 'r')['state'][:]
        t = idx['t']
        frame_rows = idx['rows'][:, :3]                                    # t-10, t-5, t
        per = [frame_targets(state, frame_rows[:, k], None) for k in range(3)]
        Ys = {g: np.stack([p[g] for p in per], 1) for g in GROUPS}          # (N, 3, k)
        ok = np.stack([t - 10 + 5 * k - 10 >= 0 for k in range(3)], 1)      # need 2 prior frames
        if args.fit_tokens:
            keep = np.zeros(3, bool)
            keep[[int(k) for k in args.fit_tokens.split(',')]] = True
            ok &= keep[None]
    T = X.shape[1]
    mu = X[split == 0].mean(0)                                             # (T, 192) per token
    sd = X[split == 0].std(0).clip(1e-4)
    Xs = (X - mu) / sd
    # stack tokens -> samples (each token is a sample against its own frame's targets)
    sp = np.repeat(split[:, None], T, 1)[ok]
    Xf = torch.tensor(Xs[ok], device=dev)
    Yf = {}
    for g, y in Ys.items():
        y = y[ok]
        m, s = y[sp == 0].mean(0), y[sp == 0].std(0).clip(1e-6)
        Yf[g] = torch.tensor((y - m) / s, device=dev)
    sp = torch.tensor(sp, device=dev)
    tr, va, te = sp == 0, sp == 1, sp == 2
    print(f'[basis] site={args.site} tokens={T} samples train/val/test '
          f'{int(tr.sum())}/{int(va.sum())}/{int(te.sum())}', flush=True)

    Q, hist = remove_until(Xf, Yf[args.property], tr, va, args.stop_r2, args.max_iter)
    r = Q.shape[1]
    Qr = torch.linalg.qr(torch.randn(Xf.shape[1], r, device=dev))[0]
    print(f'[basis] removed {r} of {Xf.shape[1]} dims; {args.property} val R2 per iteration: '
          + ' '.join(f'{h:.2f}' for h in hist), flush=True)

    report = {'site': args.site, 'property': args.property, 'fit_tokens': args.fit_tokens, 'removed_dims': r, 'dim': int(Xf.shape[1]),
              'converged': bool(hist[-1] < args.stop_r2), 'val_r2_history': hist, 'test': {}}
    variants = {'original': Xf, 'property_removed': Xf - (Xf @ Q) @ Q.T,
                'random_removed_same_dim': Xf - (Xf @ Qr) @ Qr.T}
    for name, Xv in variants.items():
        rec = {}
        for g, Y in Yf.items():
            W, _, _ = ridge_fit(Xv, Y, tr, va)
            rec[f'{g}_linear'] = r2_mean(Y[te], Xv[te] @ W)
            if not args.no_mlp and g in (args.property, 'velocity', 'position'):
                rec[f'{g}_mlp'] = mlp_r2(Xv, Y, tr, va, te)
        report['test'][name] = rec
        print(f'[basis] TEST {name:24s} ' + '  '.join(f'{k} {v:.2f}' for k, v in rec.items()), flush=True)

    out = J / 'results/ablation'
    out.mkdir(parents=True, exist_ok=True)
    stem = f"basis_{args.site}{'_joint' if args.joint else ''}_{args.property}"
    np.savez(out / f'{stem}.npz', site=args.site, joint=args.joint, mu=mu, sd=sd, Q=Q.cpu().numpy(), Q_random=Qr.cpu().numpy())
    (out / f'{stem}.json').write_text(json.dumps(report, indent=2))
    print(f'[basis] wrote {out / stem}.npz/.json')


if __name__ == '__main__':
    main()
