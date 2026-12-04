"""Gram-Schmidt subspace analysis of the layer-wise probes (60/20/20 protocol).

For each cached layer of a model (results/layerwise/cache/<model>/<layer>.npy):

1. Property subspaces. Linear (ridge) probes are fit on TRAIN for three
   property groups (alpha chosen on VALIDATION):
     position     = agent_pos, block_pos, block_angle (sin, cos)     -> 6 outputs
     velocity     = agent_vel, block_vel, block_angvel                -> 5 outputs
     acceleration = agent_acc, block_acc                              -> 4 outputs
   The probe weight vectors (columns of W, in train-standardised feature
   space) are orthonormalised with modified Gram-Schmidt -> basis Q_g.

2. Overlap. Principal-angle cosines between Q_pos, Q_vel, Q_acc
   (singular values of Q_a^T Q_b): 1 = same directions, 0 = orthogonal.

3. Iterative Gram-Schmidt removal (null-space projection). Repeatedly fit a
   position probe on the current features, Gram-Schmidt its directions against
   everything already removed, and project them out (X <- X - X Q Q^T), until
   position validation R^2 < --stop-r2 (or --max-iter). Then re-fit velocity
   and acceleration probes on the projected features and report TEST R^2.
   Chain: remove position -> remove velocity -> probe acceleration.

4. Control. Remove a RANDOM orthonormal subspace of the same dimension
   (--n-random draws) and re-fit: the drop caused by removing position must
   exceed this to mean anything.

Writes results/layerwise/subspace_<model>_602020.json; also saves Q_pos/Q_vel/Q_acc
per layer (results/layerwise/subspace_bases_<model>.npz) for causal ablation.

  python subspace_probes.py <lewm|dinowm|raw> [--layers proj,pred_03] [--device cuda]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
GROUPS = {
    'position': ['agent_pos', 'block_pos', 'block_angle'],
    'velocity': ['agent_vel', 'block_vel', 'block_angvel'],
    'acceleration': ['agent_acc', 'block_acc'],
}
ALPHAS = torch.logspace(-2, 5, 15)


def mgs(V, basis=None, eps=1e-8):
    """Modified Gram-Schmidt. Orthonormalise the columns of V (D x k), each also
    made orthogonal to `basis` (D x r, orthonormal) if given. Returns the new
    orthonormal columns only (dependent columns are dropped)."""
    out = []
    prev = [] if basis is None else list(basis.T)
    for v in V.T:
        v = v.clone()
        for q in prev + out:           # modified GS: subtract sequentially
            v -= (q @ v) * q
        n = v.norm()
        if n > eps:
            out.append(v / n)
    return torch.stack(out, 1) if out else V.new_zeros(V.shape[0], 0)


def r2_mean(y, yhat):
    ss = ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)
    return float((1 - ((y - yhat) ** 2).sum(0) / ss).mean())


def ridge_fit(X, Y, tr, va):
    """Ridge on train, alpha picked on val (one eigendecomposition). Returns W, alpha, val R2."""
    Xt, Yt = X[tr], Y[tr]
    lam, V = torch.linalg.eigh((Xt.T @ Xt).double())
    VtXY = V.T @ (Xt.T @ Yt).double()
    best = (-1e9, None, None)
    for a in ALPHAS.double().to(X.device):
        W = (V @ (VtXY / (lam + a * len(Xt))[:, None])).float()
        s = r2_mean(Y[va], X[va] @ W)
        if s > best[0]:
            best = (s, W, float(a))
    return best[1], best[2], best[0]


def remove_until(X, Y, tr, va, stop_r2, max_iter, basis=None):
    """Iteratively Gram-Schmidt-remove the probe subspace for targets Y until val R2 < stop_r2."""
    basis = X.new_zeros(X.shape[1], 0) if basis is None else basis
    hist = []
    for _ in range(max_iter):
        Xp = X - (X @ basis) @ basis.T
        W, _, v = ridge_fit(Xp, Y, tr, va)
        hist.append(v)
        if v < stop_r2:
            break
        Q = mgs(W, basis)
        if Q.shape[1] == 0:
            break
        basis = torch.cat([basis, Q], 1)
    return basis, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['lewm', 'dinowm', 'raw'])
    ap.add_argument('--index', default=str(J / 'results/layerwise/index_602020.npz'))
    ap.add_argument('--layers', default=None)
    ap.add_argument('--stop-r2', type=float, default=0.05)
    ap.add_argument('--max-iter', type=int, default=30)
    ap.add_argument('--n-random', type=int, default=3)
    ap.add_argument('--subsample', type=int, default=None, help='testing: use N random samples')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--tag', default='602020')
    args = ap.parse_args()
    dev = args.device

    idx = np.load(args.index)
    sp_all = idx['split']
    cache = J / 'results/layerwise/cache' / args.model
    meta = json.loads((cache / 'meta.json').read_text())
    N = meta['N']
    sel = np.arange(N)
    if args.subsample:
        sel = np.sort(np.random.default_rng(0).choice(N, args.subsample, replace=False))
    sp = torch.tensor(sp_all[sel], device=dev)
    tr, va, te = sp == 0, sp == 1, sp == 2
    Ys = {}
    for g, ts in GROUPS.items():
        Y = torch.tensor(np.concatenate([idx[f'y_{t}'][sel] for t in ts], 1), device=dev)
        Ys[g] = (Y - Y[tr].mean(0)) / Y[tr].std(0).clamp_min(1e-6)

    layers = sorted(meta['dims'], key=lambda s: (-1 if s.startswith('raw') else 0 if s.startswith('enc')
                                                 else 1 if s == 'proj' else 2, int(re.sub(r'\D', '', s) or 99), s))
    if args.layers:
        layers = [l for l in layers if l in args.layers.split(',')]
    out = {'model': args.model, 'index': args.index, 'groups': GROUPS, 'stop_r2': args.stop_r2,
           'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'n_test': int(te.sum()), 'layers': {}}
    bases = {}
    g = torch.Generator(device='cpu').manual_seed(0)
    for L in layers:
        t0 = time.time()
        X = torch.from_numpy(np.load(cache / f'{L}.npy', mmap_mode='r')[sel].astype(np.float32)).to(dev)
        if int((X.abs().sum(1) == 0).sum()):
            raise RuntimeError(f'{L}: all-zero rows in cache')
        X = (X - X[tr].mean(0)) / X[tr].std(0).clamp_min(1e-4)
        D = X.shape[1]
        rec = {'dim': D, 'test_r2': {}, 'subspace_dim': {}, 'principal_cos': {}}
        Q = {}
        for name, Y in Ys.items():
            W, a, _ = ridge_fit(X, Y, tr, va)
            rec['test_r2'][name] = r2_mean(Y[te], X[te] @ W)
            Q[name] = mgs(W)
            rec['subspace_dim'][name] = int(Q[name].shape[1])
        names = list(Ys)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                s = torch.linalg.svdvals(Q[names[i]].T @ Q[names[j]])
                rec['principal_cos'][f'{names[i]}~{names[j]}'] = {'max': float(s.max()), 'mean': float(s.mean())}

        # iterative Gram-Schmidt removal: position, then velocity
        B_pos, h_pos = remove_until(X, Ys['position'], tr, va, args.stop_r2, args.max_iter)
        Xp = X - (X @ B_pos) @ B_pos.T
        after_pos = {}
        for name in ('velocity', 'acceleration'):
            W, _, _ = ridge_fit(Xp, Ys[name], tr, va)
            after_pos[name] = r2_mean(Ys[name][te], Xp[te] @ W)
        B_pv, h_vel = remove_until(X, Ys['velocity'], tr, va, args.stop_r2, args.max_iter, basis=B_pos)
        Xpv = X - (X @ B_pv) @ B_pv.T
        W, _, _ = ridge_fit(Xpv, Ys['acceleration'], tr, va)
        acc_after_pv = r2_mean(Ys['acceleration'][te], Xpv[te] @ W)

        # matched random-subspace control (same dimension as the removed position subspace)
        r = B_pos.shape[1]
        ctrl = {'velocity': [], 'acceleration': []}
        for _ in range(args.n_random):
            Rb = torch.linalg.qr(torch.randn(D, r, generator=g).to(dev))[0] if r else X.new_zeros(D, 0)
            Xr = X - (X @ Rb) @ Rb.T
            for name in ctrl:
                W, _, _ = ridge_fit(Xr, Ys[name], tr, va)
                ctrl[name].append(r2_mean(Ys[name][te], Xr[te] @ W))
        rec.update({
            'removed_position_dims': r, 'position_val_r2_history': h_pos,
            'test_r2_after_removing_position': after_pos,
            'test_r2_after_removing_random_same_dim': {k: float(np.mean(v)) for k, v in ctrl.items()},
            'removed_position_plus_velocity_dims': int(B_pv.shape[1]), 'velocity_val_r2_history': h_vel,
            'acceleration_test_r2_after_removing_position_and_velocity': acc_after_pv,
            'seconds': time.time() - t0})
        out['layers'][L] = rec
        bases[L] = {k: v.cpu().numpy() for k, v in Q.items()}
        print(f"[subspace] {args.model} {L:9s} d={D:5d} | test R2 pos {rec['test_r2']['position']:.2f} "
              f"vel {rec['test_r2']['velocity']:.2f} acc {rec['test_r2']['acceleration']:.2f} | "
              f"cos(pos,vel) max {rec['principal_cos']['position~velocity']['max']:.2f} | "
              f"remove pos ({r} dims): vel {after_pos['velocity']:.2f} (rand {np.mean(ctrl['velocity']):.2f}) "
              f"acc {after_pos['acceleration']:.2f} (rand {np.mean(ctrl['acceleration']):.2f}) | "
              f"remove pos+vel: acc {acc_after_pv:.2f}  ({rec['seconds']:.0f}s)", flush=True)
        del X, Xp, Xpv
        if dev == 'cuda':
            torch.cuda.empty_cache()
    sfx = f'_{args.tag}' if args.tag else ''
    if args.subsample:
        sfx += f'_sub{args.subsample}'
    p = J / f'results/layerwise/subspace_{args.model}{sfx}.json'
    p.write_text(json.dumps(out, indent=2))
    np.savez_compressed(J / f'results/layerwise/subspace_bases_{args.model}{sfx}.npz',
                        **{f'{L}__{k}': v for L, d in bases.items() for k, v in d.items()})
    print(f'[subspace] wrote {p}')


if __name__ == '__main__':
    main()
