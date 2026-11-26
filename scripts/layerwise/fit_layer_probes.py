"""Train one probe per cached layer and measure what each layer encodes.

For every layer in results/layerwise/cache/<model>/ (features computed once by
cache_*.py, so no model forward passes happen here):
  * ridge (linear) probe, all targets jointly (= independent per output dim);
    regularisation chosen on 15% of the TRAIN episodes, then refit on all train;
  * optional 2-layer MLP probe (--mlp), early-stopped on the same holdout.
Reported: R^2 on the 40% VALIDATION episodes, averaged over each target's dims.
"Information gain" of layer l = R^2(l) - R^2(l-1) (computed in the plot script).

  python fit_layer_probes.py <lewm|dinowm> [--mlp] [--layers enc_00,enc_06]
Output: results/layerwise/probes_<model>.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
ALPHAS = torch.logspace(-2, 5, 15)


def r2_per_dim(y, yhat):
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ((y - yhat) ** 2).sum(0) / ss.clamp_min(1e-12)


def ridge(Xtr, Ytr, Xho, Yho, Xall_tr, Yall_tr):
    """Pick alpha on holdout via one eigendecomposition, then refit on all train."""
    def fit_path(X, Y):
        C = X.T @ X
        lam, V = torch.linalg.eigh(C.double())
        return lam, V, V.T.double() @ (X.T @ Y).double()
    lam, V, VtXY = fit_path(Xtr, Ytr)
    best, best_a = -1e9, None
    for a in ALPHAS.double().to(lam.device):
        W = (V @ (VtXY / (lam + a * len(Xtr))[:, None])).float()
        s = r2_per_dim(Yho, Xho @ W).mean().item()
        if s > best:
            best, best_a = s, a
    lam, V, VtXY = fit_path(Xall_tr, Yall_tr)
    W = (V @ (VtXY / (lam + best_a * len(Xall_tr))[:, None])).float()
    return W, float(best_a)


def mlp(Xtr, Ytr, Xho, Yho, Xall, epochs=40, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 512), torch.nn.GELU(),
                              torch.nn.Linear(512, 512), torch.nn.GELU(),
                              torch.nn.Linear(512, Ytr.shape[1])).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state = 1e9, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr), device='cuda').split(1024):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(net(Xho), Yho).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return torch.cat([net(c) for c in Xall.split(8192)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['lewm', 'dinowm'])
    ap.add_argument('--mlp', action='store_true')
    ap.add_argument('--layers', default=None)
    ap.add_argument('--holdout', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    idx = np.load(J / 'results/layerwise/index.npz')
    cache = J / 'results/layerwise/cache' / args.model
    meta = json.loads((cache / 'meta.json').read_text())
    N = meta['N']
    names = sorted(k[2:] for k in idx.files if k.startswith('y_'))
    Y = np.concatenate([idx[f'y_{n}'][:N] for n in names], 1)
    cols = np.cumsum([0] + [idx[f'y_{n}'].shape[1] for n in names])
    is_tr = idx['is_train'][:N]
    ep = idx['episode'][:N]
    rng = np.random.default_rng(args.seed)
    tr_eps = np.unique(ep[is_tr])
    ho_eps = set(rng.choice(tr_eps, size=int(len(tr_eps) * args.holdout), replace=False).tolist())
    is_ho = np.array([e in ho_eps for e in ep]) & is_tr
    fit = is_tr & ~is_ho
    va = ~is_tr

    dev = 'cuda'
    Yt = torch.tensor(Y, device=dev)
    ym, ys = Yt[is_tr].mean(0), Yt[is_tr].std(0).clamp_min(1e-6)
    Yt = (Yt - ym) / ys
    m = {k: torch.tensor(v, device=dev) for k, v in dict(fit=fit, ho=is_ho, tr=is_tr, va=va).items()}

    layers = sorted(meta['dims'], key=lambda s: (0 if s.startswith('enc') else 1 if s == 'proj' else 2,
                                                 int(re.sub(r'\D', '', s) or 99)))
    if args.layers:
        layers = [l for l in layers if l in args.layers.split(',')]
    out = {'model': args.model, 'targets': names, 'n_fit': int(fit.sum()), 'n_holdout': int(is_ho.sum()),
           'n_val': int(va.sum()), 'layers': {}}
    for L in layers:
        t0 = time.time()
        X = torch.from_numpy(np.load(cache / f'{L}.npy', mmap_mode='r')[:N].astype(np.float32)).to(dev)
        n_zero = int((X.abs().sum(1) == 0).sum())
        if n_zero:  # unwritten/lost rows (e.g. the file was read from another node mid-write)
            raise RuntimeError(f'{L}: {n_zero} all-zero rows in the cache; regenerate it before probing')
        mu, sd = X[m['tr']].mean(0), X[m['tr']].std(0).clamp_min(1e-4)
        X = (X - mu) / sd
        W, a = ridge(X[m['fit']], Yt[m['fit']], X[m['ho']], Yt[m['ho']], X[m['tr']], Yt[m['tr']])
        r2v = r2_per_dim(Yt[m['va']], X[m['va']] @ W).cpu().numpy()
        r2t = r2_per_dim(Yt[m['tr']], X[m['tr']] @ W).cpu().numpy()
        rec = {'dim': int(X.shape[1]), 'alpha': a,
               'ridge_val': {n: float(r2v[cols[i]:cols[i + 1]].mean()) for i, n in enumerate(names)},
               'ridge_train': {n: float(r2t[cols[i]:cols[i + 1]].mean()) for i, n in enumerate(names)}}
        if args.mlp:
            pred = mlp(X[m['fit']], Yt[m['fit']], X[m['ho']], Yt[m['ho']], X[m['va']])
            r2m = r2_per_dim(Yt[m['va']], pred).cpu().numpy()
            rec['mlp_val'] = {n: float(r2m[cols[i]:cols[i + 1]].mean()) for i, n in enumerate(names)}
        rec['seconds'] = time.time() - t0
        out['layers'][L] = rec
        print(f"[probe] {args.model} {L:9s} d={rec['dim']:5d} ({rec['seconds']:.0f}s)  "
              + '  '.join(f"{n}:{rec['ridge_val'][n]:.2f}" for n in names), flush=True)
        del X
        torch.cuda.empty_cache()
    p = J / f'results/layerwise/probes_{args.model}.json'
    p.write_text(json.dumps(out, indent=2))
    print(f'[probe] wrote {p}')


if __name__ == '__main__':
    main()
