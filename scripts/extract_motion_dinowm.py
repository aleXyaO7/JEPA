"""Feature extraction for the failure-mode-1 probe on DINO-WM (teacher side).

INFERENCE ONLY (official DINO-WM checkpoints). Runs in the ts310 env; the
probes are then fit by scripts/fit_motion_probes.py (swm env, has sklearn).

Per clip of H + K frames (frameskip from the checkpoint, = 5):
  true    latents: encode(frame_i)                              i = 0..H+K-1
  rollout latents: context frames encoded, then wm.rollout with the
                   ground-truth (normalised, blocked) actions.
DINO-WM latents are 196 DINOv2 patch tokens x 384 + a proprio embedding.
  * visual part: 14x14 patch grid -> 4x4 average pool -> 6144-d -> PCA(512)
    (PCA fit on TRAIN-episode true frames only, applied to everything).
  * proprio part: kept separately. For PushT proprio = agent position AND
    velocity, for PointMaze = qpos + qvel, so it hands velocity to the model
    directly; probes report visual-only and visual+proprio.
Positions (Cartesian, from the dataset state): PushT agent xy + block xy,
Wall agent xy, PointMaze agent xy.

  python extract_motion_dinowm.py <pusht|wall_single|point_maze> [--n-clips 3000] [--k 12]
Output: results/motion_probes/features_dinowm_<env>.npz
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
import hydra

REPO = '/sfs/weka/scratch/qxe3fj/temporal-straightening'
sys.path.insert(0, REPO)
os.chdir(REPO)
from plan import load_model  # noqa: E402

CKPT = '/sfs/weka/scratch/qxe3fj/JEPA/checkpoints/dino_wm/outputs'
POS = {  # env: [(state slice, label)]
    'pusht': [(slice(0, 2), 'agent'), (slice(2, 4), 'block')],
    'wall_single': [(slice(0, 2), 'agent')],
    'point_maze': [(slice(0, 2), 'agent')],
}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=sorted(POS))
    ap.add_argument('--n-clips', type=int, default=3000)
    ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--pca', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='/sfs/weka/scratch/qxe3fj/JEPA/results/motion_probes')
    args = ap.parse_args()

    cfg = OmegaConf.load(f'{CKPT}/{args.env}/hydra.yaml')
    H, FS = int(cfg.num_hist), int(cfg.frameskip)
    T = H + args.k
    span = (T - 1) * FS + 1
    _, dsets = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist,
                                num_pred=cfg.num_pred, frameskip=cfg.frameskip)
    # Use both splits: the probe needs many clips; the world model is frozen.
    clips = []  # (dataset, base index, start offset, traj key)
    for split in ('train', 'valid'):
        sub = dsets[split]
        # Wall/PointMaze give a TrajSubset; PushT gives its train/val datasets directly.
        base = getattr(sub, 'dataset', sub)
        for j, bi in enumerate(getattr(sub, 'indices', range(len(sub)))):
            L = int(base.get_seq_length(bi))
            if L >= span:
                clips.append((base, int(bi), L, f'{split}{bi}'))
    rng = random.Random(args.seed)
    picks = [rng.choice(clips) for _ in range(args.n_clips)]
    picks = [(b, i, rng.randint(0, L - span), key) for b, i, L, key in picks]

    device = torch.device('cuda')
    model = load_model(Path(f'{CKPT}/{args.env}/checkpoints/model_latest.pth'), cfg,
                       cfg.num_action_repeat, device=device)
    model.eval()  # VWorldModel.train() does not return self

    def pool(v):  # (N, 196, 384) -> (N, 6144)
        g = int(round(v.shape[1] ** 0.5))
        v = rearrange(v, 'n (h w) d -> n d h w', h=g, w=g)
        return F.adaptive_avg_pool2d(v.float(), 4).flatten(1)

    VIS, VIS_HAT, PRO, PRO_HAT, POSS, KEYS = [], [], [], [], [], []
    err_t, err_s = [], []
    for b0 in range(0, len(picks), args.batch):
        batch = picks[b0:b0 + args.batch]
        vis, pro, act, st = [], [], [], []
        for base, bi, s, key in batch:
            frames = list(range(s, s + span))
            obs, a, state, _ = base.get_frames(bi, frames)
            vis.append(obs['visual'][::FS])
            pro.append(obs['proprio'][::FS])
            # action block j = the FS env-step actions leaving model frame j
            act.append(rearrange(a[: (T - 1) * FS], '(t f) d -> t (f d)', f=FS))
            st.append(state[::FS])
            KEYS.append(key)
        vis = torch.stack(vis).to(device)
        pro = torch.stack(pro).to(device).float()
        act = torch.stack(act).to(device).float()
        st = torch.stack(st).numpy()
        B = vis.shape[0]

        z_true = model.encode_obs({'visual': vis, 'proprio': pro})        # dict (B,T,196,384),(B,T,P)
        z_obs, _ = model.rollout({'visual': vis[:, :H], 'proprio': pro[:, :H]}, act)
        # rollout returns H context + (T-1-H+1) = T latents in total
        assert z_obs['visual'].shape[1] == T, z_obs['visual'].shape

        # sanity: 1-step prediction with true vs. shuffled action blocks
        perm = torch.randperm(B)
        z1, _ = model.rollout({'visual': vis[:, :H], 'proprio': pro[:, :H]}, act[:, :H])
        z1s, _ = model.rollout({'visual': vis[:, :H], 'proprio': pro[:, :H]}, act[perm, :H])
        tgt = z_true['visual'][:, H]
        err_t.append(((z1['visual'][:, H] - tgt) ** 2).mean((1, 2)).cpu())
        err_s.append(((z1s['visual'][:, H] - tgt) ** 2).mean((1, 2)).cpu())

        VIS.append(pool(z_true['visual'].flatten(0, 1)).view(B, T, -1).half().cpu())
        VIS_HAT.append(pool(z_obs['visual'].flatten(0, 1)).view(B, T, -1).half().cpu())
        PRO.append(z_true['proprio'].float().cpu())
        PRO_HAT.append(z_obs['proprio'].float().cpu())
        POSS.append(np.concatenate([st[..., sl] for sl, _ in POS[args.env]], -1))
        print(f'[extract] {min(b0 + args.batch, len(picks))}/{len(picks)}', flush=True)

    vis, vis_hat = torch.cat(VIS).float(), torch.cat(VIS_HAT).float()
    keys = np.array(KEYS)
    # episode-level split; PCA fit on train-episode true frames only
    uk = np.unique(keys)
    np.random.default_rng(args.seed).shuffle(uk)
    test_keys = set(uk[: max(1, len(uk) // 5)].tolist())
    is_test = np.array([k in test_keys for k in keys])
    Xfit = vis[~is_test].flatten(0, 1).to(device)
    mu = Xfit.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(Xfit - mu, q=args.pca, center=False, niter=4)
    proj = lambda x: ((x.flatten(0, 1).to(device) - mu) @ V).view(*x.shape[:2], -1).cpu().numpy()
    et, es = torch.cat(err_t).mean().item(), torch.cat(err_s).mean().item()
    print(f'[sanity] 1-step visual-latent MSE: true actions {et:.4f} vs shuffled {es:.4f}')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'features_dinowm_{args.env}.npz'
    np.savez_compressed(
        f, Z=proj(vis), Zhat=proj(vis_hat),
        Zp=torch.cat(PRO).numpy(), Zhat_p=torch.cat(PRO_HAT).numpy(),
        P=np.concatenate(POSS).astype(np.float64), episode=keys, is_test=is_test,
        H=H, frameskip=FS, K=args.k, positions=np.array([l for _, l in POS[args.env]]),
        sanity_mse_true_actions=et, sanity_mse_shuffled_actions=es,
    )
    print(f'[extract] wrote {f}')


if __name__ == '__main__':
    main()
