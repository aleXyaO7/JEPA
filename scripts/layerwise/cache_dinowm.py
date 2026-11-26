"""Cache every layer of the frozen official DINO-WM (PushT) for layer-wise probing.

Same samples as cache_lewm.py (results/layerwise/index.npz): frames t-10, t-5, t.
Inputs are prepared exactly like DINO-WM's PushT dataset: pixels /255 ->
Resize/CenterCrop 224 -> Normalize(0.5, 0.5); actions = relative actions
(already /100 in the shared file) z-scored with DINO-WM's ACTION_MEAN/STD;
proprio = [agent x, y, vx, vy] z-scored with PROPRIO_MEAN/STD.

Layers (float16):
  enc_00            DINOv2 ViT-S/14 patch embedding + pos (tokens before block 1)
  enc_01 .. enc_12  DINOv2 blocks (final LayerNorm applied, as DINO-WM does for
                    its latent), frame t: [CLS, 4x4 pooled 16x16 patch grid] = 17 x 384
  pred_00           predictor input: [visual 384 | proprio emb | action emb] per
                    patch, + positional emb; last frame's tokens, 4x4 pooled
  pred_01..pred_06  predictor blocks (LayerNorm'd, as returned by the model),
                    last frame's tokens 4x4 pooled = 16 x (384 + proprio + action)
NOTE: the predictor sees proprio = agent position AND velocity as input, so
agent-velocity targets are partly given in pred_* layers; block quantities are not.
Run in the ts310 env with HDF5_PLUGIN_PATH pointing at hdf5plugin's plugins dir.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf

REPO = '/sfs/weka/scratch/qxe3fj/temporal-straightening'
sys.path.insert(0, REPO)
os.chdir(REPO)
from plan import load_model  # noqa: E402
from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD  # noqa: E402
from datasets.img_transforms import default_transform  # noqa: E402

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
H5 = J / 'stablewm_home/datasets/pusht_expert_train.h5'
CKPT = J / 'checkpoints/dino_wm/outputs/pusht'


def grid_pool(p, grid=4):
    """(B, P, D) patch tokens -> (B, grid*grid*D)."""
    g = int(round(p.shape[1] ** 0.5))
    p = F.adaptive_avg_pool2d(rearrange(p, 'b (h w) d -> b d h w', h=g, w=g).float(), grid)
    return p.flatten(2).transpose(1, 2).flatten(1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=str(J / 'results/layerwise/index.npz'))
    ap.add_argument('--out', default=str(J / 'results/layerwise/cache/dinowm'))
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--start', type=int, default=0,
                    help='resume: reopen existing cache files and continue from this sample')
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    idx = np.load(args.index)
    rows = idx['rows'][:, :3]
    N = len(rows) if args.limit is None else min(args.limit, len(rows))
    am, asd = ACTION_MEAN.numpy(), ACTION_STD.numpy()
    acts = ((idx['act_blocks'][:N].reshape(N, 3, 5, 2) - am) / asd).reshape(N, 3, 10).astype(np.float32)

    cfg = OmegaConf.load(CKPT / 'hydra.yaml')
    model = load_model(CKPT / 'checkpoints/model_latest.pth', cfg, cfg.num_action_repeat, device='cuda')
    model.eval()
    vit = model.encoder.base_model
    tf = default_transform(224)
    npred = len(model.predictor.transformer.layers)

    h5 = h5py.File(H5, 'r', rdcc_nbytes=1024 ** 3, rdcc_nslots=10007)
    pix_ds, state_ds = h5['pixels'], h5['state']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mm, dims = {}, {}
    t0, check = time.time(), {}
    for b0 in range(args.start, N, args.batch):
        b1 = min(N, b0 + args.batch)
        B = b1 - b0
        flat = rows[b0:b1].reshape(-1)
        order = np.argsort(flat)
        uniq, inv = np.unique(flat[order], return_inverse=True)
        sel = inv[np.argsort(order)]
        frames = pix_ds[uniq][sel]                                     # (B*3, 224, 224, 3)
        st = state_ds[uniq][sel].reshape(B, 3, -1)
        x = tf(torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float() / 255.0)
        prop = (torch.from_numpy(st[..., [0, 1, 5, 6]]).float() - PROPRIO_MEAN) / PROPRIO_STD

        feats = {}
        xe = model.encoder_transform(x) if hasattr(model, 'encoder_transform') else x
        tok0 = vit.prepare_tokens_with_masks(xe)                         # (B*3, 1+P, 384)
        feats['enc_00'] = torch.cat([tok0[:, 0].float(), grid_pool(tok0[:, 1:])], 1)
        inter = vit.get_intermediate_layers(xe, n=vit.n_blocks, return_class_token=True, norm=True)
        for i, (patch, cls) in enumerate(inter, 1):
            feats[f'enc_{i:02d}'] = torch.cat([cls.float(), grid_pool(patch)], 1)
        feats = {k: v.view(B, 3, -1)[:, 2] for k, v in feats.items()}   # frame t

        obs = {'visual': x.view(B, 3, *x.shape[1:]), 'proprio': prop.cuda()}
        z = model.encode(obs, torch.from_numpy(acts[b0:b1]).cuda())       # (B, 3, P, 384+p+a)
        if b0 == args.start:   # sanity: DINOv2 last normed layer == DINO-WM's visual latent
            zv = model.encode_obs(obs)['visual']
            last = inter[-1][0].view(B, 3, *inter[-1][0].shape[1:])
            check['enc12_vs_encode_obs_max_abs_diff'] = float((zv - last).abs().max())
        P = z.shape[2]
        zin = rearrange(z, 'b t p d -> b (t p) d')
        zin = zin + model.predictor.pos_embedding[:, :zin.shape[1]]
        outz, inter_p = model.predictor.transformer(zin, return_intermediates=True)
        for i, h in enumerate([zin] + list(inter_p)):
            feats[f'pred_{i:02d}'] = grid_pool(h[:, -P:])                # last frame's tokens

        if not mm:
            for k, v in feats.items():
                dims[k] = v.shape[1]
                mm[k] = (np.lib.format.open_memmap(out / f'{k}.npy', mode='r+') if args.start > 0 else
                         np.lib.format.open_memmap(out / f'{k}.npy', 'w+', np.float16, (N, v.shape[1])))
        for k, v in feats.items():
            mm[k][b0:b1] = v.half().cpu().numpy()
        if (b0 // args.batch) % 50 == 0:
            el = time.time() - t0
            rate = (b1 - args.start) / el
            print(f'[cache-dinowm] {b1}/{N}  {rate:.0f} samples/s  eta {(N - b1) / rate / 60:.1f} min', flush=True)
    for m in mm.values():
        m.flush()
    meta = {'model': 'dinowm-pusht', 'N': N, 'dims': dims, 'n_pred_layers': npred,
            'seconds': time.time() - t0, **check}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print('[cache-dinowm] done', json.dumps(meta))


if __name__ == '__main__':
    main()
