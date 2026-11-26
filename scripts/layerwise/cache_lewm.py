"""Cache every layer of the frozen pretrained LeWM (PushT) for layer-wise probing.

One forward pass per sample (frames t-10, t-5, t from results/layerwise/index.npz);
afterwards probes train on the cached arrays without touching the model again.

Layers (feature per sample, float16):
  enc_00 .. enc_12  ViT-tiny embeddings + 12 blocks (raw block outputs, before the
                    encoder's final LayerNorm), frame t:
                    [CLS, 4x4 average-pooled patch grid] = 17 x 192 = 3264
  proj              projector(CLS) = the 192-d latent the planner uses
  pred_00           predictor input (3 latents + positional emb), 3 x 192 = 576
  pred_01..pred_06  predictor blocks (action-conditioned), 3 tokens x 192 = 576
  pred_out          pred_proj(last token) = predicted next latent, 192
Output: results/layerwise/cache/lewm/<layer>.npy  (N, D) float16, N = index size
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

import stable_worldmodel as swm

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
H5 = J / 'stablewm_home/datasets/pusht_expert_train.h5'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cls_grid(h, grid=4):
    """(B, 1+P, D) -> (B, 17*D): CLS + grid x grid average-pooled patch map."""
    cls, p = h[:, 0], h[:, 1:]
    g = int(round(p.shape[1] ** 0.5))
    p = F.adaptive_avg_pool2d(rearrange(p, 'b (h w) d -> b d h w', h=g, w=g).float(), grid)
    return torch.cat([cls.float(), p.flatten(2).transpose(1, 2).flatten(1)], 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=str(J / 'results/layerwise/index.npz'))
    ap.add_argument('--out', default=str(J / 'results/layerwise/cache/lewm'))
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--start', type=int, default=0,
                    help='resume: reopen existing cache files and continue from this sample')
    ap.add_argument('--limit', type=int, default=None, help='first N samples only (testing)')
    args = ap.parse_args()

    idx = np.load(args.index)
    rows = idx['rows'][:, :3]                                      # t-10, t-5, t
    N = len(rows) if args.limit is None else min(args.limit, len(rows))
    a_mu = np.tile(idx['action_mean'], 5).astype(np.float32)
    a_sd = np.tile(idx['action_std'], 5).astype(np.float32)
    acts = (idx['act_blocks'][:N] - a_mu) / a_sd                   # (N, 3, 10), planner's normalisation

    model = swm.wm.utils.load_pretrained('lewm-pusht').cuda().eval()
    pred = model.predictor
    D = model.encoder.config.hidden_size
    nblk = model.encoder.config.num_hidden_layers
    dims = {**{f'enc_{i:02d}': 17 * D for i in range(nblk + 1)}, 'proj': 192,
            **{f'pred_{i:02d}': 3 * 192 for i in range(len(pred.transformer.layers) + 1)},
            'pred_out': 192}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = 'r+' if args.start > 0 else 'w+'
    mm = {k: (np.lib.format.open_memmap(out / f'{k}.npy', mode='r+') if mode == 'r+' else
              np.lib.format.open_memmap(out / f'{k}.npy', 'w+', np.float16, (N, d)))
          for k, d in dims.items()}

    blk_out = []
    hooks = [b.register_forward_hook(lambda m, i, o: blk_out.append(o)) for b in pred.transformer.layers]

    h5 = h5py.File(H5, 'r', rdcc_nbytes=1024 ** 3, rdcc_nslots=10007)
    pix_ds = h5['pixels']
    t0, check = time.time(), {}
    for b0 in range(args.start, N, args.batch):
        b1 = min(N, b0 + args.batch)
        r = rows[b0:b1]
        flat = r.reshape(-1)
        # One contiguous block read (~60x faster than h5py fancy indexing on
        # this chunked/compressed file), then pick the needed frames in memory.
        lo, hi = int(flat.min()), int(flat.max()) + 1
        frames = pix_ds[lo:hi][flat - lo]                      # (B*3, 224, 224, 3)
        x = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN.cuda()) / STD.cuda()
        B = b1 - b0

        enc_out = model.encoder(x, interpolate_pos_encoding=True, output_hidden_states=True)
        hs = enc_out.hidden_states      # NB: hidden_states[-1] is BEFORE the final LayerNorm
        hs_t = [h.view(B, 3, *h.shape[1:])[:, 2] for h in hs]           # frame t
        for i, h in enumerate(hs_t):
            mm[f'enc_{i:02d}'][b0:b1] = cls_grid(h).half().cpu().numpy()
        # The model's latent uses the post-LayerNorm CLS (last_hidden_state), as in LeWM.encode
        emb = model.projector(enc_out.last_hidden_state[:, 0]).view(B, 3, -1)   # (B, 3, 192)
        mm['proj'][b0:b1] = emb[:, 2].half().cpu().numpy()

        a = torch.from_numpy(acts[b0:b1]).cuda()
        a_emb = model.action_encoder(a)
        blk_out.clear()
        x_in = emb + pred.pos_embedding[:, :3]
        mm['pred_00'][b0:b1] = x_in.flatten(1).half().cpu().numpy()
        nxt = model.predict(emb, a_emb)[:, -1]                           # runs predictor + pred_proj
        for i, o in enumerate(blk_out, 1):
            mm[f'pred_{i:02d}'][b0:b1] = o.flatten(1).half().cpu().numpy()
        mm['pred_out'][b0:b1] = nxt.half().cpu().numpy()

        if b0 == args.start:   # sanity: our pieces reproduce the model's own encode()
            ref = model.encode({'pixels': x.view(B, 3, *x.shape[1:])})['emb']
            check['encode_max_abs_diff'] = float((ref - emb).abs().max())
        if (b0 // args.batch) % 50 == 0:
            el = time.time() - t0
            rate = (b1 - args.start) / el
            print(f'[cache-lewm] {b1}/{N}  {rate:.0f} samples/s  eta {(N - b1) / rate / 60:.1f} min', flush=True)
    for hk in hooks:
        hk.remove()
    for m in mm.values():
        m.flush()
    meta = {'model': 'lewm-pusht', 'N': N, 'dims': dims, 'seconds': time.time() - t0, **check}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print('[cache-lewm] done', json.dumps(meta))


if __name__ == '__main__':
    main()
