"""Raw-input baseline for the layer-wise probes (no model).

Same samples as the model caches (results/layerwise/index.npz). Pixels are
average-pooled 224x224 -> 16x16 RGB in [0, 1]:
  raw_frame  : frame t only                 (16*16*3 = 768)   -- compare with encoder layers
  raw_window : frames t-10, t-5, t stacked  (3*768  = 2304)   -- compare with predictor layers
A probe on these shows what is linearly decodable from the input itself, so a
layer's R^2 above this line is information the model has made more accessible.
Output: results/layerwise/cache/raw/{raw_frame,raw_window}.npy (float16) + meta.json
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

J = Path('/sfs/weka/scratch/qxe3fj/JEPA')
H5 = J / 'stablewm_home/datasets/pusht_expert_train.h5'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=str(J / 'results/layerwise/index.npz'))
    ap.add_argument('--out', default=str(J / 'results/layerwise/cache/raw'))
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--grid', type=int, default=16)
    args = ap.parse_args()

    rows = np.load(args.index)['rows'][:, :3]
    N, g = len(rows), args.grid
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mf = np.lib.format.open_memmap(out / 'raw_frame.npy', 'w+', np.float16, (N, g * g * 3))
    mw = np.lib.format.open_memmap(out / 'raw_window.npy', 'w+', np.float16, (N, 3 * g * g * 3))
    pix = h5py.File(H5, 'r', rdcc_nbytes=1024 ** 3, rdcc_nslots=10007)['pixels']
    t0 = time.time()
    for b0 in range(0, N, args.batch):
        b1 = min(N, b0 + args.batch)
        flat = rows[b0:b1].reshape(-1)
        lo, hi = int(flat.min()), int(flat.max()) + 1          # contiguous read
        fr = torch.from_numpy(pix[lo:hi][flat - lo]).permute(0, 3, 1, 2).float() / 255.0
        small = F.adaptive_avg_pool2d(fr, g).permute(0, 2, 3, 1).reshape(b1 - b0, 3, -1)
        mw[b0:b1] = small.reshape(b1 - b0, -1).numpy().astype(np.float16)
        mf[b0:b1] = small[:, 2].numpy().astype(np.float16)
        if (b0 // args.batch) % 50 == 0:
            print(f'[cache-raw] {b1}/{N} {b1 / (time.time() - t0):.0f} samples/s', flush=True)
    mf.flush()
    mw.flush()
    meta = {'model': 'raw-pixels', 'N': N, 'grid': g, 'seconds': time.time() - t0,
            'dims': {'raw_frame': g * g * 3, 'raw_window': 3 * g * g * 3}}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print('[cache-raw] done', json.dumps(meta))


if __name__ == '__main__':
    main()
