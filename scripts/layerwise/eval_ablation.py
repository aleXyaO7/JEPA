"""PushT planning with a property subspace removed inside LeWM (causal ablation).

Wraps stable-worldmodel's scripts/plan/eval_wm.py (unchanged): the pretrained model is
loaded as usual, then the latent edit
      z' = z - sd * (((z - mu) / sd) @ Q @ Q^T)
(basis from ablation_basis.py) is inserted after the chosen module(s), and the
model continues forward as normal.

Environment variables:
  ABL_BASIS   results/ablation/basis_<site>_<property>.npz
  ABL_MODE    property | random | none    (random = same-size random subspace, control)
  ABL_WHERE   encode | encode+pred         (default encode+pred; proj-site bases only)
              encode      : after the projector -> every encoded latent (context frames
                            AND the goal image) has the subspace removed;
              encode+pred : also after pred_proj -> every predicted latent too, so the
                            whole 192-d latent space the planner works in lacks it.
  Predictor-site bases (basis_pred_KK[_joint]_*.npz) hook the output of predictor block KK
  instead (per-token, or joint over the 3-token window -> needs plan_config.history_len=3).
Remaining CLI args go to eval_wm.py (hydra overrides), e.g.
  python eval_ablation.py --config-name pusht policy=lewm-pusht eval.num_eval=100 ...
"""
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import stable_worldmodel as swm

SWM = Path('/sfs/weka/scratch/qxe3fj/JEPA/src/stable-worldmodel')


class RemoveSubspace(nn.Module):
    def __init__(self, mu, sd, Q):
        super().__init__()
        self.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32).reshape(-1))
        self.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32).reshape(-1))
        self.register_buffer('Q', torch.as_tensor(Q, dtype=torch.float32))

    def forward(self, z):
        zs = (z.float() - self.mu) / self.sd
        return (z.float() - self.sd * ((zs @ self.Q) @ self.Q.T)).to(z.dtype)


class TokenEdit:
    """Forward hook on a predictor block: edit its output x (B, T, 192), then the model
    continues. per-token: same basis on every token, with that token-position's mu/sd.
    joint: basis over the flattened 3-token window (requires T == 3)."""

    def __init__(self, mu, sd, Q, joint, dev):
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.mu, self.sd, self.Q, self.joint = f(mu), f(sd), f(Q), joint
        self.calls = self.edited = 0

    def __call__(self, module, inputs, x):
        B, T, D = x.shape
        self.calls += 1
        if self.mu.device != x.device:            # model is moved to cuda after loading
            self.mu, self.sd, self.Q = self.mu.to(x.device), self.sd.to(x.device), self.Q.to(x.device)
        if self.joint:
            if T != 3:
                # history warm-up: the first plans of an episode see < 3 real frames, so
                # the first rollout windows are shorter; leave those unedited (counted)
                if self.calls % 2000 == 1:
                    print(f'[ablation] joint edit: {self.edited}/{self.calls} predictor calls edited '
                          f'(windows with T<3 skipped)', flush=True)
                return x
            z = x.float().reshape(B, 1, T * D)
            mu, sd = self.mu.reshape(1, 1, -1), self.sd.reshape(1, 1, -1)
        else:
            z, mu, sd = x.float(), self.mu.reshape(-1, D)[:T], self.sd.reshape(-1, D)[:T]
        zs = (z - mu) / sd
        z = z - sd * ((zs @ self.Q) @ self.Q.T)
        self.edited += 1
        return z.reshape(B, T, D).to(x.dtype)


def install(model):
    mode = os.environ.get('ABL_MODE', 'none')
    where = os.environ.get('ABL_WHERE', 'encode+pred')
    if mode == 'none':
        print('[ablation] none (baseline)', flush=True)
        return model
    b = np.load(os.environ['ABL_BASIS'])
    Q = b['Q'] if mode == 'property' else b['Q_random']
    dev = next(model.parameters()).device
    site = str(b['site']) if 'site' in b.files else 'proj'
    if site.startswith('pred_'):
        k = int(site.split('_')[1])               # pred_k = output of predictor block k (1-based)
        joint = bool(b['joint']) if 'joint' in b.files else False
        model._abl_hook = TokenEdit(b['mu'], b['sd'], Q, joint, dev)
        model.predictor.transformer.layers[k - 1].register_forward_hook(model._abl_hook)
        print(f'[ablation] mode={mode} site={site} joint={joint} removed_dims={Q.shape[1]} '
              f"basis={os.environ['ABL_BASIS']}", flush=True)
        return model
    model.projector = nn.Sequential(model.projector, RemoveSubspace(b['mu'], b['sd'], Q)).to(dev)
    if where == 'encode+pred':
        model.pred_proj = nn.Sequential(model.pred_proj, RemoveSubspace(b['mu'], b['sd'], Q)).to(dev)
    print(f"[ablation] mode={mode} where={where} basis={os.environ['ABL_BASIS']} "
          f'removed_dims={Q.shape[1]}', flush=True)
    return model


_orig_load = swm.wm.utils.load_pretrained


def load_pretrained(*a, **k):
    return install(_orig_load(*a, **k))


swm.wm.utils.load_pretrained = load_pretrained

if __name__ == '__main__':
    os.chdir(SWM / 'scripts/plan')
    sys.argv = [str(SWM / 'scripts/plan/eval_wm.py')] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
