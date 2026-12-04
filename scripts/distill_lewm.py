"""Distil a pretrained LeWM (teacher, frozen) into a much smaller LeWM student.

The student is the same LeWM class (so the stock planner / eval_wm.py can load
and evaluate it unchanged), with a narrower/shallower ViT encoder and predictor,
but it outputs the SAME 192-d latent space as the teacher. That lets the
teacher's latent space be the distillation target directly, and keeps the
planning objective (latent goal MSE) comparable.

Modes (identical data, steps, optimiser, schedule, seed):
  distill : feature distillation from the frozen teacher
      L_enc  = || S.enc(o_t)                     - T.enc(o_t) ||^2          (all frames)
      L_kd   = || S.pred(T.enc(o_<t), a)         - T.pred(T.enc(o_<t), a) || ^2  (teacher dynamics)
      L_self = || S.pred(S.enc(o_<t), a)         - T.enc(o_t+1) ||^2         (closed loop on own latents)
      L = L_enc + L_kd + L_self
  scratch : the standard LeWM objective on the student alone (no teacher):
      next-latent MSE + 0.09 * SIGReg  (as scripts/train/lewm.py)

Data / preprocessing are exactly the teacher's training pipeline
(scripts/train/lewm.py: ImageNet-normalised 224 px, z-scored action column,
history 3 + 1 prediction, frameskip 5).

  python distill_lewm.py <pusht|tworoom> --mode {distill,scratch} [--steps 40000]
Saves $STABLEWM_HOME/checkpoints/lewm_<env>_student_<mode>/weights.pt + config.json
(loadable as policy=lewm_<env>_student_<mode>), plus training curves.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import OmegaConf

import stable_worldmodel as swm
from stable_worldmodel.wm.loss import SIGReg

TRAIN_DIR = '/sfs/weka/scratch/qxe3fj/JEPA/src/stable-worldmodel/scripts/train'
sys.path.insert(0, TRAIN_DIR)
from lewm import get_column_normalizer, get_img_preprocessor  # noqa: E402

ENVS = {  # env: (teacher checkpoint, dataset, teacher success @ goal 25)
    'pusht': ('lewm-pusht', 'pusht_expert_train.h5'),
    'tworoom': ('lewm-tworooms', 'tworoom.h5'),
}
HIST, NPRED, FRAMESKIP = 3, 1, 5


def student_config(teacher_cfg):
    """Same latent space (192-d) and action interface as the teacher, ~4x fewer params."""
    c = json.loads(json.dumps(teacher_cfg))
    c['encoder'].update(hidden_size=128, num_hidden_layers=6, num_attention_heads=4,
                        intermediate_size=512)
    c['projector'].update(input_dim=128, hidden_dim=512)          # 128 -> 192 latent
    c['predictor'].update(hidden_dim=128, depth=3, heads=4, dim_head=32, mlp_dim=512)
    c['pred_proj'].update(hidden_dim=512)
    return c


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=sorted(ENVS))
    ap.add_argument('--mode', choices=['distill', 'scratch'], required=True)
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=3072)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--ckpt-every', type=int, default=10000)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tname, dname = ENVS[args.env]
    ckroot = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'))
    tcfg = json.loads((ckroot / tname / 'config.json').read_text())
    scfg = student_config(tcfg)
    run = f'lewm_{args.env}_student_{args.mode}'
    if args.seed != 3072:  # first seed keeps the original name; others get a suffix
        run += f'_s{args.seed}'
    out = ckroot / run
    out.mkdir(parents=True, exist_ok=True)
    (out / 'intermediate').mkdir(exist_ok=True)

    # ---- data: identical to the teacher's training pipeline
    ds = swm.data.load_dataset(dname, num_steps=HIST + NPRED, frameskip=FRAMESKIP,
                               keys_to_load=['pixels', 'action'], keys_to_cache=['action'])
    ds.transform = spt.data.transforms.Compose(
        get_img_preprocessor(source='pixels', target='pixels', img_size=224),
        get_column_normalizer(ds, 'action', 'action'))
    g = torch.Generator().manual_seed(args.seed)
    train_set, val_set = spt.data.random_split(ds, lengths=[0.9, 0.1], generator=g)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=True,
        prefetch_factor=3, generator=g)
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(val_set, range(min(len(val_set), 4096))),
        batch_size=args.batch, num_workers=args.workers)

    dev = 'cuda'
    teacher = None
    if args.mode == 'distill':
        teacher = swm.wm.utils.load_pretrained(tname).to(dev).eval()
        teacher.requires_grad_(False)
    student = hydra.utils.instantiate(OmegaConf.create(scfg)).to(dev)
    sigreg = SIGReg(knots=17, num_proj=1024).to(dev) if args.mode == 'scratch' else None
    t_params = n_params(teacher) if teacher is not None else n_params(
        swm.wm.utils.load_pretrained(tname))
    s_params = n_params(student)
    print(f'[distill] env={args.env} mode={args.mode} teacher={tname} '
          f'params teacher={t_params / 1e6:.2f}M student={s_params / 1e6:.2f}M '
          f'({t_params / s_params:.1f}x smaller), train clips={len(train_set)}', flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-3)
    warm = max(1, args.steps // 100)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    def losses(batch, train=True):
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        batch['action'] = torch.nan_to_num(batch['action'], 0.0)
        s_out = student.encode({'pixels': batch['pixels'], 'action': batch['action']})
        zs, a_s = s_out['emb'], s_out['act_emb']
        if args.mode == 'scratch':
            pred = student.predict(zs[:, :HIST], a_s[:, :HIST])
            l_pred = (pred - zs[:, NPRED:]).pow(2).mean()
            l_sig = sigreg(zs.transpose(0, 1))
            return {'loss': l_pred + 0.09 * l_sig, 'pred': l_pred, 'sigreg': l_sig}
        with torch.no_grad():
            t_out = teacher.encode({'pixels': batch['pixels'], 'action': batch['action']})
            zt, a_t = t_out['emb'], t_out['act_emb']
            pt = teacher.predict(zt[:, :HIST], a_t[:, :HIST])
        l_enc = (zs - zt).pow(2).mean()
        l_kd = (student.predict(zt[:, :HIST], a_s[:, :HIST]) - pt).pow(2).mean()
        l_self = (student.predict(zs[:, :HIST], a_s[:, :HIST]) - zt[:, NPRED:]).pow(2).mean()
        return {'loss': l_enc + l_kd + l_self, 'enc': l_enc, 'kd': l_kd, 'self': l_self}

    @torch.no_grad()
    def validate():
        student.eval()
        agg = {}
        for b in val_loader:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for k, v in losses(b).items():
                    agg.setdefault(k, []).append(v.float().item())
        student.train()
        return {k: float(np.mean(v)) for k, v in agg.items()}

    log = []
    step, t0 = 0, time.time()
    student.train()
    while step < args.steps:
        for batch in loader:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                L = losses(batch)
            opt.zero_grad(set_to_none=True)
            L['loss'].backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.log_every == 0:
                rec = {'step': step, 'lr': sched.get_last_lr()[0],
                       **{f'train/{k}': float(v) for k, v in L.items()},
                       'it_per_s': step / (time.time() - t0)}
                if step % (args.log_every * 10) == 0:
                    rec.update({f'val/{k}': v for k, v in validate().items()})
                log.append(rec)
                print(json.dumps(rec), flush=True)
            if step % args.ckpt_every == 0 or step == args.steps:
                torch.save(student.state_dict(), out / 'intermediate' / f'weights_step_{step}.pt')
            if step >= args.steps:
                break

    # Exactly one .pt + config.json at the top level -> load_pretrained(run) works.
    torch.save(student.state_dict(), out / 'weights.pt')
    (out / 'config.json').write_text(json.dumps(scfg, indent=2))
    (out / 'train_log.json').write_text(json.dumps(
        {'args': vars(args), 'teacher': tname, 'teacher_params': t_params,
         'student_params': s_params, 'final_val': validate(), 'log': log}, indent=2))
    print(f'[distill] saved {out}/weights.pt ({(time.time() - t0) / 3600:.2f} h)')


if __name__ == '__main__':
    main()
