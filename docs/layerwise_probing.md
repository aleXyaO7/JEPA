# Layer-wise probing: where do LeWM and DINO-WM gain information? (PushT)

Status: **complete for both models.** Sections 1–4 cover LeWM; the DINO-WM results and the comparison follow.

## Setup
- **Model:** LeWM, official PushT checkpoint (18M parameters), frozen. ViT-tiny encoder (12 blocks) →
  projector (the 192-d latent used for planning) → 6-block action-conditioned predictor over a
  3-frame window → predicted next latent.
- **Data:** the PushT expert dataset (`pusht_expert_train.h5`), 18,685 episodes, split **60% / 40% by
  episode** (train / validation; no episode in both). 8 samples per episode → 149,480 samples
  (89,688 train / 59,792 validation). Each sample = frames t−10, t−5, t (the model's context, frameskip 5).
  Index and targets: `results/layerwise/index.npz` (`scripts/layerwise/make_index.py`, seed 0).
- **Method:**
  1. Every layer is cached once from the frozen model (`scripts/layerwise/cache_lewm.py`).
     Encoder layers store CLS + 4×4-pooled patch map; predictor layers store the 3-token window.
  2. A separate **linear (ridge) probe per layer** is fit (`scripts/layerwise/fit_layer_probes.py`), with
     regularisation chosen on 15% of the training episodes.
  3. A 2-layer **MLP probe** is fit as a nonlinear check.
  4. All numbers are **R² on the 40% validation episodes**.
- **Targets** (from the simulator state):
  - positions: agent, block, block angle as sin/cos
  - velocities: agent from the simulator; block and block angular as 5-step differences
  - accelerations: agent and block, as second differences
- **Check:** the cached `proj` latent matches the model's own `LeWM.encode` output exactly (max difference 0.0).

## Linear-probe R² (validation episodes)

| Layer | agent pos | block pos | block angle | agent vel | block vel | block ang. vel | agent acc | block acc |
|---|---|---|---|---|---|---|---|---|
| enc_00 (patch embed) | 0.92 | 0.92 | 0.34 | 0.10 | 0.14 | 0.04 | 0.08 | 0.04 |
| enc_04 | 0.96 | 0.97 | 0.80 | 0.22 | 0.48 | 0.35 | 0.12 | 0.12 |
| enc_08 | 0.97 | 0.99 | 0.94 | 0.28 | 0.57 | 0.51 | 0.16 | 0.17 |
| enc_12 (last encoder block) | 0.99 | 1.00 | 0.98 | 0.34 | 0.61 | 0.58 | 0.19 | 0.19 |
| proj (planning latent, 192-d) | 0.96 | 0.97 | 0.89 | 0.20 | 0.46 | 0.38 | 0.09 | 0.10 |
| pred_00 (3 latents + pos. emb.) | 0.97 | 0.98 | 0.92 | 0.67 | 0.82 | 0.59 | 0.77 | 0.50 |
| pred_01 | 0.97 | 0.98 | 0.94 | 0.79 | 0.83 | 0.62 | 0.86 | 0.52 |
| pred_03 | 0.98 | 0.98 | 0.94 | 0.80 | 0.84 | 0.68 | 0.86 | 0.54 |
| pred_06 (last predictor block) | 0.97 | 0.98 | 0.94 | 0.78 | 0.84 | 0.73 | 0.82 | 0.57 |
| pred_out (predicted next latent) | 0.89 | 0.96 | 0.88 | 0.28 | 0.35 | 0.31 | 0.08 | 0.07 |

All 22 layers, the next-step targets and the MLP-probe numbers are in `results/layerwise/probes_lewm.json`.
MLP probe on pred_06: block velocity **0.97**, block acceleration **0.91**, agent velocity **0.89**. Much of
the motion information is present but not linearly arranged.

## Where each quantity is gained

| Quantity | Largest gain at | Best layer (R²) |
|---|---|---|
| Agent / block position | already at enc_00–enc_04 (+0.02) | enc_11–enc_12 (0.99–1.00) |
| Block angle | encoder, steadily; biggest step enc_02 (+0.16) | enc_12 (0.98) |
| Agent velocity | pred_00 (+0.47), then pred_01 (+0.12) | pred_02 (0.81) |
| Block velocity | pred_00 (+0.36) | pred_05 (0.85) |
| Block angular velocity | pred_00 (+0.20), then gradual across all 6 blocks (0.59 → 0.73) | pred_05 (0.75) |
| Agent acceleration | pred_00 (+0.68), then pred_01 (+0.09) | pred_02 (0.87) |
| Block acceleration | pred_00 (+0.40) | pred_06 (0.57) |

## Takeaways
1. **The encoder extracts static state.** Positions are linearly readable from the patch embedding
   onward; block orientation is built up gradually across the 12 encoder blocks.
2. **Motion is acquired in the predictor.** Most of the jump at pred_00 comes from stacking three frames
   (a linear probe can then take differences between them). The predictor's own blocks add more on top:
   agent velocity and acceleration mostly in the first block, block angular velocity steadily through all six.
3. **Two bottlenecks lose information.**
   - The projector into the 192-d planning latent drops some angle (0.98 → 0.89) and velocity
     (0.61 → 0.46) information compared with the last encoder block.
   - The predicted next latent is a single-frame embedding, so it carries little velocity information.
4. **Block acceleration is the weakest quantity** (best linear R² 0.57, MLP 0.91): it is present, but strongly
   nonlinear in the representation.

## DINO-WM (official PushT checkpoint)
Same 149,480 samples, split, targets and probes. DINO-WM: frozen DINOv2 ViT-S/14 encoder (12 blocks; images
resized to 196 px → 14×14 patches) whose last-layer patch tokens are the latent, plus a 6-block ViT predictor
over 3 frames. Each predictor token is `[visual 384 | proprio emb | action emb]`. Cache: `scripts/layerwise/cache_dinowm.py`.
- **Encoder layers:** CLS + 4×4-pooled patch map of frame t, with DINOv2's final LayerNorm applied, as DINO-WM does.
- **Predictor layers:** the last frame's tokens, 4×4-pooled. These are *not* the full 3-frame window, unlike LeWM's predictor layers.
- **Check:** the cached `enc_12` matches DINO-WM's own `encode_obs` exactly on CPU (0.0); 0.099 on the GPU is numerical noise.

**Linear-probe R² (validation episodes)**

| Layer | agent pos | block pos | block angle | agent vel | block vel | block ang. vel | agent acc | block acc |
|---|---|---|---|---|---|---|---|---|
| enc_00 (patch embed) | 0.91 | 0.92 | 0.37 | 0.11 | 0.15 | 0.06 | 0.07 | 0.03 |
| enc_01 | 0.95 | 0.96 | 0.74 | 0.19 | 0.36 | 0.31 | 0.11 | 0.09 |
| enc_04 | 0.98 | 0.99 | 0.92 | 0.32 | 0.54 | 0.51 | 0.22 | 0.19 |
| enc_08 | 0.99 | 0.99 | 0.97 | 0.39 | 0.62 | 0.60 | 0.28 | 0.24 |
| enc_11 | 0.99 | 0.99 | 0.97 | 0.41 | 0.64 | 0.60 | 0.30 | 0.25 |
| enc_12 (latent) | 0.99 | 0.99 | 0.95 | 0.39 | 0.62 | 0.57 | 0.27 | 0.24 |
| pred_00 (input + pos. emb.) | 1.00* | 0.99 | 0.95 | 1.00* | 0.61 | 0.56 | 0.55* | 0.24 |
| pred_01 | 1.00 | 0.99 | 0.96 | 1.00 | 0.78 | 0.70 | 0.78 | 0.34 |
| pred_02 | 1.00 | 0.99 | 0.97 | 0.99 | 0.82 | 0.76 | 0.75 | 0.39 |
| pred_03 | 1.00 | 0.99 | 0.97 | 0.96 | 0.81 | 0.77 | 0.70 | 0.39 |
| pred_04 | 1.00 | 0.99 | 0.97 | 0.90 | 0.76 | 0.72 | 0.62 | 0.35 |
| pred_06 (last block) | 0.99 | 0.99 | 0.96 | 0.71 | 0.61 | 0.56 | 0.41 | 0.24 |

\* DINO-WM's predictor receives proprio = agent position **and velocity** as input, so agent quantities are
partly given. The **block** columns are the fair comparison with LeWM.
Best MLP probe: block velocity 0.92, block angular velocity 0.92, block acceleration 0.64.

## LeWM vs DINO-WM

| Block quantity | LeWM best linear (layer) | DINO-WM best linear (layer) | LeWM best MLP | DINO-WM best MLP |
|---|---|---|---|---|
| angle | 0.98 (enc_12) | 0.97 (pred_02–04) | | |
| velocity | 0.85 (pred_05) | 0.82 (pred_02) | 0.97 | 0.92 |
| angular velocity | 0.75 (pred_05) | 0.77 (pred_03) | | 0.92 |
| acceleration | **0.57** (pred_06) | 0.39 (pred_02) | **0.91** | 0.64 |

1. **The encoders end up nearly the same,** with near-perfect position and 0.95–0.98 block angle. DINOv2, pretrained
   on general images, gets there faster: block angle is 0.74 after its first block, against 0.49 for LeWM. Its gain is
   concentrated in `enc_01`, whereas LeWM's is spread over blocks 1–4.
2. **Both predictors create the motion information,** but DINO-WM's peaks in its middle blocks (pred_02–03) and **falls
   back** by its last block (block velocity 0.82 → 0.61). Its last block outputs the next frame's DINOv2 features,
   which are a mostly static, single-frame description. LeWM keeps its motion information through all 6 blocks (0.84 at pred_06).
3. **LeWM encodes acceleration much better** (block acceleration 0.57 vs 0.39 linear; 0.91 vs 0.64 MLP).
4. **The predictor features are not defined identically.** LeWM's span all 3 context frames, so part of its jump at
   pred_00 is simply frame stacking. DINO-WM's are the last frame only, so its gain at pred_01 (+0.17 block
   velocity) is computed by the predictor itself.
5. **DINO-WM has no projector bottleneck.** Its latent is the DINOv2 output itself (block angle 0.95), whereas LeWM's
   192-d planning latent drops to 0.89.

## Figures
- `figures/layerwise/layer_r2.png`: validation R² vs layer, per target group, LeWM (left) and DINO-WM (right). Solid lines are the linear probe, dotted the MLP probe.
- `figures/layerwise/layer_gain.png`: R² gain of each layer over the previous one (linear probe), one heatmap per model.
- `figures/layerwise/summary.json`: largest-gain layer and best layer per target.

## Reproduce
```bash
python scripts/layerwise/make_index.py                     # shared 60/40 split + targets
sbatch -J layerwise_cache_lewm --time=00:30:00 slurm/layerwise_cache.sbatch lewm   # ~5 min on A100/A40
sbatch -J layerwise_fit_lewm   --time=00:15:00 slurm/layerwise_fit.sbatch lewm     # ~2 min
sbatch -J layerwise_cache_dinowm --time=00:45:00 slurm/layerwise_cache.sbatch dinowm # ~20 min
sbatch -J layerwise_fit_dinowm   --time=01:00:00 slurm/layerwise_fit.sbatch dinowm   # ~5 min
python scripts/layerwise/plot_layer_probes.py
```

## Run history
The valid runs are **v2**:
- LeWM: jobs 23500388 (cache) and 23500389 (probe fit).
- DINO-WM: jobs 23503799 (cache, 20 min) and 23503800 (probe fit, 5 min).

Earlier attempts are kept in `logs/failed_attempts/` and are **invalid**:
- **LeWM v1** (23334864, 23486906, 23486907): the `proj` and predictor layers were built from the CLS token
  *before* the encoder's final LayerNorm (HuggingFace `hidden_states[-1]`), not from the latent the model
  actually uses (`last_hidden_state`). Encoder layers were unaffected.
- **DINO-WM v1** (23334866, 23334867): three cached layers (enc_00, enc_12, pred_06) lost every write
  after they were read from another node mid-run on the shared filesystem, leaving all-zero rows. This also
  produced a spurious "drop at DINOv2's last layer", which disappears in v2.
  The probe fitter now refuses caches with all-zero rows.

v2 also reads each batch's frames as one contiguous HDF5 block, about 60× faster than scattered reads. That cut
caching from about 2.5 h to about 5 min (LeWM) and 20 min (DINO-WM).
