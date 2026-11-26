# Layer-wise probing: where does LeWM gain information? (PushT)

Status: **LeWM complete.** DINO-WM comparison pending (its feature cache is being regenerated; see "Run history").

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

## Figures
- `figures/layerwise/layer_r2.png`: validation R² vs layer, per target group. Solid lines are the linear probe, dotted the MLP probe.
- `figures/layerwise/layer_gain.png`: R² gain of each layer over the previous one (linear probe).
- `figures/layerwise/summary.json`: largest-gain layer and best layer per target.

## Reproduce
```bash
python scripts/layerwise/make_index.py                     # shared 60/40 split + targets
sbatch -J layerwise_cache_lewm --time=00:30:00 slurm/layerwise_cache.sbatch lewm   # ~5 min on A100/A40
sbatch -J layerwise_fit_lewm   --time=00:15:00 slurm/layerwise_fit.sbatch lewm     # ~2 min
python scripts/layerwise/plot_layer_probes.py
```

## Run history
The valid LeWM run is **v2**: jobs 23500388 (cache) and 23500389 (probe fit).

Earlier attempts are kept in `logs/failed_attempts/` and are **invalid**:
- **LeWM v1** (23334864, 23486906, 23486907): the `proj` and predictor layers were built from the CLS token
  *before* the encoder's final LayerNorm (HuggingFace `hidden_states[-1]`), not from the latent the model
  actually uses (`last_hidden_state`). Encoder layers were unaffected.
- **DINO-WM v1** (23334866, 23334867): three cached layers (enc_00, enc_12, pred_06) lost every write
  after they were read from another node mid-run on the shared filesystem, leaving all-zero rows.
  The probe fitter now refuses caches with all-zero rows.

v2 also reads each batch's frames as one contiguous HDF5 block, about 60× faster than scattered reads. That cut
caching from about 2.5 h to about 5 min.
