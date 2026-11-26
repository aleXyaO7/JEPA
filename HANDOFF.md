# Hand-over: JEPA world-model study (status as of 2026-11-26)

This repository collects the scripts, launchers, logs, results and figures for a study of
**where JEPA-style world models break** and of **distilling them into smaller models**.
Models, datasets and third-party code are *not* in git (size/licensing); their locations on
the UVA HPC cluster are listed in [Off-repo assets](#off-repo-assets).

Models used:
- **DINO-WM**: frozen DINOv2 ViT-S/14 patch features + a ViT predictor; official checkpoints.
- **LeWM**: an end-to-end JEPA (ViT-tiny encoder + predictor, 18M parameters); official checkpoints + 15 we trained.
- **V-JEPA 2 ViT-L**: Meta's video JEPA, which takes no actions; used for IntPhys 2 only.

## Status at a glance

| Study | Status | Where |
|---|---|---|
| 1. Planning inference, 7 model/env pairs × 2 goal distances | done | `README.md`, `results/dinowm`, `results/lewm` |
| 2. Visual-variation stress test (LeWM PushT, TwoRoom) | done | `results/lewm_variation/` |
| 3. V-JEPA 2 on IntPhys 2 (intuitive physics) | done | `results/intphys2/` |
| 4. Trajectory traces + figures (1 success + 1 failure per env) | done | `results/trajectories/`, `figures/trajectories/` |
| 5. LeWM trained on 15 new environments | trained, **not yet evaluated** | checkpoints off-repo |
| 6. Failure mode 1: velocity/acceleration retention probes | done | `results/motion_probes/`, `figures/motion_probes/` |
| 7. Distillation LeWM 18M → 2.8M student (PushT, TwoRoom) | done | `results/lewm/*student*`, `logs/distill_*` |
| 8. **Layer-wise probing, DINO-WM vs LeWM on PushT** | **LeWM done; DINO-WM rerunning** | see [In-progress run](#in-progress-run-layer-wise-probing) |

Research direction (distillation and its three failure modes): [`docs/distillation_direction.md`](docs/distillation_direction.md).

---

## Results

All success rates are over 50 episodes with one seed, so they carry about ±7 points of noise.

### 1. Planning inference (pretrained checkpoints)
The table is in `README.md`. In short: PushT breaks first (DINO-WM 64% → 6% at 2× goal distance;
LeWM 88% → 52%). Navigation tasks are robust. DINO-WM plans open-loop and LeWM replans every few
steps (MPC), so the two models are not directly comparable.

**Cube caveat:** 23 of LeWM Cube's 37 successes occur within the first 5 steps, meaning the goal was
already met. Without those, Cube is about 59%, not 74%.

### 2. Visual variations (LeWM, normal goal distance)
One factor is resampled per run; the goal image is re-rendered in the varied scene. `none` = no change (sanity check).

| PushT | success | | TwoRoom | success |
|---|---|---|---|---|
| none | 84% | | none | 86% |
| background.color | **4%** | | background.color | **22%** |
| agent.shape | **8%** | | agent.color | **32%** |
| block.color | 20% | | wall.color | 54% |
| agent.color | 32% | | agent.speed | 76% |
| goal.color | 34% | | door.color | 82% |
| block.scale | 34% | | target.color | 86% |
| block.shape | 36% | | target.radius | 86% |
| agent.scale | 72% | | agent.radius=12 | result missing; rerun (`slurm/lewm_variation.sbatch`) |

LeWM is highly sensitive to appearance changes that don't affect the task.

### 3. V-JEPA 2 ViT-L on IntPhys 2 (1,012 videos, main split)
Pairwise accuracy is **47–51% at every context length (chance)**, with no consistent split by difficulty
or physical principle. Scoring: `scripts/score_intphys2.py`. It uses only the full-context windows,
because the 2-frame warm-up makes matched pairs tie. Raw losses and scores: `results/intphys2/`.

### 4. Trajectory figures
For every model/env pair: one successful and one failed episode. Each has a filmstrip, the
state-space path with direction arrows, distance to goal, actions, and a GIF. The DINO-WM filmstrips also
show the world model's decoded (imagined) frames. Success rates reproduce the original runs exactly.

### 5. LeWM trained on new environments (100 epochs each)
`ogb_scene, ogb_pointmaze, ogb_antmaze, simple_pointmaze, dmc_{cheetah,walker,hopper,quadruped,finger,ballincup,cartpole,pendulum,acrobot}, cc_{mountaincar,pendulum}`.
- **Data:**
  - OGB Scene uses its scripted expert.
  - AntMaze uses OGBench's expert data, re-rendered with the tracking camera and position-coloured floor.
  - All others use random actions.
- **Not done yet:** planning evaluation configs for these environments.
- **AntMaze:** evaluation must use `camera_name='back'` and `floor.pixel_encoding=1`.

### 6. Failure mode 1: does the model keep velocity/acceleration information during rollout?
Linear probes on the model's 3-latent working window, true frames vs. the model's own rollout.
Retention = rollout R² / true-frame R²:

| | horizon | velocity retention | acceleration retention |
|---|---|---|---|
| LeWM PushT | 100 env steps | 0.73 | 0.71 |
| LeWM Reacher / TwoRoom / Cube | 60–150 | ≈1.0 | ≈1.0 |
| DINO-WM PushT | 60 | 0.86 | (acceleration barely encoded: R² ≈ 0.3) |
| DINO-WM PointMaze | 60 | **0.45** | **0.33** |

- **Where it's lost:** velocity and acceleration are lost faster than position, but only in
  dynamics-heavy settings.
- **Encoding strength:** LeWM's latents encode motion much better than DINO-WM's frozen DINOv2 features (PushT velocity
  R² 0.92 vs 0.67 on true frames).
- **Wall:** DINO-WM Wall is inconclusive, because velocity isn't readable even from true frames.

### 7. Distillation (teacher LeWM 18.0M → student 2.78M, same 192-d latent space)
The student uses the teacher's frozen latents as targets: encoder matching + teacher-predictor matching +
closed-loop next-latent loss. Control = the same student trained from scratch with the LeWM objective.
Both are trained for 40k steps; evaluation uses the same planner as the teacher.

| success (normal / 2× goal) | PushT | TwoRoom |
|---|---|---|
| teacher LeWM 18M | 88 / 52 | 86 / 50 |
| distilled student 2.8M | 80 / **58** | 86 / **56** |
| scratch student 2.8M | 88 / 46 | 88 / 50 |

- **Size:** a 6.5× smaller model matches the teacher at the normal distance.
- **Distillation effect:** at the harder distance the distilled student is best, though the gaps are within noise.

---

## In-progress run: layer-wise probing

**Question:** at which layer does each model gain the most information about the scene state?

**Data:**
- DINO-WM's and LeWM's PushT training sets are the same 18,685 trajectories (identical states and frames).
- Split: 60/40 by episode, with 8 samples per episode, for 149,480 samples in total (index: `results/layerwise/index.npz`).

**Method:** each frozen model runs once per sample, and every layer's output is cached (CLS token + 4×4 pooled
patch map; predictor tokens for predictor layers). Then each layer gets its own ridge and MLP probe.
Results are R² on the 40% validation episodes.

**Targets:**
- position: agent and block position, block angle
- velocity: agent, block, and block angular velocity
- acceleration: agent and block
- the next model step (t+5): agent position, block position, block angle

**LeWM: done.** Results, figures and interpretation are in
[`docs/layerwise_probing_lewm.md`](docs/layerwise_probing_lewm.md) (probes: `results/layerwise/probes_lewm.json`).
In short, the encoder extracts static state (positions immediately; block angle gradually across its 12 blocks), and
velocity and acceleration are acquired in the predictor.

**DINO-WM: rerunning.** Its first cache lost writes in three layers, so those results were deleted (see the doc's
"Run history"). Jobs, in `logs/layerwise_jobs.txt`:

| job | id | expected |
|---|---|---|
| DINO-WM cache v2 | 23503799 | ~15–45 min once started (contiguous reads) |
| DINO-WM probe fit v2 | 23503800 | ~40 min, starts after the cache (`afterok`) |

When both finish, run the plot script (step 3 below); it then draws both models side by side.
**Do not read the cache files while a cache job is still writing them.** On this filesystem that silently
discarded the later writes.

**How to finish:**
1. **Check:** `sacct -j 23503799,23503800 -X -o JobName%30,State,Elapsed`
2. **If a cache job times out:** find the first unwritten row (all-zero rows at the end of
   `results/layerwise/cache/<model>/enc_00.npy`; restart at a multiple of the batch size, 128 for DINO-WM and 256 for LeWM), then
   `sbatch -J layerwise_cache_<model>_resume --time=00:45:00 slurm/layerwise_cache.sbatch <model> --start <row>`
   and resubmit `slurm/layerwise_fit.sbatch <model>` with `--dependency=afterok:<that job>`.
3. **Plot** (CPU, seconds): `python scripts/layerwise/plot_layer_probes.py` → `figures/layerwise/{layer_r2.png, layer_gain.png, summary.json}`.
4. **Sanity:** the first batch of each cache job writes `encode_max_abs_diff` / `enc12_vs_encode_obs_max_abs_diff`
   to `results/layerwise/cache/<model>/meta.json`; these should be ~0. They show the per-layer extraction reproduces the model.

**Throughput:** caching runs at ~16 samples/s, limited by decompressing 100-frame HDF5 chunks to read 3 frames.
Reading whole episodes sequentially would be several times faster if this is rerun.

**Caveat:** DINO-WM's predictor receives the agent's position *and velocity* as an input (proprio), so agent
quantities are partly given in its predictor layers; the block quantities are the clean comparison.

**Cache size:** ~50 GB (`results/layerwise/cache/`, git-ignored). Keep it until the probes are final, because refitting probes is cheap.

---

## Off-repo assets

All paths are on the UVA HPC cluster.

| What | Path |
|---|---|
| This repo | `/sfs/weka/scratch/qxe3fj/JEPA` |
| LeWM official + trained checkpoints, LeWM datasets | `JEPA/stablewm_home/{checkpoints,datasets}` |
| Distilled/scratch students | `JEPA/stablewm_home/checkpoints/lewm_{pusht,tworoom}_student_{distill,scratch}` |
| DINO-WM official checkpoints | `JEPA/checkpoints/dino_wm/outputs/{pusht,wall_single,point_maze}` |
| DINO-WM trained deformable models (Rope, Granular) | `JEPA/checkpoints/trained/dinowm/` |
| V-JEPA 2 (HF weights; native ckpt incl. predictor) | `JEPA/vjepa2-vitl-fpc64-256/`, `JEPA/checkpoints/vjepa2_native/vitl.pt` |
| DINO-WM datasets | `/sfs/weka/scratch/qxe3fj/data/{pusht_noise,wall_single,point_maze,deformable}` |
| OGBench AntMaze + IntPhys 2 raw data | `JEPA/raw_downloads/` |
| stable-worldmodel source (v0.1.1 clone) | `JEPA/src/stable-worldmodel` |
| IntPhys 2 eval code (Meta) | `JEPA/src/IntPhys2` |
| DINO-WM code (temporal-straightening fork) | `/sfs/weka/scratch/qxe3fj/temporal-straightening` |
| Conda envs | `/scratch/qxe3fj/.conda/envs/{swm,ts310,ip2venv}` |

**Environments:**
- `swm`: LeWM, stable-worldmodel (with `PYTHONPATH=JEPA/src/stable-worldmodel`), probes, plotting.
- `ts310`: DINO-WM.
- `ip2venv`: IntPhys 2. It sits on top of `swm` and adds decord and the other IntPhys 2 dependencies.

**Local patches to third-party code** (not in git, re-apply if re-cloning):
- `temporal-straightening/conf/plan_cem.yaml`: duplicate `sweep:` key removed (the copy used is `conf_overrides/plan_cem_fixed.yaml`).
- `src/IntPhys2/prediction_evals/`:
  - `evals/intphys2/utils.py`: dataset paths; `get_cluster()` returns the local cluster.
  - `app/vjepa/modelcustom/default_wrapper.py`: predictor kwargs from the config take precedence (the shipped config raised a TypeError).
  - `evals/intphys2/intphys2_dataset.py`: metadata column `file_name`.

## Gotchas
- **LeWM checkpoints:** need `transformers<5` and `datasets<5`. PyPI stable-worldmodel lacks `.planning`, so import it from the source clone.
- **MuJoCo rendering:** LeWM/OGBench/DMC need `MUJOCO_GL=egl` (GPU node). DINO-WM PointMaze needs `mujoco_py` + MuJoCo 2.1 (`setup_a100.sh`).
- **Wrapper scripts:** Hydra resolves config paths relative to the *wrapper* script. Use an absolute `--config-path` (LeWM) or run `plan.py` via `runpy` (DINO-WM), as `scripts/trace_*.py` do.
- **Reading the PushT h5 from `ts310`:** set `HDF5_PLUGIN_PATH=<swm env>/site-packages/hdf5plugin/plugins`.
- **GPUs:** exclude B200/RTX Pro 6000 (no Blackwell kernels in these torch builds) and V100 (no bf16): `--constraint=a100|a40|a6000`.
- **SLURM:** fair-share for account `raiselab` is low, so queue waits range from minutes to hours.

## Suggested next steps
1. Finish and plot the layer-wise probing (above).
2. Evaluate the 15 newly trained LeWM models; this needs eval configs per env.
3. Failure-mode-1 probes on the velocity-critical new envs (DMC pendulum, cartpole, acrobot) and on the distilled students.
4. Repeat the distillation comparison with more episodes or seeds; the current gaps are within noise.
5. Failure modes 2 (action sensitivity) and 3 (embedding collapse), per `docs/distillation_direction.md`.
