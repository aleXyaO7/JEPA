#!/usr/bin/env bash
#SBATCH --job-name=probe_motion_dinowm
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Failure mode 1, teacher side (DINO-WM official ckpts), INFERENCE ONLY:
# extract true + rollout latents (ts310 env), then fit the same probes as for
# LeWM (swm env). Usage: sbatch -J probe_motion_dinowm_pusht slurm/probe_motion_dinowm.sbatch pusht 12
set -euo pipefail
ENVN="$1"; K="$2"
J=/sfs/weka/scratch/qxe3fj/JEPA
E=/scratch/qxe3fj/.conda/envs/ts310
nvidia-smi --query-gpu=name --format=csv,noheader
(
  export PATH=$E/bin:$PATH PYTHONNOUSERSITE=1 WANDB_MODE=disabled DATASET_DIR=/sfs/weka/scratch/qxe3fj/data
  export MUJOCO_PY_FORCE_CPU=1 MUJOCO_GL=osmesa LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}:$HOME/.mujoco/mujoco210/bin
  export PYTHONPATH=$(ls -d $HOME/.cache/torch/hub/facebookresearch_dinov2_* | head -1)
  python $J/scripts/extract_motion_dinowm.py "$ENVN" --n-clips 3000 --k "$K"
)
PYTHONPATH=$J/src/stable-worldmodel PYTHONNOUSERSITE=1 /scratch/qxe3fj/.conda/envs/swm/bin/python \
  $J/scripts/fit_motion_probes.py $J/results/motion_probes/features_dinowm_${ENVN}.npz --mlp
