#!/usr/bin/env bash
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Layer-wise probing study, stage 1: cache every layer of a FROZEN pretrained
# PushT world model (one forward pass per sample; results/layerwise/index.npz).
# Usage: sbatch -J layerwise_cache_lewm   --time=02:00:00 slurm/layerwise_cache.sbatch lewm
#        sbatch -J layerwise_cache_dinowm --time=03:00:00 slurm/layerwise_cache.sbatch dinowm
# Measured (old fancy-indexed reads): ~16 samples/s -> ~2.5-2.8 h. Reads are now contiguous
# blocks (~60x faster I/O); expect GPU-bound, well under 1 h.
# ~2.5 h (LeWM) and ~2.8 h (DINO-WM) for 149,480 samples. Resume after a timeout with
#   sbatch ... layerwise_cache.sbatch <model> --start <first unwritten sample, multiple of the batch>
set -euo pipefail
M="$1"
J=/sfs/weka/scratch/qxe3fj/JEPA
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "$M" = lewm ]; then
  PYTHONPATH=$J/src/stable-worldmodel STABLEWM_HOME=$J/stablewm_home \
    /scratch/qxe3fj/.conda/envs/swm/bin/python $J/scripts/layerwise/cache_lewm.py "${@:2}"
else
  E=/scratch/qxe3fj/.conda/envs/ts310
  export PATH=$E/bin:$PATH WANDB_MODE=disabled DATASET_DIR=/sfs/weka/scratch/qxe3fj/data
  export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}:$HOME/.mujoco/mujoco210/bin MUJOCO_PY_FORCE_CPU=1 MUJOCO_GL=osmesa
  export PYTHONPATH=$(ls -d $HOME/.cache/torch/hub/facebookresearch_dinov2_* | head -1)
  export HDF5_PLUGIN_PATH=/scratch/qxe3fj/.conda/envs/swm/lib/python3.11/site-packages/hdf5plugin/plugins
  python $J/scripts/layerwise/cache_dinowm.py "${@:2}"
fi
