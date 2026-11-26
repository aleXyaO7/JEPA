#!/usr/bin/env bash
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Layer-wise probing study, stage 2: one linear (ridge) + one MLP probe per
# cached layer; R^2 on the 40% validation episodes. Needs stage 1's cache.
# Usage: sbatch -J layerwise_fit_lewm --time=01:30:00 slurm/layerwise_fit.sbatch lewm
# Estimate: LeWM ~20 min (22 layers), DINO-WM ~40 min (20 layers, 6.5k-d).
set -euo pipefail
M="$1"
J=/sfs/weka/scratch/qxe3fj/JEPA
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/scratch/qxe3fj/.conda/envs/swm/bin/python $J/scripts/layerwise/fit_layer_probes.py "$M" --mlp
