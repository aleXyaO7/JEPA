#!/usr/bin/env bash
#SBATCH --job-name=distill_lewm
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Distil a pretrained LeWM teacher (frozen) into a 6.5x smaller student, or train
# the same student from scratch (control). 40k steps x batch 128.
# Usage: sbatch -J distill_pusht slurm/distill_lewm.sbatch pusht distill
#        sbatch -J scratch_pusht slurm/distill_lewm.sbatch pusht scratch
set -euo pipefail
ENVN="$1"; MODE="$2"; shift 2
J=/sfs/weka/scratch/qxe3fj/JEPA
export PYTHONPATH=$J/src/stable-worldmodel PYTHONNOUSERSITE=1 STABLEWM_HOME=$J/stablewm_home WANDB_MODE=disabled
nvidia-smi --query-gpu=name --format=csv,noheader
/scratch/qxe3fj/.conda/envs/swm/bin/python $J/scripts/distill_lewm.py "$ENVN" --mode "$MODE" --workers "$SLURM_CPUS_PER_TASK" "$@"
