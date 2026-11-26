#!/usr/bin/env bash
#SBATCH --job-name=probe_motion
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Failure mode 1 (velocity/acceleration retention), INFERENCE ONLY: linear + MLP
# probes on pretrained LeWM latents vs. rollout horizon. Test run: 2000 clips,
# k=3 took ~2 min; full runs ~10-25 min per env.
# Usage: sbatch -J probe_motion_pusht slurm/probe_motion.sbatch pusht 20
set -euo pipefail
ENVN="$1"; K="$2"
J=/sfs/weka/scratch/qxe3fj/JEPA
export PYTHONPATH=$J/src/stable-worldmodel PYTHONNOUSERSITE=1 STABLEWM_HOME=$J/stablewm_home
nvidia-smi --query-gpu=name --format=csv,noheader
/scratch/qxe3fj/.conda/envs/swm/bin/python $J/scripts/probe_motion_lewm.py "$ENVN" --n-clips 4000 --k "$K" --mlp
