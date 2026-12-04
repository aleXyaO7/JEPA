#!/usr/bin/env bash
#SBATCH --job-name=layerwise_602020
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Layer-wise probes under the 60/20/20 train/val/test protocol (same samples and
# feature caches as the 60/40 study): raw-pixel baseline cache, then linear+MLP
# probes for raw / LeWM / DINO-WM (alpha + early stopping on val, test reported), then figures.
# Then Gram-Schmidt subspace analysis (scripts/layerwise/subspace_probes.py): per layer,
# orthonormal property bases, principal angles, iterative removal of position (then
# velocity) with a matched random-subspace control.
# Expected: raw cache ~5 min, probes ~2 + 5 + 1 min, subspace: LeWM ~10 min, raw ~2 min,
# DINO-WM (11 layers, 6.5k-d, up to 60 removal rounds) ~1-2 h. Limit 3 h.
set -euo pipefail
J=/sfs/weka/scratch/qxe3fj/JEPA
PY=/scratch/qxe3fj/.conda/envs/swm/bin/python
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name --format=csv,noheader
[ -f $J/results/layerwise/cache/raw/meta.json ] || $PY $J/scripts/layerwise/cache_raw.py
for M in raw lewm dinowm; do
  $PY $J/scripts/layerwise/fit_layer_probes.py $M --mlp --index $J/results/layerwise/index_602020.npz --tag 602020
done
$PY $J/scripts/layerwise/plot_layer_probes_602020.py
$PY $J/scripts/layerwise/subspace_probes.py raw
$PY $J/scripts/layerwise/subspace_probes.py lewm
$PY $J/scripts/layerwise/subspace_probes.py dinowm --max-iter 60 \
  --layers enc_00,enc_02,enc_04,enc_06,enc_08,enc_10,enc_12,pred_00,pred_02,pred_04,pred_06
