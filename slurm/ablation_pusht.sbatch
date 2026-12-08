#!/usr/bin/env bash
#SBATCH --job-name=ablation_pusht
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:45:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Causal subspace ablation: LeWM PushT planning (CEM MPC, pretrained lewm-pusht) with a
# property's linear subspace removed at one layer (scripts/layerwise/eval_ablation.py),
# bases from scripts/layerwise/ablation_basis.py (results/ablation/basis_*.npz).
#
# CONDS: space-separated "<basis stem>/<mode>/<where>" entries
#   basis stem : e.g. proj_position, pred_05_velocity, pred_05_joint_velocity ("-" for none)
#   mode       : none | property | random (same-size random subspace control)
#   where      : encode | encode+pred (proj bases only; "-" otherwise)
# EXTRA: extra hydra overrides (e.g. "+plan_config.history_len=3", needed by _joint bases)
# OUTTAG: subfolder of results/ablation/eval/
# Each condition x SEEDS x OFFSETS, NEVAL episodes, eval budget = 2 x offset.
set -uo pipefail
J=/sfs/weka/scratch/qxe3fj/JEPA
PY=/scratch/qxe3fj/.conda/envs/swm/bin/python
CONDS="${CONDS:--/none/- proj_position/property/encode+pred proj_position/random/encode+pred proj_position/property/encode}"
SEEDS="${SEEDS:-42 43 44}"
OFFSETS="${OFFSETS:-25 50}"
NEVAL="${NEVAL:-100}"
EXTRA="${EXTRA:-}"
OUT=$J/results/ablation/eval/${OUTTAG:-h1}

unset VIRTUAL_ENV
export PYTHONPATH="$J/src/stable-worldmodel" PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
export STABLEWM_HOME=$J/stablewm_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p "$OUT"
echo "CONDS=$CONDS  EXTRA=$EXTRA  OUT=$OUT"
for C in $CONDS; do
  IFS=/ read -r STEM MODE WHERE <<< "$C"
  export ABL_MODE="$MODE" ABL_WHERE="$WHERE" ABL_BASIS="$J/results/ablation/basis_$STEM.npz"
  for G in $OFFSETS; do for S in $SEEDS; do
    NAME="${STEM}__${MODE}__${WHERE}__offset${G}__seed${S}"
    [ "$MODE" = none ] && NAME="baseline__offset${G}__seed${S}"
    if /usr/bin/grep -q "success_rate" "$OUT/$NAME.log" 2>/dev/null; then echo "skip $NAME (done)"; continue; fi
    echo "===== $NAME ====="
    # shellcheck disable=SC2086
    "$PY" "$J/scripts/layerwise/eval_ablation.py" --config-name pusht policy=lewm-pusht seed="$S" \
      eval.num_eval="$NEVAL" eval.goal_offset_steps="$G" eval.eval_budget=$((2 * G)) \
      output.filename="ablation_${OUTTAG:-h1}_${NAME}.txt" hydra.run.dir="$OUT/$NAME" $EXTRA > "$OUT/$NAME.log" 2>&1
    /usr/bin/grep -E "\[ablation\]|success_rate|Error" "$OUT/$NAME.log" | cut -c1-200
  done; done
done
"$PY" "$J/scripts/layerwise/summarize_ablation.py" "$OUT"
