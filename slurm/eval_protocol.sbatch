#!/usr/bin/env bash
#SBATCH --account=raiselab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/sfs/weka/scratch/qxe3fj/JEPA/logs/%x_%j.out
#
# Standard evaluation protocol for the paper (INFERENCE ONLY): stock eval_wm.py
# (CEM-MPC), every model on the SAME start/goal sets:
#   eval seeds 42 43 44  x  goal offsets 25 50 (budget 2x)  x  100 episodes each.
# Usage: sbatch -J evalp_<policy> slurm/eval_protocol.sbatch <pusht|tworoom|reacher|cube> <policy>
#   <policy> = checkpoint under $STABLEWM_HOME/checkpoints (e.g. lewm-pusht,
#   lewm_pusht_student_distill_s3073). Override with SEEDS / OFFSETS / NUM_EVAL.
# Measured (old protocol): ~4-5 min per 50 episodes x 2 offsets -> ~30-45 min here.
set -uo pipefail
ENVN="$1"; POLICY="$2"; shift 2
SEEDS="${SEEDS:-42 43 44}"; OFFSETS="${OFFSETS:-25 50}"; NUM_EVAL="${NUM_EVAL:-100}"
J=/sfs/weka/scratch/qxe3fj/JEPA
SWM=$J/src/stable-worldmodel
case "$ENVN" in
  pusht) CFG=pusht; EXTRA=() ;;
  tworoom) CFG=tworoom; EXTRA=() ;;
  reacher) CFG=reacher; EXTRA=(eval.dataset_name=reacher.h5) ;;
  cube) CFG=cube; EXTRA=() ;;
  *) echo "unknown env $ENVN"; exit 1 ;;
esac
unset VIRTUAL_ENV
export PYTHONPATH="$SWM" PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
export STABLEWM_HOME=$J/stablewm_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd "$SWM/scripts/plan"
nvidia-smi --query-gpu=name --format=csv,noheader
for S in $SEEDS; do for G in $OFFSETS; do
  OUT=$J/results/eval_protocol/$ENVN/$POLICY/seed${S}_offset${G}
  echo "===== $ENVN $POLICY seed=$S offset=$G n=$NUM_EVAL ====="
  /scratch/qxe3fj/.conda/envs/swm/bin/python eval_wm.py --config-name "$CFG" policy="$POLICY" \
    seed="$S" eval.num_eval="$NUM_EVAL" eval.goal_offset_steps="$G" eval.eval_budget=$((2*G)) \
    output.filename="evalp_${ENVN}_${POLICY}_seed${S}_offset${G}.txt" \
    hydra.run.dir="$OUT" "${EXTRA[@]}" "$@" 2>&1 | /usr/bin/grep -E "success_rate|Error|error" | head -3
done; done
