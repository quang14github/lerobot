#!/bin/bash
#SBATCH --job-name=delay-test
#SBATCH --partition=physical
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=delay_test_%A_%a.log
# Phase D on Boole's CPU nodes: 4 jobs of one node (8 cores) each, 2 evaluations at a time per node.
# Run cpu_smoke.sbatch first; it explains the Mesa folder. From the root of the checkout:
#
#   sbatch plan/slurm/delay_test.sbatch                                           pass 1
#   PASS=2 ONLY="F200 C75000 C100000" sbatch plan/slurm/delay_test.sbatch         pass 2
#
# Submit the same command again after a failure, the time limit, or when new checkpoints exist: finished
# work is skipped. Results: outputs/precision_study/delay_test/pass1 and pass2 of this checkout.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
STUDIES="${STUDIES:-$HOME/dev/lerobot/outputs/vla_study/studies}"
FED="${FED:-$STUDIES/libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1/train}"
CEN="${CEN:-$STUDIES/libspatial_smolvla_lora_pooled_r200x250x5_bs64_clients/cen-lora-s1000/train}"
MESA="${MESA:-$HOME/mesa-osmesa}/lib/libOSMesa.so.8"
OUT="${OUT:-outputs/precision_study/delay_test}"
PASS="${PASS:-1}"
case "$PASS" in
  1) args=(--out "$OUT/pass1" --n-episodes "${EPISODES:-20}") ;;
  2)
    [ -n "$ONLY" ] || { echo "PASS=2 needs ONLY, e.g. ONLY=\"F200 C75000 C100000\""; exit 1; }
    args=(--out "$OUT/pass2" --n-episodes "${EPISODES:-50}" --videos)
    ;;
  *) echo "PASS must be 1 or 2"; exit 1 ;;
esac
[ -n "$ONLY" ] && args+=(--only $ONLY)
[ -f plan/slurm/delay_test.sbatch ] || { echo "Submit this from the repository root."; exit 1; }
[ -f "$MESA" ] || { echo "$MESA is missing, see cpu_smoke.sbatch"; exit 1; }

source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" # this checkout, not the environment's
unset MUJOCO_EGL_DEVICE_ID
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
cpus=$(nproc) # before OMP_NUM_THREADS is set, which nproc obeys
threads=$((cpus / $(lscpu | sed -n 's/^Thread(s) per core: *//p') / 2))
[ "$threads" -ge 1 ] || threads=1
export OMP_NUM_THREADS=$threads LP_NUM_THREADS=$threads

job="${SLURM_ARRAY_TASK_ID:-0}"
jobs="${SLURM_ARRAY_TASK_COUNT:-1}"
echo "pass $PASS, node $(hostname -s), job $((job + 1)) of $jobs, $threads threads each, commit $(git rev-parse --short HEAD)"
export LD_PRELOAD="$MESA"
pids=()
for half in 0 1; do
  python -u examples/federated/vla_study/delay_test.py run --fed "$FED" --cen "$CEN" "${args[@]}" \
    --shard "$((2 * job + half))/$((2 * jobs))" &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit $code
