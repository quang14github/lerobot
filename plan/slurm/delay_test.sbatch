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
#   PASS=clients sbatch plan/slurm/delay_test.sbatch                              client test (client_test.py)
#   PASS=early sbatch plan/slurm/delay_test.sbatch         after early_centralized.sbatch; STEPS="500 1000" adds more
#
# Submit the same command again after a failure, the time limit, or when new checkpoints exist: finished
# work is skipped. Results: outputs/precision_study/delay_test/{pass1,pass2,clients,early} of this checkout.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
STUDIES="${STUDIES:-$HOME/dev/lerobot/outputs/vla_study/studies}"
FED="${FED:-$STUDIES/libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1/train}"
CEN="${CEN:-$STUDIES/libspatial_smolvla_lora_pooled_r200x250x5_bs64_clients/cen-lora-s1000/train}"
MESA="${MESA:-$HOME/mesa-osmesa}/lib/libOSMesa.so.8"
OUT="${OUT:-outputs/precision_study/delay_test}"
PASS="${PASS:-1}"
script=delay_test.py
case "$PASS" in
  1) args=(--out "$OUT/pass1" --n-episodes "${EPISODES:-20}") ;;
  2)
    [ -n "$ONLY" ] || { echo "PASS=2 needs ONLY, e.g. ONLY=\"F200 C75000 C100000\""; exit 1; }
    args=(--out "$OUT/pass2" --n-episodes "${EPISODES:-50}" --videos)
    ;;
  clients)
    [ -z "$ONLY" ] || { echo "PASS=clients takes ROUNDS, not ONLY"; exit 1; }
    script=client_test.py
    args=(--out "$OUT/clients" --n-episodes "${EPISODES:-20}" --rounds ${ROUNDS:-60 100})
    ;;
  early)
    [ -z "$ONLY" ] || { echo "PASS=early takes STEPS, not ONLY"; exit 1; }
    script=early_centralized.py
    EARLY="${EARLY:-$PWD/outputs/vla_study/studies/libspatial_smolvla_lora_pooled_r200x250x5_bs64_early/cen-lora-s1000/train}"
    args=(--train "$EARLY" --out "$OUT/early" --n-episodes "${EPISODES:-20}")
    args+=(--steps ${STEPS:-2500 5000 7500 10000 15000 20000 25000})
    ;;
  *) echo "PASS must be 1, 2, clients or early"; exit 1 ;;
esac
command=(run --fed "$FED")
[ "$script" = delay_test.py ] && command+=(--cen "$CEN")
[ "$script" = early_centralized.py ] && command=(eval)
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
code=0
if [ "$script" = client_test.py ] && [ "$job" = 0 ]; then # no simulator, a few minutes: are the saved clients what we think?
  python -u examples/federated/vla_study/client_test.py weights --fed "$FED" || code=1
fi
export LD_PRELOAD="$MESA"
pids=()
for half in 0 1; do
  python -u examples/federated/vla_study/"$script" "${command[@]}" "${args[@]}" \
    --shard "$((2 * job + half))/$((2 * jobs))" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit $code
