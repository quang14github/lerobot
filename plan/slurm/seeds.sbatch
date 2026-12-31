#!/bin/bash
#SBATCH --job-name=spatial-seed
#SBATCH --partition=physical-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=spatial_seed_%j.log
# One full LIBERO-Spatial training run with another seed: about 105 GPU-hours on one A100.
# From the root of the checkout, one job per run:
#
#   ARM=federated   SEED=2000 sbatch plan/slurm/seeds.sbatch
#   ARM=centralized SEED=2000 sbatch plan/slurm/seeds.sbatch
#
# Same settings as the seed-1000 runs, and the same split of tasks over clients (PARTITION_SEED=1), so that
# only the randomness of training differs. Never submit the same run twice at a time. Submit it again after
# a failure or the time limit: it continues. Writes only to this checkout's outputs/vla_study/studies.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f plan/slurm/seeds.sbatch ] || { echo "Submit this from the repository root."; exit 1; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "Set SEED, e.g. SEED=2000"; exit 1; }
[ "$SEED" != 1000 ] || { echo "Seed 1000 exists already."; exit 1; }
case "$ARM" in
  federated) export RUN_FEDERATED=1 RUN_CENTRALIZED=0 ;;
  centralized) export RUN_FEDERATED=0 RUN_CENTRALIZED=1 ;;
  *) echo "Set ARM to federated or centralized"; exit 1 ;;
esac

export SEEDS="$SEED" PARTITION_SEEDS="${PARTITION_SEED:-1}" BENCHMARKS=libero_spatial TAG=clients
export ROUNDS=200 LOCAL_STEPS=250 NUM_CLIENTS=5 BATCH_SIZE=64 SAVE_EVERY=20 MIXED_PRECISION=bf16
export CLIENT_WEIGHTING=uniform CLIENT_OPT_STATE=reset CLIENT_EVAL=save # client models every 20 rounds
export NUM_WORKERS=3 CEN_NUM_WORKERS=12 DEVICE=cuda STUDY_ROOT="$PWD/outputs/vla_study"
unset TASKS TRACKIO_PROJECT TRACKIO_SPACE_ID

if [ -z "$DRY_RUN" ]; then
  source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" # this checkout, not the environment's
echo "$ARM, seed $SEED, partition seed $PARTITION_SEEDS, node $(hostname -s), commit $(git rev-parse --short HEAD)"
python examples/federated/vla_study/study.py plan || exit 1
[ -z "$DRY_RUN" ] || exit 0
# exec: Slurm's stop signal then reaches Python, which saves the state.
exec python -u examples/federated/vla_study/study.py run --no-eval
