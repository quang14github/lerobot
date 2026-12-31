#!/bin/bash
#SBATCH --job-name=early-centralized
#SBATCH --partition=physical-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=early_centralized_%j.log
# The first 25,000 steps of the centralized LIBERO-Spatial run again, saving every 500 steps.
# About 11 GPU-hours on one A100 and 8.5 GB of checkpoints. From the root of the checkout:
#
#   sbatch plan/slurm/early_centralized.sbatch
#
# It stops by itself after step 25,000, and at its first checkpoint (about 12 minutes) if its settings are
# not those of the old run. Submit it again to continue after a failure. Writes only to this checkout, in
# outputs/vla_study/studies/libspatial_smolvla_lora_pooled_r200x250x5_bs64_early.
# Then evaluate on the CPU nodes: PASS=early sbatch plan/slurm/delay_test.sbatch

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f plan/slurm/early_centralized.sbatch ] || { echo "Submit this from the repository root."; exit 1; }
STUDIES="${STUDIES:-$HOME/dev/lerobot/outputs/vla_study/studies}"
CEN="${CEN:-$STUDIES/libspatial_smolvla_lora_pooled_r200x250x5_bs64_clients/cen-lora-s1000/train}"

source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" # this checkout, not the environment's
export STUDY_ROOT="$PWD/outputs/vla_study" CEN_NUM_WORKERS=12 # the other settings are fixed in the script
unset TRACKIO_PROJECT TRACKIO_SPACE_ID

echo "node $(hostname -s), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
# exec: Slurm's stop signal at the time limit then reaches Python, which saves the state.
exec python -u examples/federated/vla_study/early_centralized.py train --like "$CEN"
