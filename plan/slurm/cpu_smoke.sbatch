#!/bin/bash
#SBATCH --job-name=cpu-eval-smoke
#SBATCH --partition=physical
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=cpu_smoke_%j.log
# Can a CPU node run the delay test's evaluations, and how fast? (On `physical`, 16 CPUs are 8 cores.)
#
# Once, on the login node: the CPU nodes have no OpenGL library, so put Mesa in a folder of its own.
# The lerobot environment is not changed.
#
#   ~/miniforge3/bin/conda create -y -p ~/mesa-osmesa -c conda-forge --override-channels "mesalib=25.0.5"
#
# Then, from the root of the checkout to test:
#
#   sbatch plan/slurm/cpu_smoke.sbatch
#
# Runs the same 2 episodes of the round-200 federated checkpoint twice at the same time, with half the
# cores each: that gives the speed of a busy node, and shows whether results repeat. Writes only to a new
# folder, outputs/precision_study/cpu_smoke_<job id>.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
MAIN_REPO="${MAIN_REPO:-$HOME/dev/lerobot}" # the checkout whose outputs/ holds the runs
FED_RUN=libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1
CHECKPOINT="${CHECKPOINT:-$MAIN_REPO/outputs/vla_study/studies/$FED_RUN/train/checkpoints/000200/pretrained_model}"
MESA="${MESA:-$HOME/mesa-osmesa}/lib/libOSMesa.so.8"
OUT="outputs/precision_study/cpu_smoke_${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
[ -f plan/slurm/cpu_smoke.sbatch ] || { echo "Submit this from the repository root."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists already."; exit 1; }
[ -f "$MESA" ] || { echo "$MESA is missing: run the conda command at the top of this script first."; exit 1; }
[ -d "$CHECKPOINT" ] || { echo "No checkpoint at $CHECKPOINT"; exit 1; }
mkdir -p "$OUT"

source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
# The environment's lerobot is an editable install of another checkout: put this one first.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset MUJOCO_EGL_DEVICE_ID
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
# Two evaluations share the cores; a core counts as two CPUs where hyperthreads are on.
cpus=$(nproc) # before OMP_NUM_THREADS is set, which nproc obeys
threads=$((cpus / $(lscpu | sed -n 's/^Thread(s) per core: *//p') / 2))
[ "$threads" -ge 1 ] || threads=1
export OMP_NUM_THREADS=$threads LP_NUM_THREADS=$threads

echo "node $(hostname -s), $cpus CPUs, $threads threads per evaluation, commit $(git rev-parse --short HEAD)"
echo "$(lscpu | sed -n 's/^Model name: *//p'), output $OUT"
python -c "import lerobot; print('lerobot from', lerobot.__file__)"

for copy in a b; do
  LD_PRELOAD="$MESA" python examples/federated/vla_study/eval_run.py --checkpoint "$CHECKPOINT" \
    --benchmark libero_spatial --tasks libero_spatial_6 --n-episodes 2 --batch-size 1 --device cpu \
    --episode-log --seed-per-episode --out "$OUT/$copy" >"$OUT/$copy.log" 2>&1 &
done
wait

python - "$OUT" <<'PY'
import json, pathlib, sys

out, seen = pathlib.Path(sys.argv[1]), []
for copy in ("a", "b"):
    try:
        rows = [json.loads(x) for x in (out / copy / "episodes.jsonl").read_text().splitlines()]
        timing = json.loads((out / copy / "result.json").read_text())["timing"]
    except OSError:
        print(f"evaluation {copy} FAILED, the end of its log:")
        print("\n".join((out / f"{copy}.log").read_text().splitlines()[-25:]))
        continue
    steps = sum(r["steps"] for r in rows)
    seen.append([(r["success"], r["steps"], r["final"]["horizontal_distance"]) for r in rows])
    print(f"evaluation {copy}: {seen[-1]}, {steps / timing['rollout_s']:.2f} steps/s")
if len(seen) < 2:
    raise SystemExit("CPU smoke test: FAIL")
print("both copies identical:", "yes" if seen[0] == seen[1] else "NO")
print("CPU smoke test: PASS")
PY
