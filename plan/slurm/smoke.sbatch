#!/bin/bash
#SBATCH --job-name=precision-smoke
#SBATCH --partition=physical-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=precision_smoke_%j.log
# Phase B smoke test. Submit from the root of the checkout to test:
#
#   sbatch plan/slurm/smoke.sbatch
#
# 1. lists the runs on this machine (reads only);
# 2. trains 2 federated rounds of 3 steps and evaluates the result;
# 3. evaluates 2 episodes of the round-200 federated checkpoint.
# Everything is written to a new folder, outputs/precision_study/smoke_<job id>. The code comes from
# this checkout, the Python environment is only used, not changed.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
MAIN_REPO="${MAIN_REPO:-$HOME/dev/lerobot}" # the checkout whose outputs/ holds the runs
FED_RUN=libspatial_smolvla_lora_taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1
CHECKPOINT="${CHECKPOINT:-$MAIN_REPO/outputs/vla_study/studies/$FED_RUN/train/checkpoints/000200/pretrained_model}"
OUT="outputs/precision_study/smoke_${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
[ -f plan/slurm/smoke.sbatch ] || { echo "Submit this from the repository root."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists already."; exit 1; }
mkdir -p "$OUT"

source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
# The environment's lerobot is an editable install of another checkout: put this one first.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# sbatch passes on the submitting shell's variables. Drop the study's settings (~/vla_env.sh).
unset ROUNDS LOCAL_STEPS NUM_CLIENTS BATCH_SIZE SAVE_EVERY SEEDS PARTITION_SEEDS BENCHMARKS TASKS TAG \
  RUN_FEDERATED RUN_CENTRALIZED NUM_WORKERS CEN_NUM_WORKERS CLIENT_WEIGHTING CLIENT_OPT_STATE \
  DEVICE EVAL_DEVICE EVAL_EPISODES EVAL_SEED CLIENT_EVAL CLIENT_EVAL_EPISODES STUDY_ROOT \
  TRACKIO_PROJECT TRACKIO_SPACE_ID

echo "host $(hostname), commit $(git rev-parse --short HEAD), output $OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python - <<'PY' || exit 1
import lerobot, pathlib, torch
path = pathlib.Path(lerobot.__file__).resolve()
print("lerobot from", path, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
raise SystemExit(0 if path.is_relative_to(pathlib.Path.cwd() / "src") and torch.cuda.is_available() else 1)
PY

# LIBERO renders through EGL. Which EGL device works differs between nodes (on gpu0 only Mesa's, number
# 2), so try them. robosuite refuses a device number that is not in CUDA_VISIBLE_DEVICES, so that has
# to be unset, which is only safe when this job cannot see anyone else's GPU.
# SMOKE_GL=glx skips this, to try the script on a WSL laptop.
unset MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
if [ -n "$SMOKE_GL" ]; then
  export MUJOCO_GL="$SMOKE_GL"
else
  [ "$(nvidia-smi -L | wc -l)" = 1 ] || { echo "More than one GPU is visible, stopping."; exit 1; }
  unset CUDA_VISIBLE_DEVICES
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  for id in 0 1 2 3 4 5 6 7; do
    if MUJOCO_EGL_DEVICE_ID=$id timeout 60 python -c "
from robosuite.renderers.context.egl_context import EGLGLContext
from OpenGL import GL
EGLGLContext(64, 64).make_current()
print('EGL device $id:', GL.glGetString(GL.GL_RENDERER).decode())" 2>>"$OUT/egl_probe.log"; then
      export MUJOCO_EGL_DEVICE_ID=$id
      break
    fi
  done
  [ -n "$MUJOCO_EGL_DEVICE_ID" ] || { echo "No EGL device works, see $OUT/egl_probe.log"; exit 1; }
fi

echo "== 1. runs on this machine"
python plan/list_runs.py "$MAIN_REPO/outputs" --find-copies >"$OUT/runs.md" 2>"$OUT/runs.err"
runs=$?
sed -n '/^# Checkpoints the delay test/,$p' "$OUT/runs.md"
cat "$OUT/runs.err"

echo "== 2. federated training (a few minutes)"
STUDY_ROOT="$OUT/study" python examples/federated/vla_study/study.py smoke-case libero_object-fed \
  >"$OUT/train.log" 2>&1
train=$?
[ $train = 0 ] || tail -40 "$OUT/train.log"

echo "== 3. evaluating $CHECKPOINT"
python examples/federated/vla_study/eval_run.py --checkpoint "$CHECKPOINT" --benchmark libero_spatial \
  --tasks libero_spatial_6 --n-episodes 2 --out "$OUT/eval" >"$OUT/eval.log" 2>&1
eval=$?
[ $eval = 0 ] || tail -40 "$OUT/eval.log"

echo "== summary"
python - "$OUT" <<'PY'
import json, pathlib, sys

out = pathlib.Path(sys.argv[1])
for path in out.glob("study/smoke/*/summaries/*.json"):
    s = json.loads(path.read_text())
    print({k: s.get(k) for k in ("train_ok", "eval_ok", "client_eval_ok", "train_s", "eval_s")})
    print("trainable tensors without a gradient:", s.get("grad_audit", {}).get("no_grad_tensors"))
if (out / "eval" / "eval_info.json").exists():
    info = json.loads((out / "eval" / "eval_info.json").read_text())
    speed = json.loads((out / "eval" / "result.json").read_text())["timing"]["episodes_per_hour"]
    print("successes:", info["per_task"][0]["metrics"]["successes"], "(laptop: [True, False] with GPU rendering, [True, True] with CPU)")
    print("episodes per hour:", speed)
PY
echo "runs listed, all delay-test checkpoints there: $([ $runs = 0 ] && echo yes || echo NO)"
echo "training: $([ $train = 0 ] && echo PASS || echo FAIL)   evaluation: $([ $eval = 0 ] && echo PASS || echo FAIL)"
[ $train = 0 ] && [ $eval = 0 ]
