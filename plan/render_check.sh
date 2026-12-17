#!/bin/bash
# Which ways of drawing LIBERO's images work on this node? Takes about a minute, changes nothing.
#
#   srun --partition=physical --cpus-per-task=2 --mem=4G --time=00:10:00 bash plan/render_check.sh
#
# Prints one line per EGL device and one for OSMesa: the renderer's name, or why it fails.
source "$HOME/miniforge3/bin/activate" "${CONDA_ENV:-lerobot}" || exit 1
unset CUDA_VISIBLE_DEVICES MUJOCO_GL PYOPENGL_PLATFORM MUJOCO_EGL_DEVICE_ID
echo "node $(hostname -s), $(nproc) CPUs: $(lscpu | sed -n 's/^Model name: *//p')"
check() { # check <label> <module> <class>
  printf '%-14s' "$1"
  result=$(timeout 120 python - "$2" "$3" 2>&1 <<'PY'
import importlib, os, sys

module = importlib.import_module(f"robosuite.renderers.context.{sys.argv[1]}")
context = getattr(module, sys.argv[2])(64, 64)
context.make_current()
from OpenGL import GL

print("WORKS:", GL.glGetString(GL.GL_RENDERER).decode(), flush=True)
os._exit(0)  # skip the context's clean-up, which can fail
PY
  )
  echo "$result" | grep "^WORKS" || echo "fails: $(echo "$result" | grep -E '^[A-Za-z_.]*(Error|Exception)' | head -1 | cut -c1-180)"
}
for id in 0 1 2 3; do
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$id check "EGL device $id" egl_context EGLGLContext
done
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa check OSMesa osmesa_context OSMesaGLContext
