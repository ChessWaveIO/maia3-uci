# Source this (`. scripts/cuda-env.sh`) before running the CUDA build to put
# cuDNN 9 and cuBLAS 12 on the library path. ONNX Runtime (as used by the
# `cuda` build) needs cuDNN 9; the easiest no-root way to get it is the NVIDIA
# pip wheels:
#
#     pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12
#
# This script finds those wheels (in PYTHON's environment) and exports
# LD_LIBRARY_PATH accordingly. Override the interpreter with PYTHON=... .
_py="${PYTHON:-python3}"
_libs="$("$_py" - <<'PY'
import os
paths = []
for mod in ("nvidia.cudnn", "nvidia.cublas", "nvidia.cuda_nvrtc"):
    try:
        m = __import__(mod, fromlist=["__path__"])
        lib = os.path.join(list(m.__path__)[0], "lib")
        if os.path.isdir(lib):
            paths.append(lib)
    except Exception:
        pass
print(os.pathsep.join(paths))
PY
)"
if [ -n "$_libs" ]; then
    export LD_LIBRARY_PATH="$_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "cuda-env: LD_LIBRARY_PATH += $_libs"
else
    echo "cuda-env: no nvidia cuDNN/cuBLAS wheels found for '$_py'." >&2
    echo "          pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12" >&2
fi
unset _py _libs
