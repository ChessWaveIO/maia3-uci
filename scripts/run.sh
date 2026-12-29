#!/usr/bin/env bash
# Optional launcher for maia3-uci with GPU (CUDA) support.
#
# The bundled ONNX Runtime CUDA provider libs sit next to the binary and are
# found via a baked-in $ORIGIN RPATH, so usually you can point your chess GUI
# straight at ./maia3-uci. This wrapper only helps if your system CUDA runtime
# (cuDNN 9 / cuBLAS / cudart / cufft) is installed somewhere the loader does not
# search by default: it adds the common CUDA locations to the library path.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LD_LIBRARY_PATH="$DIR:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$DIR/maia3-uci" "$@"
