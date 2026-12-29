#!/usr/bin/env bash
# Assemble the GPU (CUDA) bundle for maia3-uci.
#
#   cargo build --release --features cuda,embed-23m
#   MODEL=23m ./scripts/make-bundle.sh
#
# Produces $OUT (default dist/maia3-uci-gpu/) containing the binary (with the
# model weights compiled in), the ONNX Runtime CUDA provider libraries, the
# model cards and the license files — and nothing else. The actual CUDA math
# libraries (cuDNN 9 / cuBLAS / cudart / cufft) are NOT bundled: the GPU build
# assumes a normal NVIDIA setup is already installed on the machine (CUDA 12 +
# cuDNN 9 on the library path).
#
# Only the ORT provider libs are shipped because they ship with ONNX Runtime
# itself — a user's CUDA install does not provide them. They sit next to the
# binary with an $ORIGIN RPATH, so the engine finds them with no wrapper; the
# system CUDA libraries are found via the normal loader path (ldconfig /
# LD_LIBRARY_PATH). The binary is still self-contained on CPU if copied alone.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$ROOT/dist/maia3-uci-gpu}"
REL="$ROOT/target/release"

[ -x "$REL/maia3-uci" ] || { echo "build first: cargo build --release --features cuda,embed-weights" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"

echo "binary (weights embedded) + ONNX Runtime CUDA provider libraries"
cp -L "$REL/maia3-uci" "$OUT/"
# The CUDA execution provider plus the shared-provider bridge it needs. (The
# TensorRT provider libs are not shipped — the engine only uses the CUDA EP.)
cp -L "$REL/libonnxruntime_providers_cuda.so" "$OUT/"
cp -L "$REL/libonnxruntime_providers_shared.so" "$OUT/"

# Resolve the provider libs relative to the executable — no wrapper or
# LD_LIBRARY_PATH needed for them. (cuDNN/cuBLAS come from the system install.)
echo "patching RPATHs (\$ORIGIN)"
patchelf --set-rpath '$ORIGIN' "$OUT/maia3-uci"
for so in "$OUT"/*.so; do [ -e "$so" ] && patchelf --set-rpath '$ORIGIN' "$so"; done

cp "$ROOT/scripts/run.sh" "$OUT/run.sh"
cp "$ROOT/scripts/INSTALL.md" "$OUT/INSTALL.md"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/README.md" "$OUT/"
# MODEL=5m|23m|79m ships only that model's card (single-model bundles).
cp "$ROOT"/models/MODEL_CARD-${MODEL:-*}.md "$OUT/"
chmod +x "$OUT/maia3-uci" "$OUT/run.sh"

echo
echo "bundle ready: $OUT"
du -sh "$OUT"
