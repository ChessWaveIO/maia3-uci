# maia3-uci — install bundle (GPU/CUDA + CPU)

Self-contained Maia-3 UCI engine. **The model weights (5M, 23M and 79M) and the
ONNX Runtime core are compiled into the binary**, so there are no model files to
lose: the binary runs the real engine on its own. The GPU is enabled by the ONNX
Runtime CUDA provider libraries shipped alongside it (found via a baked-in
RPATH), using your **existing system CUDA install** for the heavy math
libraries — so no wrapper and, on a normal NVIDIA setup, no environment
variables are needed.

## Contents

```
maia3-uci                          the engine — weights embedded (UCI over stdin/stdout)
libonnxruntime_providers_cuda.so   ONNX Runtime CUDA execution provider
libonnxruntime_providers_shared.so shared-provider bridge it needs
run.sh                             optional launcher (only if your CUDA libs aren't on the path)
MODEL_CARD-5m.md / -23m.md / -79m.md   what each embedded model is and where it came from
LICENSE, NOTICE                    AGPL-3.0 license text and attributions
INSTALL.md, README.md
```

The bundle does **not** ship cuDNN / cuBLAS / cudart / cufft — those come from
your system CUDA install (see Requirements).

## Use it from an app / GUI

Point the engine command straight at the binary — **no wrapper needed**:

```
/path/to/maia3-uci-gpu/maia3-uci
```

- Keep the `.so` files next to the binary and it runs on the **GPU** by default
  (Device `auto`), falling back to CPU if no GPU is usable.
- Copy just the bare `maia3-uci` on its own and it still runs — on **CPU** — with
  the embedded weights.
- If the GPU silently falls back to CPU, your system CUDA libraries aren't on the
  loader path — launch via `./run.sh` instead, which adds the usual CUDA dirs.

Quick manual test:

```sh
printf 'uci\nisready\nposition startpos\ngo\nquit\n' | ./maia3-uci
# expect a real opening move (e.g. e2e4) and:
# info string loaded embedded:5m on Cuda(0)     (or "on Cpu")
```

## Options (UCI)

| Option | Default | Notes |
| --- | --- | --- |
| `Model` | `5m` | `5m`, `23m` or `79m` (all embedded). Bigger is more accurate and slower. |
| `Device` | `auto` | `auto` (GPU if available, else CPU), `cpu`, or `cuda`. |
| `Elo` | `1500` | Sets both players' ratings. `SelfElo` / `OppoElo` set them separately. |
| `Temperature` | `0` | `0` plays the most likely human move; higher samples more varied moves. |
| `MultiPV` | `1` | Candidate lines for analysis. |
| `SyzygyPath` | _empty_ | Path to Syzygy tablebases (optional). |

## Requirements

- CPU mode: none beyond the binary (Linux x86-64).
- GPU mode: an NVIDIA GPU + driver and a system **CUDA 12 + cuDNN 9** runtime
  installed (the standard NVIDIA setup, normally under `/usr/local/cuda`). These
  libraries are **not** bundled. If they live somewhere the loader doesn't search
  by default, start the engine with `./run.sh` (it adds the common CUDA dirs to
  `LD_LIBRARY_PATH`).

## Windows

The Windows bundle is the same engine. Differences from the layout above:

- The binary is `maia3-uci.exe` and the shipped libraries are `.dll` (the ONNX
  Runtime core + CUDA provider DLLs) sitting **next to the exe** — Windows finds
  them there automatically, so there is no `run.sh` and no environment variables.
  Point your GUI straight at `maia3-uci.exe`.
- GPU mode needs an NVIDIA GPU + driver and a system **CUDA 12 + cuDNN 9**
  install on the `PATH` (not bundled).

## License

maia3-uci and the embedded Maia-3 weights are licensed under the GNU Affero
General Public License v3. Source: https://github.com/chesswaveio/maia3-uci
