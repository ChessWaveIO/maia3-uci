# maia3-uci

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL v3" src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg"></a>
  <img alt="Rust" src="https://img.shields.io/badge/rust-1.96-orange.svg?logo=rust&logoColor=white">
  <img alt="Inference: ONNX Runtime" src="https://img.shields.io/badge/inference-ONNX%20Runtime-005CED.svg?logo=onnx&logoColor=white">
  <img alt="Device: CPU | CUDA" src="https://img.shields.io/badge/device-CPU%20%7C%20CUDA-76B900.svg?logo=nvidia&logoColor=white">
  <a href="https://arxiv.org/abs/2605.19091"><img alt="Maia-3 ICLR 2026" src="https://img.shields.io/badge/Maia--3-ICLR%202026-b31b1b.svg?logo=arxiv&logoColor=white"></a>
  <img alt="Version 1.1.0" src="https://img.shields.io/badge/version-1.1.0-success.svg">
</p>

A standalone [UCI](https://en.wikipedia.org/wiki/Universal_Chess_Interface) chess
engine that plays **human-like** moves using the **Maia-3** neural networks,
written in Rust with [ONNX Runtime](https://onnxruntime.ai/) for inference and
optional **Syzygy** endgame tablebase support. No Python, no PyTorch and no
model downloads at runtime: each release binary carries its network inside it.

Maia-3 is a move-prediction model, not a search engine: given a position, the
moves that led to it and the Elo ratings of the two players, it predicts the
move a human of that strength would most likely play, plus how the game is
likely to end. This project wraps the exported models behind a UCI interface so
you can load them into any chess GUI (Cutechess, Arena, BanksiaGUI, Nibbler,
en-croissant, …) or play against them from the command line.

> Maia-3 was created by the [CSSLab](https://csslab.cs.toronto.edu/) at the
> University of Toronto and presented at **ICLR 2026**.
> Original project: <https://github.com/CSSLab/maia3> ·
> Models: <https://huggingface.co/collections/MaiaChess/maia3> ·
> Paper: <https://arxiv.org/abs/2605.19091>.
> This repository is an independent UCI front-end; it is not affiliated with the
> Maia authors.

## Features

- **Faithful re-implementation** of Maia-3's board tokenisation, position
  history, move vocabulary and black-to-move mirroring in Rust, verified
  against the reference Python package and the original PyTorch checkpoints
  (see [Testing](#testing)).
- **All three released models** bundled: `5m`, `23m` and `79m` — switch with one
  UCI option. Each ships with a [model card](#models--weights).
- **CPU and GPU** inference. CPU works out of the box; build with
  `--features cuda` for NVIDIA GPUs.
- **Real move history.** The model is given up to eight positions of history
  reconstructed from the UCI `position … moves …` command, as in training.
- **Human-like variety on demand** — `Temperature` / `TopP` sampling, or the
  single most likely move (the default).
- **Syzygy tablebases** via [Fathom](https://github.com/jdart1/Fathom) (MIT) for
  perfect endgame play, with an optional "human blend" mode.
- **Analysis output** — MultiPV with multi-ply principal variations, centipawn
  scores and win/draw/loss (rolled out from the model), like Stockfish/Leela.

## Why no search / threads?

Maia-3 models a single human decision; it does not search a game tree, so there
is no alpha-beta, no node count and no search-thread parallelism. The one place
threads help is *inside* a single forward pass, which is exposed through the
standard UCI `Threads` option and maps to ONNX Runtime's intra-op thread pool.

## Download

Prebuilt bundles are attached to each
[release](https://github.com/chesswaveio/maia3-uci/releases):

There is one bundle per model, so you only download the network you want
(`<model>` is `5m`, `23m` or `79m`):

| Bundle | Runs on |
| --- | --- |
| `maia3-uci-<version>-<model>-linux-x86_64-cpu.tar.gz` | Linux, any x86-64 CPU |
| `maia3-uci-<version>-<model>-linux-x86_64-gpu.tar.gz` | Linux, NVIDIA GPU (falls back to CPU) |
| `maia3-uci-<version>-<model>-windows-x86_64-cpu.zip` | Windows, any x86-64 CPU |
| `maia3-uci-<version>-<model>-windows-x86_64-gpu.zip` | Windows, NVIDIA GPU (falls back to CPU) |

Approximate CPU download sizes: `5m` 45 MB, `23m` 110 MB, `79m` 320 MB (the
network weights do not compress). The GPU bundles add about 60 MB of ONNX
Runtime CUDA libraries. Each binary embeds exactly one network and uses it by
default; to use another, download that bundle, or put `maia3-<model>.onnx` in
a `models/` folder next to the binary and set the `Model` option.

The Linux bundles need glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40
and later).

Unpack and point your GUI at `maia3-uci` (`maia3-uci.exe` on Windows). The GPU
bundles include [`INSTALL.md`](scripts/INSTALL.md) with the CUDA requirements.

## Building

Requires a Rust toolchain; `rust-toolchain.toml` pins the exact version the
releases are built with, and rustup installs it automatically. ONNX Runtime binaries are downloaded
automatically by the `ort` crate at build time.

The ONNX weights are **not stored in this repository**; generate them first
(see [Models / weights](#models--weights)), then:

```sh
# CPU (default)
cargo build --release

# NVIDIA CUDA
cargo build --release --features cuda

# NVIDIA TensorRT (implies CUDA)
cargo build --release --features tensorrt
```

The binary is `target/release/maia3-uci`. Built this way it loads
`models/maia3-<model>.onnx` from disk.

### Packaging a self-contained install bundle

To drop the engine into another app, build it and run the bundler:

```sh
cargo build --release --features cuda,embed-23m
MODEL=23m ./scripts/make-bundle.sh   # -> dist/maia3-uci-gpu/
```

With `embed-5m`, `embed-23m` or `embed-79m` that model is compiled into the
binary (the releases embed one per bundle; `embed-weights` embeds all three,
about 425 MB), and the ONNX
Runtime core is statically linked, so **the bare binary is fully
self-contained** — copied on its own it runs the real engine on CPU. The bundle
adds the ONNX Runtime CUDA provider libraries with `$ORIGIN` RPATHs baked in, so
the **GPU works from the bare binary with no wrapper** on a machine with a
normal CUDA install. Point your app's engine path directly at `maia3-uci`;
`Device` defaults to `auto` (GPU if available, else CPU).

### GPU runtime requirements

The `cuda` build needs **CUDA 12** and **cuDNN 9** on the library path at
runtime (plus an NVIDIA driver). If you don't have cuDNN 9 system-wide, the
simplest no-root way to get it is the NVIDIA pip wheels, then `source` the
helper that puts them on `LD_LIBRARY_PATH`:

```sh
pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12
. scripts/cuda-env.sh                 # or: PYTHON=/path/to/python . scripts/cuda-env.sh
./target/release/maia3-uci
```

The engine reports the device it actually used (`info string loaded … on
Cuda(0)`). **If the GPU stack can't be initialised it automatically falls back
to CPU and says so** — it never silently runs on the wrong device:

```
info string CUDA unavailable (...); falling back to CPU. The GPU build needs CUDA 12 + cuDNN 9 on the library path.
info string loaded embedded:5m on Cpu
```

## Usage

```sh
./target/release/maia3-uci
```

Then speak UCI:

```
uci
setoption name Model value 23m
setoption name SelfElo value 1100
setoption name OppoElo value 1900
isready
position startpos moves e2e4 e7e5
go
```

The model is loaded on `isready` (or on the first `go`), so the first move is
not slowed down by loading. `go` returns with a `bestmove` after a handful of
forward passes. Time-control tokens (`wtime`, `movetime`, …) are accepted and
ignored — there is nothing to search.

### UCI options

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `Model` | combo | embedded model | Which model to use: `5m`, `23m` or `79m`. Defaults to the one built into the binary (`5m` when none is). |
| `ModelDir` | string | `models` | Directory containing `maia3-<model>.onnx` (ignored when weights are embedded and no file is found). |
| `Device` | combo | `auto` | `auto` (GPU if available, else CPU), `cpu`, or `cuda`/`cuda:N`. |
| `Threads` | spin | `1` | ONNX Runtime intra-op threads (per forward pass). |
| `Elo` | spin | `1500` | Sets `SelfElo` and `OppoElo` together. |
| `SelfElo` | spin | `1500` | Elo of the side to move (the player Maia imitates). |
| `OppoElo` | spin | `1500` | Elo of the opponent. `OppElo` is accepted as an alias. |
| `UCI_Elo` | spin | `1500` | Alias for `SelfElo` (GUI strength control). |
| `Temperature` | string | `0` | Move sampling temperature. `0` plays the most likely move. |
| `TopP` | string | `1` | Nucleus sampling threshold, used when `Temperature` > 0. `1` disables it. |
| `UseHistory` | check | `true` | Feed the model the real move history (see below). |
| `MultiPV` | spin | `1` | How many candidate lines to report (1–20). |
| `PVDepth` | spin | `8` | Plies to roll out for each principal variation (1–20). |
| `UCI_ShowWDL` | check | `true` | Include `wdl` in `info` lines. |
| `SyzygyPath` | string | _empty_ | Path(s) to Syzygy `.rtbw/.rtbz` files (`;`-separated). |
| `UseSyzygyAtRoot` | check | `true` | Use tablebases at the root when in range. |
| `SyzygyHumanBlend` | check | `false` | See below. |

Maia plays the *side to move* at `SelfElo` against an `OppoElo` opponent. To
make it play like a 1100 against a 1900, set `SelfElo 1100` and `OppoElo 1900`.
Unlike Maia-2, ratings are **continuous** — there are no Elo buckets — and the
model clamps them to 0–5000.

**Which model?** `5m` is the fastest and is a good default on any CPU; `23m` is
more accurate; `79m` is the most accurate and is happiest on a GPU. Rough cost
of one forward pass on a single CPU thread: 3 ms / 11 ms / 37 ms.

**Variety.** With `Temperature 0` the engine is deterministic: the same position
and ratings always give the same move. Set `Temperature 1` to sample moves in
proportion to how often humans play them (more natural for sparring, and it
will occasionally blunder like a human), optionally with `TopP 0.9` to cut off
the long tail of rare moves.

### Move history

Maia-3 was trained on positions *together with the positions that preceded
them*. With `UseHistory` on (the default), the engine rebuilds up to eight
positions of history from the `position … moves …` command your GUI sends.
After `position fen …` with no moves there is no history, so the current
position is repeated — which is also what happens for every position when
`UseHistory` is off (the reference engine's default behaviour).

### Syzygy behaviour

When `SyzygyPath` is set and the position has few enough pieces:

- **Default (`UseSyzygyAtRoot=true`, `SyzygyHumanBlend=false`)** — play the
  DTZ-optimal tablebase move. Guarantees correct conversion of won/drawn
  endgames.
- **Human blend (`SyzygyHumanBlend=true`)** — keep Maia-3's move, but only among
  the moves that *preserve the game-theoretic result* (win/draw/loss). Style is
  retained; obvious endgame blunders are filtered out. Note this does not
  guarantee the *fastest* mate, so very long wins could in principle brush the
  50-move rule; prefer the default for guaranteed conversion.
- **`UseSyzygyAtRoot=false`** — ignore tablebases; pure Maia-3.

### Analysis: PV lines and scores

Although Maia-3 doesn't search, the engine still emits Stockfish/Leela-style
analysis output. Set `MultiPV` to see several candidate lines; each is a real
multi-ply **principal variation** built by greedily rolling out Maia-3's
most-human reply for both sides (`PVDepth` plies), and each carries a
**win/draw/loss** prediction and a **centipawn score** from a 1-ply lookahead
(play the move, evaluate the resulting position). Lines stay ordered most-human
first; `move_prob` on the `info string` lines is the model's probability that a
human plays that move, and the line for the move actually played is repeated
last.

```
> setoption name MultiPV value 3
> position startpos moves e2e4 e7e5
> go
info string multipv 1 move_prob 0.6234 win 0.5294 draw 0.0250 loss 0.4455
info depth 8 seldepth 8 multipv 1 score cp 29 wdl 529 25 446 time 26 nodes 8 nps 307 pv g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d4 e5d4
info string multipv 2 move_prob 0.1171 win 0.5373 draw 0.0252 loss 0.4375
info depth 8 seldepth 8 multipv 2 score cp 35 wdl 537 25 438 time 52 nodes 15 nps 288 pv f1c4 b8c6 g1f3 g8f6 d2d3 f8c5 e1g1 e8g8
info string multipv 3 move_prob 0.0671 win 0.5279 draw 0.0274 loss 0.4447
info depth 8 seldepth 8 multipv 3 score cp 29 wdl 528 27 445 time 78 nodes 22 nps 282 pv b1c3 b8c6 f1c4 g8f6 d2d3 f8c5 c1g5 h7h6
info depth 8 seldepth 8 multipv 1 score cp 29 wdl 529 25 446 time 78 nodes 22 nps 282 pv g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d4 e5d4
bestmove g1f3
```

`wdl` and `score cp` are from the side-to-move's perspective. They are
**predictions of how human games at these ratings end**, not a searched engine
evaluation: the centipawn number is derived from the expected score
(`win + draw/2`) purely so GUIs have something familiar to display. The PV is
Maia-3's *human* continuation, not a proven best line.

## How it works

1. Each of the last eight positions is turned into 64 square tokens with a
   12-way one-hot of the piece on the square (own pieces, then the opponent's).
   Every position is seen from its own side to move: when Black is to move the
   board is mirrored, exactly as in the reference implementation.
2. Inputs `(tokens, elo_self, elo_oppo)` are run through the ONNX model.
3. Illegal-move logits are masked out, the rest are soft-maxed, and the most
   probable legal move is played — or one is sampled, if `Temperature` > 0
   (after un-mirroring for Black).
4. The value head gives win/draw/loss probabilities, reported as UCI `wdl` and a
   centipawn score.

## Models / weights

| Model | Parameters | ONNX size | Model card |
| --- | --- | --- | --- |
| `5m` | 5.2M | 21 MB | [`models/MODEL_CARD-5m.md`](models/MODEL_CARD-5m.md) |
| `23m` | 22.9M | 91 MB | [`models/MODEL_CARD-23m.md`](models/MODEL_CARD-23m.md) |
| `79m` | 78.9M | 312 MB | [`models/MODEL_CARD-79m.md`](models/MODEL_CARD-79m.md) |

The weights are the official Maia-3 checkpoints published by the authors on
Hugging Face ([`UofTCSSLab/Maia3-5M`](https://huggingface.co/UofTCSSLab/Maia3-5M),
[`-23M`](https://huggingface.co/UofTCSSLab/Maia3-23M),
[`-79M`](https://huggingface.co/UofTCSSLab/Maia3-79M)), converted to ONNX. They
are **not committed to this repository**. Instead `python/export_onnx.py`
downloads each checkpoint at a **pinned Hugging Face revision**, verifies its
**SHA-256**, exports it, checks the ONNX graph against PyTorch, and writes:

- `models/maia3-<model>.onnx` — the graph the engine runs (git-ignored);
- `models/MODEL_CARD-<model>.md` — the model card, with exact provenance;
- `models/weights.json` — revisions and checksums of everything above.

The release workflow runs this same script, so every released binary is built
from the pinned upstream weights, and the model cards shipped inside each
bundle describe exactly what is embedded.

### Generating the ONNX weights

```sh
python -m venv python/.venv && . python/.venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r python/requirements.txt
python python/export_onnx.py --type all      # or --type 5m
python python/gen_fixtures.py --type all     # only needed to regenerate test fixtures
```

## Testing

```sh
cargo test
```

The suite checks Rust against the Python reference:

- **Encoding parity** — the token tensor (including position history and
  Black-to-move mirroring) and the legal-move vocabulary indices match the
  reference exactly (no model weights needed).
- **Inference parity** — for a battery of positions (castling, en passant,
  promotions and capture-promotions, long and short histories, history off,
  endgames, out-of-range ratings), the Rust ONNX pipeline reproduces the
  reference move-probability distribution, best move and win/draw/loss for all
  three models. These are skipped automatically if the ONNX weights are not
  present.

Golden fixtures are generated from the original PyTorch checkpoints by
`python/gen_fixtures.py` and stored in `tests/fixtures/`.

### Smoke test against PyTorch

`python/smoke_test.py` plays seeded games across a spread of ratings and, at
every position, checks that ONNX Runtime and the original PyTorch model agree
on the move probabilities, win/draw/loss and chosen move. Given a built binary
it also drives `maia3-uci` over UCI through the same games and compares each
move (and its reported win/draw/loss) with the reference Python engine:

```sh
python python/smoke_test.py                                   # ONNX vs PyTorch
python python/smoke_test.py --engine target/release/maia3-uci # + the engine, end to end
```

The release workflow runs both before publishing. One difference is deliberate:
when a move ends the game the engine reports the actual result (`wdl 1000 0 0`
for checkmate) rather than the model's opinion of a finished game.

## Licensing

This project is licensed under the
[GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), because Maia-3 is:
the model code and weights are released by their authors under the AGPL, and
both the ONNX weights embedded in the release binaries and the encoding code in
this repository derive from them.

In practice that means you are free to use, modify and redistribute maia3-uci,
including inside other products, provided the recipients get the same rights:
the complete corresponding source must be available under the AGPL (this
repository, at the tag matching the binary), and if you run a modified version
as a network service its users must be offered that source too.

Components (see [`NOTICE`](NOTICE)):

- **Maia-3** model, weights and reference code — AGPL-3.0 (CSSLab, University
  of Toronto).
- **maia2-uci**, which this front-end is based on — MIT
  ([`LICENSE-maia2-uci-MIT`](LICENSE-maia2-uci-MIT)).
- **Fathom** Syzygy probing code (via `fathom-syzygy`) — MIT.
- **`chess`** move generation — MIT.
- **`ort`** / ONNX Runtime — MIT / Apache-2.0.

If you need a permissively licensed human-like engine, see
[maia2-uci](https://github.com/chesswaveio/maia2-uci) (MIT).

## Citation

If you use Maia-3, please cite the original work:

```bibtex
@inproceedings{monroe2026chessformer,
  title     = {Chessformer: A Unified Architecture for Chess Modeling},
  author    = {Daniel Monroe and George Eilender and Philip Chalmers and Zhenwei Tang and Ashton Anderson},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=2ltBRzEHyd}
}
```
