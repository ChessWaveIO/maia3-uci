#!/usr/bin/env python
"""Export the pretrained Maia-3 PyTorch checkpoints to ONNX.

Downloads the official Maia-3 checkpoints from Hugging Face (pinned to an exact
repository revision and verified by SHA-256), rebuilds the reference model with
the `maia3` package from https://github.com/CSSLab/maia3, and exports a
self-contained ONNX graph that the Rust engine runs with ONNX Runtime (CPU or
CUDA). No PyTorch or Python is needed at runtime.

The ONNX graph takes:
    tokens     : float32 [B, 64, 96]  (8 history boards x 12 piece planes per square)
    elo_self   : int64   [B]          (raw Elo of the side to move, clamped 0..5000)
    elo_oppo   : int64   [B]          (raw Elo of the opponent)
and produces:
    logits_move  : float32 [B, 4352]  (64*64 from-to moves + 256 promotions)
    logits_value : float32 [B, 3]     ([loss, draw, win] for the side to move)

The reference model also has a "ponder time" head and expects one extra trailing
token column that it slices off as a training label; both are dropped here
because inference never uses them.
"""
import argparse
import copy
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn

from maia3.model_registry import resolve_checkpoint_path, resolve_model_spec
from maia3.uci import load_model, parse_args as maia3_parse_args


# Pinned upstream artifacts: Hugging Face repo revision + checkpoint SHA-256.
# Bump these deliberately when the Maia authors publish new weights.
PINNED = {
    "5m": {
        "alias": "maia3-5m",
        "revision": "b6559de2398d7140b985f28fd2c19fb5e47ddabe",
        "sha256": "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f",
    },
    "23m": {
        "alias": "maia3-23m",
        "revision": "51a0145a8178046f7de23119160b136672deeb2b",
        "sha256": "bce6cd1af5f0399ac7eed33fabb7a6a2ef6193662c2740f262bf93af7bfb3569",
    },
    "79m": {
        "alias": "maia3-79m",
        "revision": "a107d6ceb7b298cb04ae1da4edffe2939858b894",
        "sha256": "3fc6181d5db789b45a15305732148757ae74efa3e0028e81ba335b462dac45c2",
    },
}

HISTORY = 8
TOKEN_DIM = 12 * HISTORY
VOCAB = 64 * 64 + 256
OPSET = 17


class ExportableRMSNorm(nn.Module):
    """`nn.RMSNorm` spelled out with primitive ops.

    The ONNX exporter has no symbolic for `aten::rms_norm`, so each RMSNorm in
    the reference model is swapped for this numerically identical module (same
    weight, same epsilon) before tracing. `verify_onnx` checks the exported
    graph against the *unmodified* reference model.
    """

    def __init__(self, norm):
        super().__init__()
        assert len(norm.normalized_shape) == 1, "only last-dim RMSNorm is used by Maia-3"
        self.weight = norm.weight
        self.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        y = x / rms
        return y * self.weight if self.weight is not None else y


def replace_rms_norm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, ExportableRMSNorm(child))
        else:
            replace_rms_norm(child)
    return module


class ExportWrapper(nn.Module):
    """Inference-only view of MAIA3Model: move + value heads, no ponder head."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, elo_self, elo_oppo):
        logits_move, logits_value, _ponder = self.model(tokens, elo_self, elo_oppo)
        return logits_move, logits_value


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference(kind, cache_dir=None):
    """Download (pinned) and load the reference PyTorch model on CPU."""
    pin = PINNED[kind]
    cfg = maia3_parse_args(["--model", pin["alias"], "--device", "cpu", "--no-use-amp"])
    assert cfg.history == HISTORY and not cfg.include_time_info, "unexpected Maia-3 config"
    spec = resolve_model_spec(pin["alias"])
    ckpt = resolve_checkpoint_path(spec, revision=pin["revision"], cache_dir=cache_dir)
    digest = sha256_file(ckpt)
    if pin["sha256"] is not None and digest != pin["sha256"]:
        raise SystemExit(
            f"{kind}: checkpoint SHA-256 mismatch\n  expected {pin['sha256']}\n  actual   {digest}"
        )
    cfg.checkpoint_path = ckpt
    model = load_model(cfg)
    model.eval()
    return model, cfg, {"repo": spec.repo_id, "file": spec.checkpoint_filename,
                        "revision": pin["revision"], "sha256": digest}


def export_one(kind, models_dir, cache_dir=None):
    print(f"\n=== {kind} ===", flush=True)
    model, cfg, provenance = load_reference(kind, cache_dir)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{provenance['repo']}@{provenance['revision'][:12]} sha256={provenance['sha256']}", flush=True)
    print(f"params={n_params/1e6:.1f}M dim_vit={cfg.dim_vit} heads={cfg.num_heads} "
          f"blocks={cfg.num_blocks} history={cfg.history}", flush=True)

    reference = ExportWrapper(model).eval()
    wrapper = ExportWrapper(replace_rms_norm(copy.deepcopy(model))).eval()
    # Trace with batch 2 so no batch-1 special case gets baked into the graph.
    tokens = torch.zeros(2, 64, TOKEN_DIM, dtype=torch.float32)
    elo_self = torch.full((2,), 1500, dtype=torch.long)
    elo_oppo = torch.full((2,), 1500, dtype=torch.long)

    onnx_path = os.path.join(models_dir, f"maia3-{kind}.onnx")
    torch.onnx.export(
        wrapper,
        (tokens, elo_self, elo_oppo),
        onnx_path,
        input_names=["tokens", "elo_self", "elo_oppo"],
        output_names=["logits_move", "logits_value"],
        dynamic_axes={
            "tokens": {0: "batch"},
            "elo_self": {0: "batch"},
            "elo_oppo": {0: "batch"},
            "logits_move": {0: "batch"},
            "logits_value": {0: "batch"},
        },
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path)/1e6:.1f} MB)", flush=True)

    verify_onnx(reference, onnx_path)
    provenance["onnx_sha256"] = sha256_file(onnx_path)
    write_model_card(kind, models_dir, provenance, cfg, n_params)
    return provenance


MODEL_NOTES = {
    "5m": ("Maia3-5M", "Smallest and fastest. Recommended default, comfortable on CPU."),
    "23m": ("Maia3-23M", "Mid-size model: better move-matching accuracy, still fine on CPU."),
    "79m": ("Maia3-79M", "Largest released model and the most accurate. Best with a GPU; "
                           "usable on CPU for single-move play."),
}

MODEL_CARD = """\
# Model card: {title} (ONNX export for maia3-uci)

{blurb}

This card describes the file `maia3-{kind}.onnx` shipped with (and embedded in)
maia3-uci. It is a format conversion of the original Maia-3 PyTorch checkpoint;
the weights are unchanged.

## Model details

| | |
| --- | --- |
| Model | {title}, part of the Maia-3 family |
| Developed by | CSSLab, University of Toronto (Daniel Monroe, George Eilender, Philip Chalmers, Zhenwei Tang, Ashton Anderson) |
| Architecture | Chessformer: encoder-only transformer over the 64 board squares with Geometric Attention Bias (GAB) and an attention-based source/destination policy head |
| Parameters | {params:.1f}M |
| Size | {blocks} blocks, width {dim_vit}, {heads} attention heads, {history}-position history |
| Task | Predict the move a human of a given rating would play, plus the game outcome |
| Training data | Lichess human games, January 2023 to July 2025 (see the upstream card) |
| Paper | Chessformer: A Unified Architecture for Chess Modeling (ICLR 2026), https://arxiv.org/abs/2605.19091 |
| Upstream model card | https://huggingface.co/{repo} |
| Upstream code | https://github.com/CSSLab/maia3 |

## Provenance

| | |
| --- | --- |
| Source checkpoint | `{file}` from https://huggingface.co/{repo} |
| Hugging Face revision | `{revision}` |
| Checkpoint SHA-256 | `{sha256}` |
| ONNX SHA-256 | `{onnx_sha256}` |
| Converted with | `python/export_onnx.py` (PyTorch {torch_version}, ONNX opset {opset}) |

Conversion notes:

- The reference model is rebuilt with the upstream `maia3` package and exported
  with `torch.onnx.export`. Each `nn.RMSNorm` is rewritten as the equivalent
  primitive operations because the exporter has no RMSNorm operator; the result
  is numerically identical.
- The "ponder time" output head is dropped (unused at inference).
- The exported graph is checked against the unmodified PyTorch model on random
  inputs at several batch sizes (maximum absolute logit difference below 1e-3),
  and the Rust engine is checked against PyTorch on real positions by
  `tests/parity.rs`.

## Inputs and outputs

| Name | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `tokens` | float32 | `[B, 64, 96]` | Per square: 8 history positions x 12 piece planes (own P,N,B,R,Q,K then opponent), oldest position first. Each position is seen from its own side to move (board mirrored when Black is to move). |
| `elo_self` | int64 | `[B]` | Rating of the side to move (clamped to 0..5000 by the model). |
| `elo_oppo` | int64 | `[B]` | Rating of the opponent. |
| `logits_move` | float32 | `[B, 4352]` | Move logits: 4096 from-to square pairs, then 256 promotions. Mask to legal moves before the softmax. |
| `logits_value` | float32 | `[B, 3]` | Logits for `[loss, draw, win]` of the side to move. |

## Intended use

- Human-like play and sparring at a chosen rating.
- Analysis tools that show what a human of a given rating would likely play.
- Research on human chess modelling.

## Limitations

- Not built for maximum playing strength: the model imitates human decisions,
  mistakes included, and does not search.
- The win/draw/loss output predicts how human games from the position tend to
  end at the given ratings. It is not an engine evaluation, and the centipawn
  score maia3-uci reports is derived from it only for GUI compatibility.
- Castling rights and en-passant squares are not part of the input; the model
  infers them from the position history when one is supplied.
- Trained on online games; behaviour at ratings far outside the range seen on
  Lichess is extrapolation.

## License

The Maia-3 code and weights are distributed by their authors under the GNU
Affero General Public License v3 (https://github.com/CSSLab/maia3). This ONNX
export is a derivative of those weights and is distributed under the same
license, as is maia3-uci. The complete corresponding source, including the
script that produced this file, is at https://github.com/chesswaveio/maia3-uci.

## Citation

```bibtex
@inproceedings{{monroe2026chessformer,
  title={{Chessformer: A Unified Architecture for Chess Modeling}},
  author={{Daniel Monroe and George Eilender and Philip Chalmers and Zhenwei Tang and Ashton Anderson}},
  booktitle={{The Fourteenth International Conference on Learning Representations}},
  year={{2026}},
  url={{https://openreview.net/forum?id=2ltBRzEHyd}}
}}
```
"""


def write_model_card(kind, models_dir, provenance, cfg, n_params):
    title, blurb = MODEL_NOTES[kind]
    path = os.path.join(models_dir, f"MODEL_CARD-{kind}.md")
    with open(path, "w") as f:
        f.write(MODEL_CARD.format(
            kind=kind, title=title, blurb=blurb, params=n_params / 1e6,
            blocks=cfg.num_blocks, dim_vit=cfg.dim_vit, heads=cfg.num_heads,
            history=cfg.history, torch_version=torch.__version__.split("+")[0],
            opset=OPSET, **provenance,
        ))
    print(f"wrote {path}", flush=True)


def random_tokens(batch, gen):
    """Random but well-formed token tensors: at most one piece per square/board."""
    t = torch.zeros(batch, 64, TOKEN_DIM)
    piece = torch.randint(0, 20, (batch, 64, HISTORY), generator=gen)  # >=12 -> empty
    for h in range(HISTORY):
        p = piece[:, :, h]
        occupied = p < 12
        idx = (h * 12 + p.clamp(max=11)).unsqueeze(-1)
        t.scatter_(2, idx, occupied.float().unsqueeze(-1))
    return t


def verify_onnx(wrapper, onnx_path, rounds=6, seed=0):
    """Run random inputs through torch and onnxruntime at several batch sizes."""
    import onnxruntime as ort

    gen = torch.Generator().manual_seed(seed)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    max_move = 0.0
    max_value = 0.0
    for i in range(rounds):
        batch = [1, 2, 5][i % 3]
        tokens = random_tokens(batch, gen)
        elo_self = torch.randint(400, 2800, (batch,), generator=gen, dtype=torch.long)
        elo_oppo = torch.randint(400, 2800, (batch,), generator=gen, dtype=torch.long)
        with torch.no_grad():
            t_move, t_value = wrapper(tokens, elo_self, elo_oppo)
        o_move, o_value = sess.run(
            None,
            {
                "tokens": tokens.numpy(),
                "elo_self": elo_self.numpy().astype(np.int64),
                "elo_oppo": elo_oppo.numpy().astype(np.int64),
            },
        )
        assert o_move.shape == (batch, VOCAB), o_move.shape
        assert o_value.shape == (batch, 3), o_value.shape
        max_move = max(max_move, float(np.abs(t_move.numpy() - o_move).max()))
        max_value = max(max_value, float(np.abs(t_value.numpy() - o_value).max()))

    print(f"verify: max|d logits_move|={max_move:.2e}  max|d logits_value|={max_value:.2e}", flush=True)
    assert max_move < 1e-3, f"move logit mismatch too large: {max_move}"
    assert max_value < 1e-3, f"value logit mismatch too large: {max_value}"
    print("verify: PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=[*PINNED, "all"], default="all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache directory")
    args = ap.parse_args()

    models_dir = os.path.abspath(args.out)
    os.makedirs(models_dir, exist_ok=True)

    manifest_path = os.path.join(models_dir, "weights.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    kinds = list(PINNED) if args.type == "all" else [args.type]
    for kind in kinds:
        manifest[kind] = export_one(kind, models_dir, args.cache_dir)

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\nwrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
