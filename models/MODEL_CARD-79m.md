# Model card: Maia3-79M (ONNX export for maia3-uci)

Largest released model and the most accurate. Best with a GPU; usable on CPU for single-move play.

This card describes the file `maia3-79m.onnx` shipped with (and embedded in)
maia3-uci. It is a format conversion of the original Maia-3 PyTorch checkpoint;
the weights are unchanged.

## Model details

| | |
| --- | --- |
| Model | Maia3-79M, part of the Maia-3 family |
| Developed by | CSSLab, University of Toronto (Daniel Monroe, George Eilender, Philip Chalmers, Zhenwei Tang, Ashton Anderson) |
| Architecture | Chessformer: encoder-only transformer over the 64 board squares with Geometric Attention Bias (GAB) and an attention-based source/destination policy head |
| Parameters | 78.9M |
| Size | 8 blocks, width 1024, 32 attention heads, 8-position history |
| Task | Predict the move a human of a given rating would play, plus the game outcome |
| Training data | Lichess human games, January 2023 to July 2025 (see the upstream card) |
| Paper | Chessformer: A Unified Architecture for Chess Modeling (ICLR 2026), https://arxiv.org/abs/2605.19091 |
| Upstream model card | https://huggingface.co/UofTCSSLab/Maia3-79M |
| Upstream code | https://github.com/CSSLab/maia3 |

## Provenance

| | |
| --- | --- |
| Source checkpoint | `maia3-79m.pt` from https://huggingface.co/UofTCSSLab/Maia3-79M |
| Hugging Face revision | `a107d6ceb7b298cb04ae1da4edffe2939858b894` |
| Checkpoint SHA-256 | `3fc6181d5db789b45a15305732148757ae74efa3e0028e81ba335b462dac45c2` |
| ONNX SHA-256 | `695abbce8b449d8f006ba97a47a761102a3d441c5ca91abe3df0277378a8b024` |
| Converted with | `python/export_onnx.py` (PyTorch 2.16.0, ONNX opset 17) |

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
@inproceedings{monroe2026chessformer,
  title={Chessformer: A Unified Architecture for Chess Modeling},
  author={Daniel Monroe and George Eilender and Philip Chalmers and Zhenwei Tang and Ashton Anderson},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=2ltBRzEHyd}
}
```
