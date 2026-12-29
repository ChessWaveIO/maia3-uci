#!/usr/bin/env python
"""Generate golden test fixtures from the reference Maia-3 PyTorch model.

Each case is a start position plus a move list, evaluated either with the real
move history or (reference default) with the current position repeated. For
every case and model size this records, straight from the reference `maia3`
package and the original PyTorch checkpoint:
  - the token tensor fed to the model (as the flat indices of its 1-entries),
  - the legal-move vocabulary indices in model space,
  - the full legal-move probability distribution and the argmax move,
  - the value head's [win, draw, loss] for the side to move.

The Rust test suite (`tests/parity.rs`) replays the exported ONNX model and
asserts identical encodings and near-identical outputs, proving the Rust
encoding + ONNX inference pipeline matches Python.
"""
import argparse
import json
import os

import chess
import torch

from maia3.dataset import get_legal_moves_mask
from maia3.uci import Maia3UCIEngine

from export_onnx import PINNED, TOKEN_DIM, load_reference

START = chess.STARTING_FEN

CASES = [
    # label, start fen, moves, use_history, elo_self, elo_oppo
    ("startpos", START, "", True, 1500, 1500),
    ("after_e4_black", START, "e2e4", True, 1200, 1900),
    ("italian_history", START, "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3", True, 1100, 1100),
    ("ruy_long_history", START, "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3", True, 2000, 1500),
    ("ruy_no_history", START, "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3", False, 2000, 1500),
    ("fen_italian_white", "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 4", "", True, 1700, 1700),
    ("white_promo", "8/P7/8/8/8/8/7k/K7 w - - 0 1", "", True, 1600, 1600),
    ("black_promo", "k7/8/8/8/8/8/p7/7K b - - 0 1", "", True, 1600, 1600),
    ("capture_promo_history", "1n5k/P7/8/8/8/8/8/K7 w - - 0 1", "a1b1 h8g8", True, 900, 2400),
    ("en_passant", START, "e2e4 a7a6 e4e5 d7d5", True, 1800, 1400),
    ("castling_both", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "", True, 1800, 1400),
    ("kiwipete_black", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", "", False, 1300, 2000),
    ("kq_vs_k", "8/8/8/4k3/8/8/3K1Q2/8 w - - 0 1", "f2f4 e5e6", True, 2000, 2000),
    ("elo_clamped", START, "d2d4 d7d5 c2c4", True, 6000, 0),
]


def encode_case(model, cfg, case):
    label, fen, moves, use_history, elo_self, elo_oppo = case
    cfg.use_uci_history = use_history
    engine = Maia3UCIEngine(cfg)
    engine.model = model
    head = "startpos" if fen == START else f"fen {fen}"
    engine.cmd_position(f"position {head}" + (f" moves {moves}" if moves else ""))
    board = engine.board

    tokens = engine._tokens_from_history(engine.history)  # (64, 12*history + 1)
    assert tokens.shape == (64, TOKEN_DIM + 1) and float(tokens[:, -1].abs().sum()) == 0.0
    model_tokens = tokens[:, :TOKEN_DIM]
    ones = model_tokens.flatten().nonzero().flatten().tolist()
    assert float(model_tokens.sum()) == len(ones), "tokens must be 0/1"

    legal_mask = get_legal_moves_mask(board, engine.all_moves_dict)
    legal_idx = legal_mask.nonzero().flatten().tolist()

    with torch.no_grad():
        logits_move, logits_value, _ = model(
            tokens.unsqueeze(0),
            torch.tensor([elo_self], dtype=torch.long),
            torch.tensor([elo_oppo], dtype=torch.long),
        )
    logits = logits_move[0].float().masked_fill(~legal_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    loss, draw, win = torch.softmax(logits_value[0].float(), dim=-1).tolist()

    move_probs = {}
    for idx in legal_idx:
        mv = engine._move_from_index(idx)
        assert mv is not None, f"{label}: vocab index {idx} is not a legal move"
        move_probs[mv.uci()] = float(probs[idx])
    assert len(move_probs) == board.legal_moves.count(), f"{label}: legal move count"
    best_move = engine._move_from_index(int(torch.argmax(logits))).uci()

    return {
        "label": label,
        "fen": fen,
        "moves": moves.split(),
        "use_history": use_history,
        "elo_self": elo_self,
        "elo_oppo": elo_oppo,
        "token_ones": ones,
        "legal_vocab_idx": sorted(legal_idx),
        "best_move": best_move,
        "move_probs": move_probs,
        "wdl": [win, draw, loss],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=[*PINNED, "all"], default="all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures"))
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache directory")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    kinds = list(PINNED) if args.type == "all" else [args.type]
    for kind in kinds:
        model, cfg, provenance = load_reference(kind, args.cache_dir)
        cases = []
        for case in CASES:
            c = encode_case(model, cfg, case)
            cases.append(c)
            print(f"[{kind}] {c['label']}: best={c['best_move']} "
                  f"wdl={[round(x, 3) for x in c['wdl']]}", flush=True)
        path = os.path.join(out_dir, f"fixtures_{kind}.json")
        with open(path, "w") as f:
            json.dump({"model": kind, "checkpoint": provenance, "cases": cases}, f)
            f.write("\n")
        print(f"wrote {path} ({os.path.getsize(path)/1e3:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()
