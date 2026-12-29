#!/usr/bin/env python
"""Smoke test: the exported ONNX models give the same answers as PyTorch.

For each model size this plays a set of seeded random-ish games (moves sampled
from the reference model so the positions are realistic, across a spread of
ratings) and at every position compares:

  1. ONNX Runtime vs PyTorch on the *same* inputs — move probabilities,
     win/draw/loss, and the chosen move;
  2. (with --engine) the compiled `maia3-uci` binary, driven over UCI with the
     same move list, vs the reference Python UCI engine — best move and the
     win/draw/loss it reports for it. This covers the whole Rust pipeline:
     position handling, history, tokenisation, ONNX inference and output.

Exit status is non-zero on any mismatch, so it can gate CI.

    python python/smoke_test.py                       # ONNX vs PyTorch, all models
    python python/smoke_test.py --type 5m --games 2   # quick
    python python/smoke_test.py --engine target/release/maia3-uci
"""
import argparse
import os
import random
import subprocess
import sys

import chess
import numpy as np
import torch

from maia3.dataset import get_legal_moves_mask
from maia3.uci import Maia3UCIEngine

from export_onnx import PINNED, TOKEN_DIM, load_reference

# Rating pairs (side to move first, as seen by White) cycled across games.
ELO_PAIRS = [(1500, 1500), (800, 800), (1100, 1900), (2000, 1200), (2600, 2600), (1300, 1700)]

PROB_TOL = 2e-3      # absolute, on probabilities
WDL_TOL = 2e-3       # absolute, on win/draw/loss probabilities
ENGINE_WDL_TOL = 3   # permille, binary vs reference (they round differently)


def softmax_legal(logits, legal_mask):
    logits = torch.as_tensor(logits).float().masked_fill(~legal_mask, float("-inf"))
    return torch.softmax(logits, dim=-1)


class UciProcess:
    """Minimal synchronous driver for the maia3-uci binary."""

    def __init__(self, path, model):
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.send("uci")
        self.read_until("uciok")
        for name, value in [("Model", model), ("Device", "cpu"), ("UseHistory", "true"),
                            ("Temperature", "0"), ("MultiPV", "1"), ("PVDepth", "1"),
                            ("UCI_ShowWDL", "true")]:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        lines = self.read_until("readyok")
        loaded = [l for l in lines if l.startswith("info string loaded")]
        if not loaded:
            raise SystemExit(f"engine did not load model {model}: {lines}")
        self.loaded = loaded[-1]

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix):
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit(f"engine exited while waiting for '{prefix}'")
            line = line.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def go(self, position_cmd, elo_self, elo_oppo):
        """Returns (bestmove, [win, draw, loss] permille of the played move)."""
        self.send(f"setoption name SelfElo value {elo_self}")
        self.send(f"setoption name OppoElo value {elo_oppo}")
        self.send(position_cmd)
        self.send("go")
        lines = self.read_until("bestmove")
        best = lines[-1].split()[1]
        wdl = None
        for line in lines:
            parts = line.split()
            if line.startswith("info depth") and "wdl" in parts and "pv" in parts:
                if parts[parts.index("pv") + 1] == best:
                    i = parts.index("wdl")
                    wdl = [int(x) for x in parts[i + 1:i + 4]]
        return best, wdl

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def run_model(kind, args, failures):
    import onnxruntime as ort

    onnx_path = os.path.join(args.models, f"maia3-{kind}.onnx")
    if not os.path.exists(onnx_path):
        raise SystemExit(f"{onnx_path} not found - run python/export_onnx.py first")

    model, cfg, _ = load_reference(kind, args.cache_dir)
    cfg.use_uci_history = True
    cfg.temperature = 0.0
    cfg.multipv = 1
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    uci = UciProcess(args.engine, kind) if args.engine else None
    if uci:
        print(f"[{kind}] engine: {uci.loaded}", flush=True)

    rng = random.Random(args.seed)
    stats = {"positions": 0, "max_prob": 0.0, "max_wdl": 0.0, "engine_positions": 0, "near_ties": 0, "terminal": 0}

    def fail(msg):
        failures.append(f"[{kind}] {msg}")
        if len(failures) <= 20:
            print(f"FAIL [{kind}] {msg}", flush=True)

    for game in range(args.games):
        elo_white, elo_black = ELO_PAIRS[game % len(ELO_PAIRS)]
        ref = Maia3UCIEngine(cfg)
        ref.model = model
        moves = []
        for ply in range(args.plies):
            position_cmd = "position startpos" + (" moves " + " ".join(moves) if moves else "")
            ref.cmd_position(position_cmd)
            board = ref.board
            if board.is_game_over():
                break
            white_to_move = board.turn == chess.WHITE
            elo_self, elo_oppo = (elo_white, elo_black) if white_to_move else (elo_black, elo_white)
            ref.self_elo, ref.oppo_elo = elo_self, elo_oppo
            where = f"game {game} ply {ply} ({' '.join(moves[-4:]) or 'startpos'})"

            # --- 1. ONNX Runtime vs PyTorch on identical inputs -----------------
            tokens = ref._tokens_from_history(ref.history)
            legal_mask = get_legal_moves_mask(board, ref.all_moves_dict)
            es = torch.tensor([elo_self], dtype=torch.long)
            eo = torch.tensor([elo_oppo], dtype=torch.long)
            with torch.no_grad():
                t_move, t_value, _ = model(tokens.unsqueeze(0), es, eo)
            o_move, o_value = sess.run(None, {
                "tokens": tokens[:, :TOKEN_DIM].unsqueeze(0).numpy(),
                "elo_self": es.numpy().astype(np.int64),
                "elo_oppo": eo.numpy().astype(np.int64),
            })
            t_probs = softmax_legal(t_move[0], legal_mask)
            o_probs = softmax_legal(o_move[0], legal_mask)
            t_wdl = torch.softmax(t_value[0].float(), dim=-1)
            o_wdl = torch.softmax(torch.as_tensor(o_value[0]).float(), dim=-1)

            d_prob = float((t_probs - o_probs).abs().max())
            d_wdl = float((t_wdl - o_wdl).abs().max())
            stats["max_prob"] = max(stats["max_prob"], d_prob)
            stats["max_wdl"] = max(stats["max_wdl"], d_wdl)
            if d_prob > PROB_TOL:
                fail(f"{where}: move probabilities differ by {d_prob:.2e}")
            if d_wdl > WDL_TOL:
                fail(f"{where}: win/draw/loss differ by {d_wdl:.2e}")

            t_best, o_best = int(t_probs.argmax()), int(o_probs.argmax())
            top2 = torch.topk(t_probs, k=min(2, int(legal_mask.sum())))
            near_tie = len(top2.values) == 2 and float(top2.values[0] - top2.values[1]) < 2 * PROB_TOL
            stats["near_ties"] += near_tie
            if t_best != o_best and not near_tie:
                fail(f"{where}: ONNX picks a different move than PyTorch")

            # --- 2. compiled engine vs the reference Python engine -------------
            ref_move, ref_top = ref.score_moves()
            if uci:
                best, wdl = uci.go(position_cmd, elo_self, elo_oppo)
                stats["engine_positions"] += 1
                if best != ref_move.uci() and not near_tie:
                    fail(f"{where}: engine played {best}, reference {ref_move.uci()}")
                elif best == ref_move.uci() and ref_top and ref_top[0]["move"] == ref_move:
                    ref_wdl = ref_top[0]["wdl"]
                    after = board.copy(stack=False)
                    after.push(ref_move)
                    if after.is_checkmate() or after.is_stalemate():
                        # Deliberate difference: when the move ends the game the
                        # engine reports the actual result (e.g. wdl 1000 0 0 for
                        # mate) instead of asking the model about a finished game.
                        stats["terminal"] += 1
                        want = [1000, 0, 0] if after.is_checkmate() else [0, 1000, 0]
                        if wdl != want:
                            fail(f"{where}: {best} ends the game, engine wdl {wdl} != {want}")
                        ref_wdl = wdl
                    if wdl is None:
                        fail(f"{where}: engine reported no wdl for {best}")
                    elif max(abs(a - b) for a, b in zip(wdl, ref_wdl)) > ENGINE_WDL_TOL:
                        fail(f"{where}: engine wdl {wdl} vs reference {list(ref_wdl)}")

            stats["positions"] += 1

            # Advance the game: mostly the model's own (sampled) move, sometimes a
            # uniformly random legal move, so we also visit off-distribution
            # positions, promotions, odd endgames, etc.
            if rng.random() < args.random_move_rate:
                move = rng.choice(list(board.legal_moves))
            else:
                idx = rng.choices(range(len(t_probs)), weights=t_probs.tolist())[0]
                move = ref._move_from_index(idx) or ref_move
            moves.append(move.uci())

    if uci:
        uci.close()
    extra = f", {stats['engine_positions']} through the engine" if args.engine else ""
    print(f"[{kind}] {stats['positions']} positions{extra}: "
          f"max|d prob|={stats['max_prob']:.2e} max|d wdl|={stats['max_wdl']:.2e} "
          f"(near-tie positions: {stats['near_ties']}, game-ending moves: {stats['terminal']})", flush=True)
    if stats["positions"] == 0:
        fail("no positions were tested")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", choices=[*PINNED, "all"], default="all")
    ap.add_argument("--models", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    ap.add_argument("--engine", default=None, help="path to a built maia3-uci binary to test end to end")
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--plies", type=int, default=60)
    ap.add_argument("--random-move-rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache directory")
    args = ap.parse_args()
    args.models = os.path.abspath(args.models)

    torch.manual_seed(args.seed)
    failures = []
    for kind in (list(PINNED) if args.type == "all" else [args.type]):
        run_model(kind, args, failures)

    if failures:
        print(f"\nSMOKE TEST FAILED: {len(failures)} mismatch(es)", flush=True)
        sys.exit(1)
    print("\nSMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
