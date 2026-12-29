//! End-to-end parity tests: prove the Rust encoding + ONNX inference pipeline
//! reproduces the reference Python `maia3` outputs.
//!
//! Golden fixtures live in `tests/fixtures/fixtures_{5m,23m,79m}.json` and are
//! produced by `python/gen_fixtures.py` from the original PyTorch checkpoints.
//! Each case carries the exact token tensor (as the indices of its 1-entries),
//! the legal-move vocabulary indices, the value head's win/draw/loss and the
//! full move-probability distribution.
//!
//! If the ONNX weights are absent the inference assertions are skipped (the
//! encoding-only checks still run), so `cargo test` works on a fresh checkout
//! before `python/export_onnx.py` has been run.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use maia3_uci::encoding::{build_tokens, legal_moves, push_history, tokenize, BoardTokens};
use maia3_uci::model::{Device, Maia3, ModelSource};
use maia3_uci::position::Position;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixtures {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    label: String,
    fen: String,
    moves: Vec<String>,
    use_history: bool,
    elo_self: i64,
    elo_oppo: i64,
    token_ones: Vec<usize>,
    legal_vocab_idx: Vec<usize>,
    best_move: String,
    move_probs: HashMap<String, f32>,
    /// `[win, draw, loss]` for the side to move.
    wdl: [f32; 3],
}

fn manifest_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_fixtures(kind: &str) -> Fixtures {
    let path = manifest_path(&format!("tests/fixtures/fixtures_{kind}.json"));
    let data = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&data).expect("parse fixtures")
}

/// Replay a case the way the UCI front-end does: start position, then each
/// move, tracking the tokenised history. Returns the final position and the
/// history slice the model is given.
fn replay(c: &Case) -> (Position, Vec<BoardTokens>) {
    let mut pos = Position::from_fen(&c.fen).unwrap_or_else(|e| panic!("{}: {e}", c.label));
    let mut history = vec![tokenize(&pos.board)];
    for uci in &c.moves {
        let mv = pos
            .parse_uci(uci)
            .unwrap_or_else(|| panic!("{}: illegal move {uci}", c.label));
        pos.make_move(mv);
        push_history(&mut history, &pos.board);
    }
    if !c.use_history {
        history = vec![*history.last().unwrap()];
    }
    (pos, history)
}

/// Encoding-only checks: token tensor and legal-move vocabulary. These need no
/// model weights.
fn check_encoding(kind: &str) {
    let fx = load_fixtures(kind);
    assert!(!fx.cases.is_empty());
    for c in &fx.cases {
        let (pos, history) = replay(c);

        let tokens = build_tokens(&history);
        let got: Vec<usize> =
            tokens.iter().enumerate().filter(|(_, &v)| v != 0.0).map(|(i, _)| i).collect();
        assert!(tokens.iter().all(|&v| v == 0.0 || v == 1.0), "{} tokens are 0/1", c.label);
        assert_eq!(got, c.token_ones, "{} token tensor mismatch", c.label);

        let got: BTreeSet<usize> = legal_moves(&pos.board).iter().map(|&(idx, _)| idx).collect();
        let want: BTreeSet<usize> = c.legal_vocab_idx.iter().copied().collect();
        assert_eq!(got, want, "{} legal vocab indices", c.label);
        assert_eq!(got.len(), c.move_probs.len(), "{} legal move count", c.label);
    }
}

/// Full inference parity against the golden move / outcome probabilities.
fn check_inference(kind: &str) {
    let model_path = manifest_path(&format!("models/maia3-{kind}.onnx"));
    if !model_path.exists() {
        eprintln!("skipping inference parity for {kind}: {} not present", model_path.display());
        return;
    }

    let mut maia = Maia3::load(ModelSource::File(&model_path), Device::Cpu, 1)
        .expect("load model")
        .engine;
    let fx = load_fixtures(kind);

    for c in &fx.cases {
        let (pos, history) = replay(c);
        let eval = maia
            .evaluate(&pos.board, &history, c.elo_self, c.elo_oppo)
            .expect("inference")
            .expect("has legal moves");

        // Per-move probabilities must match the reference distribution.
        assert_eq!(eval.ranked.len(), c.move_probs.len(), "{} move count", c.label);
        for (mv, prob) in &eval.ranked {
            let want = c.move_probs.get(&mv.to_string()).copied().unwrap_or_else(|| {
                panic!("{}: move {} missing from reference", c.label, mv)
            });
            assert!(
                (prob - want).abs() < 2e-3,
                "{} move {}: got {} want {}",
                c.label,
                mv,
                prob,
                want
            );
        }

        // Best move must match — unless the reference itself is a near tie, in
        // which case float noise may legitimately pick the other move.
        let best = eval.best.to_string();
        if best != c.best_move {
            let gap = (c.move_probs[&c.best_move] - c.move_probs[&best]).abs();
            assert!(gap < 2e-3, "{} best move: got {best} want {}", c.label, c.best_move);
        }

        // Win / draw / loss for the side to move.
        let got = [eval.wdl.win, eval.wdl.draw, eval.wdl.loss];
        for i in 0..3 {
            assert!(
                (got[i] - c.wdl[i]).abs() < 2e-3,
                "{} wdl[{i}]: got {:?} want {:?}",
                c.label,
                got,
                c.wdl
            );
        }
    }
}

#[test]
fn encoding_parity_5m() {
    check_encoding("5m");
}

#[test]
fn encoding_parity_23m() {
    check_encoding("23m");
}

#[test]
fn encoding_parity_79m() {
    check_encoding("79m");
}

#[test]
fn inference_parity_5m() {
    check_inference("5m");
}

#[test]
fn inference_parity_23m() {
    check_inference("23m");
}

#[test]
fn inference_parity_79m() {
    check_inference("79m");
}
