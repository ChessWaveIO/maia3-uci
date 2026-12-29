//! Board / history encoding, kept identical to the reference Python pipeline
//! (`maia3.dataset.tokenize_board`, `get_historical_tokens`,
//! `get_legal_moves_mask` and `maia3.utils.mirror_move`).
//!
//! Maia-3 sees the board as 64 square tokens. Each token carries, for each of
//! the last [`HISTORY`] positions, a 12-way one-hot of the piece on that square
//! (own P,N,B,R,Q,K then opponent P,N,B,R,Q,K). Every position is encoded from
//! the point of view of *its own* side to move: when Black is to move the board
//! is mirrored (vertical flip + colour swap), exactly as python-chess's
//! `Board.mirror()` does. Castling rights and en passant are not encoded.

use chess::{Board, ChessMove, Color, MoveGen, ALL_SQUARES};

use crate::moves;

/// Number of positions (current + previous) the model looks at.
pub const HISTORY: usize = 8;
/// Piece planes per position.
pub const PLANES: usize = 12;
/// Features per square token.
pub const TOKEN_DIM: usize = PLANES * HISTORY;
/// Flattened length of one `[64, TOKEN_DIM]` input.
pub const TOKENS_LEN: usize = 64 * TOKEN_DIM;

/// One tokenised position: for each model-space square, `0` if empty or
/// `1..=12` for the piece plane (+1).
pub type BoardTokens = [u8; 64];

/// Mirror a square index across the horizontal axis (flip rank, keep file).
/// This is python-chess's `square_mirror` (`sq ^ 56`).
#[inline]
fn mirror_sq(sq: usize) -> usize {
    sq ^ 56
}

/// Tokenise a position from its side-to-move's point of view.
pub fn tokenize(board: &Board) -> BoardTokens {
    let mirrored = board.side_to_move() == Color::Black;
    let mut t = [0u8; 64];
    for &sq in ALL_SQUARES.iter() {
        if let Some(piece) = board.piece_on(sq) {
            let color = board.color_on(sq).unwrap();
            let (msq, mcolor) = if mirrored {
                (mirror_sq(sq.to_index()), !color)
            } else {
                (sq.to_index(), color)
            };
            let plane = piece.to_index() + if mcolor == Color::White { 0 } else { 6 };
            t[msq] = plane as u8 + 1;
        }
    }
    t
}

/// Append `board` to a position history, keeping only the last [`HISTORY`]
/// entries (the reference keeps a `deque(maxlen=history)`).
pub fn push_history(history: &mut Vec<BoardTokens>, board: &Board) {
    history.push(tokenize(board));
    if history.len() > HISTORY {
        let extra = history.len() - HISTORY;
        history.drain(..extra);
    }
}

/// Build the flattened `[64, TOKEN_DIM]` model input from a position history
/// (oldest first, current position last).
///
/// Only the last [`HISTORY`] entries are used. When fewer are available the
/// earliest one is repeated at the front, as the reference does — so passing a
/// single position yields that position repeated in every history slot.
pub fn build_tokens(history: &[BoardTokens]) -> Vec<f32> {
    assert!(!history.is_empty(), "history must contain the current position");
    let recent = &history[history.len().saturating_sub(HISTORY)..];
    let pad = HISTORY - recent.len();
    let mut out = vec![0.0f32; TOKENS_LEN];
    for slot in 0..HISTORY {
        let board = if slot < pad { &recent[0] } else { &recent[slot - pad] };
        for (sq, &tok) in board.iter().enumerate() {
            if tok != 0 {
                out[sq * TOKEN_DIM + slot * PLANES + (tok as usize - 1)] = 1.0;
            }
        }
    }
    out
}

/// Legal moves as `(vocabulary index in model space, move in real orientation)`.
pub fn legal_moves(board: &Board) -> Vec<(usize, ChessMove)> {
    let mirrored = board.side_to_move() == Color::Black;
    let orient = |sq: usize| if mirrored { mirror_sq(sq) } else { sq };
    MoveGen::new_legal(board)
        .map(|mv| {
            let from = orient(mv.get_source().to_index());
            let to = orient(mv.get_dest().to_index());
            (moves::index(from, to, mv.get_promotion()), mv)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn startpos_tokens() {
        let t = tokenize(&Board::default());
        assert_eq!(t[0], 4, "a1 = own rook");
        assert_eq!(t[4], 6, "e1 = own king");
        assert_eq!(t[12], 1, "e2 = own pawn");
        assert_eq!(t[28], 0, "e4 empty");
        assert_eq!(t[52], 7, "e7 = opponent pawn");
        assert_eq!(t[60], 12, "e8 = opponent king");
    }

    #[test]
    fn black_to_move_is_mirrored() {
        // After 1.e4 it is Black to move: Black's pieces become "own" on ranks
        // 1-2, and White's e4 pawn shows up on e5 as an opponent pawn.
        let b = Board::from_str("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let t = tokenize(&b);
        assert_eq!(t[4], 6, "e1 = own (black) king");
        assert_eq!(t[12], 1, "e2 = own pawn");
        assert_eq!(t[36], 7, "e5 = opponent pawn (white e4 mirrored)");
        assert_eq!(t[52], 0, "e7 empty (white e2 vacated)");
    }

    #[test]
    fn single_position_fills_every_history_slot() {
        let t = tokenize(&Board::default());
        let x = build_tokens(&[t]);
        assert_eq!(x.len(), TOKENS_LEN);
        assert_eq!(x.iter().filter(|&&v| v == 1.0).count(), 32 * HISTORY);
        for slot in 0..HISTORY {
            assert_eq!(x[4 * TOKEN_DIM + slot * PLANES + 5], 1.0, "king on e1 in slot {slot}");
        }
    }

    #[test]
    fn history_is_oldest_first_and_front_padded() {
        let a = tokenize(&Board::default());
        let mut b = a;
        b[12] = 0; // pretend the e2 pawn left
        let x = build_tokens(&[a, b]);
        // Slots 0..=6 hold `a` (padding + oldest), slot 7 holds `b`.
        for slot in 0..7 {
            assert_eq!(x[12 * TOKEN_DIM + slot * PLANES], 1.0, "slot {slot}");
        }
        assert_eq!(x[12 * TOKEN_DIM + 7 * PLANES], 0.0);
    }

    #[test]
    fn legal_move_indices() {
        let moves = legal_moves(&Board::default());
        assert_eq!(moves.len(), 20);
        assert!(moves.iter().any(|&(i, m)| m.to_string() == "e2e4" && i == 12 * 64 + 28));

        // Black's ...e7e5 is e2e4 in model space.
        let b = Board::from_str("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let moves = legal_moves(&b);
        assert!(moves.iter().any(|&(i, m)| m.to_string() == "e7e5" && i == 12 * 64 + 28));

        // Black promotion a2a1q is a7a8q in model space (first promotion entry).
        let b = Board::from_str("k7/8/8/8/8/8/p7/7K b - - 0 1").unwrap();
        let moves = legal_moves(&b);
        assert!(moves.iter().any(|&(i, m)| m.to_string() == "a2a1q" && i == moves::FROM_TO));
    }
}
