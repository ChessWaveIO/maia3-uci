//! The Maia-3 move vocabulary.
//!
//! Maia-3 emits a logit for every (from, to) square pair — `64 * 64` entries,
//! indexed `from * 64 + to` — followed by 256 promotion entries: for each
//! source file, each destination file and each of `q, r, b, n`, the move from
//! rank 7 to rank 8. Because the board is always presented from the side to
//! move's point of view, only "white" promotions exist. This mirrors
//! `maia3.utils.get_all_possible_moves()`; the layout is regular, so indices
//! are computed arithmetically rather than looked up.

use chess::Piece;

/// Number of plain from-to entries.
pub const FROM_TO: usize = 64 * 64;
/// Total vocabulary size (the model's policy output dimension).
pub const VOCAB: usize = FROM_TO + 8 * 8 * 4;

/// Vocabulary index of a move given in *model space* (side to move = White).
/// `from`/`to` are square indices (`a1 = 0`, `h8 = 63`).
pub fn index(from: usize, to: usize, promotion: Option<Piece>) -> usize {
    match promotion {
        None => from * 64 + to,
        Some(piece) => {
            let p = match piece {
                Piece::Queen => 0,
                Piece::Rook => 1,
                Piece::Bishop => 2,
                Piece::Knight => 3,
                // Not a legal promotion piece; fall back to the plain entry.
                _ => return from * 64 + to,
            };
            FROM_TO + ((from % 8) * 8 + (to % 8)) * 4 + p
        }
    }
}

/// UCI string for a vocabulary index (model space). Used by tests and debugging.
pub fn uci_at(idx: usize) -> Option<String> {
    let sq = |s: usize| format!("{}{}", (b'a' + (s % 8) as u8) as char, s / 8 + 1);
    if idx < FROM_TO {
        Some(format!("{}{}", sq(idx / 64), sq(idx % 64)))
    } else if idx < VOCAB {
        let r = idx - FROM_TO;
        let (ff, ft, p) = (r / 32, (r / 4) % 8, r % 4);
        Some(format!(
            "{}7{}8{}",
            (b'a' + ff as u8) as char,
            (b'a' + ft as u8) as char,
            ['q', 'r', 'b', 'n'][p]
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_has_expected_size() {
        assert_eq!(VOCAB, 4352);
    }

    #[test]
    fn layout_matches_reference() {
        // get_all_possible_moves(): a1a1, a1b1, ... then a7a8q, a7a8r, ...
        assert_eq!(uci_at(0).as_deref(), Some("a1a1"));
        assert_eq!(uci_at(1).as_deref(), Some("a1b1"));
        assert_eq!(uci_at(64).as_deref(), Some("b1a1"));
        assert_eq!(uci_at(4095).as_deref(), Some("h8h8"));
        assert_eq!(uci_at(4096).as_deref(), Some("a7a8q"));
        assert_eq!(uci_at(4099).as_deref(), Some("a7a8n"));
        assert_eq!(uci_at(4100).as_deref(), Some("a7b8q"));
        assert_eq!(uci_at(4351).as_deref(), Some("h7h8n"));
        assert_eq!(uci_at(4352), None);
    }

    #[test]
    fn index_roundtrip() {
        // e2e4: e2 = 12, e4 = 28.
        assert_eq!(uci_at(index(12, 28, None)).as_deref(), Some("e2e4"));
        // e7e8q: e7 = 52, e8 = 60.
        assert_eq!(uci_at(index(52, 60, Some(Piece::Queen))).as_deref(), Some("e7e8q"));
        // b7a8n: b7 = 49, a8 = 56.
        assert_eq!(uci_at(index(49, 56, Some(Piece::Knight))).as_deref(), Some("b7a8n"));
    }
}
