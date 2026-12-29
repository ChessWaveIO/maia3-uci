//! A game position: a `chess::Board` plus the two pieces of state the `chess`
//! crate does not retain but Maia-3 and Syzygy need — the en-passant *target*
//! square (python-chess semantics) and the halfmove (50-move) clock.

use std::str::FromStr;

use anyhow::{anyhow, Result};
use chess::{Board, ChessMove, Piece, Rank, Square};

#[derive(Clone)]
pub struct Position {
    pub board: Board,
    /// En-passant target square, set on any double pawn push (independent of
    /// whether the capture is legal), matching python-chess `ep_square`.
    pub ep_target: Option<Square>,
    /// Halfmove clock for the 50-move rule.
    pub halfmove: u32,
    pub fullmove: u32,
}

impl Position {
    pub fn startpos() -> Self {
        Position {
            board: Board::default(),
            ep_target: None,
            halfmove: 0,
            fullmove: 1,
        }
    }

    /// Parse a full FEN, keeping the ep target and halfmove clock from the
    /// string (rather than the `chess` crate's legality-filtered version).
    pub fn from_fen(fen: &str) -> Result<Self> {
        let board = Board::from_str(fen).map_err(|e| anyhow!("invalid FEN: {e}"))?;
        let fields: Vec<&str> = fen.split_whitespace().collect();
        let ep_target = match fields.get(3) {
            Some(&"-") | None => None,
            Some(sq) => Some(Square::from_str(sq).map_err(|_| anyhow!("bad ep square: {sq}"))?),
        };
        let halfmove = fields.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let fullmove = fields.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        Ok(Position { board, ep_target, halfmove, fullmove })
    }

    /// Apply a move, updating the board, ep target and clocks the same way a
    /// real chess implementation would.
    pub fn make_move(&mut self, mv: ChessMove) {
        let src = mv.get_source();
        let dest = mv.get_dest();
        let piece = self.board.piece_on(src);
        let is_pawn = piece == Some(Piece::Pawn);
        let is_capture = self.board.piece_on(dest).is_some()
            || (is_pawn && Some(dest) == self.ep_target);

        // New en-passant target: only on a two-square pawn advance.
        let mut new_ep = None;
        if is_pawn {
            let sr = src.get_rank().to_index() as i32;
            let dr = dest.get_rank().to_index() as i32;
            if (dr - sr).abs() == 2 {
                let mid = Rank::from_index(((sr + dr) / 2) as usize);
                new_ep = Some(Square::make_square(mid, src.get_file()));
            }
        }

        if self.board.side_to_move() == chess::Color::Black {
            self.fullmove += 1;
        }
        self.halfmove = if is_pawn || is_capture { 0 } else { self.halfmove + 1 };
        self.board = self.board.make_move_new(mv);
        self.ep_target = new_ep;
    }

    /// Number of pieces on the board (for tablebase eligibility).
    pub fn piece_count(&self) -> u32 {
        self.board.combined().popcnt()
    }

    /// Find the legal move matching a UCI string, if any.
    pub fn parse_uci(&self, uci: &str) -> Option<ChessMove> {
        let from = Square::from_str(uci.get(0..2)?).ok()?;
        let to = Square::from_str(uci.get(2..4)?).ok()?;
        let promo = match uci.as_bytes().get(4) {
            Some(b'q') => Some(Piece::Queen),
            Some(b'r') => Some(Piece::Rook),
            Some(b'b') => Some(Piece::Bishop),
            Some(b'n') => Some(Piece::Knight),
            _ => None,
        };
        let mv = ChessMove::new(from, to, promo);
        self.board.legal(mv).then_some(mv)
    }
}
