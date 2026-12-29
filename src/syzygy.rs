//! Syzygy endgame tablebase probing via Fathom (MIT-licensed, vendored by the
//! `fathom-syzygy` crate). Used at the root to play perfect endgames, or — in
//! "human blend" mode — to restrict Maia-3 to the set of moves that preserve
//! the game-theoretic result.

use std::ops::Not;

use anyhow::{Context, Result};
use chess::{BoardStatus, ChessMove, Color, File, Piece, Rank, Square};
use fathom_syzygy::{
    Fathom, PromotionPiece, Wdl, CASTLE_BLACK_KINGSIDE, CASTLE_BLACK_QUEENSIDE,
    CASTLE_WHITE_KINGSIDE, CASTLE_WHITE_QUEENSIDE, Position as FathomPosition,
};

use crate::position::Position;

pub use fathom_syzygy::Wdl as TbWdl;

pub struct Syzygy {
    fathom: Fathom,
    max_pieces: u32,
}

/// Result of a root tablebase probe.
pub struct TbRoot {
    pub wdl: Wdl,
    pub dtz: u16,
    pub best: ChessMove,
}

impl Syzygy {
    /// Initialise tablebases from a path (Fathom accepts `;`-separated dirs).
    pub fn load(path: &str) -> Result<Self> {
        let fathom = Fathom::new(path).map_err(|e| anyhow::anyhow!("{e}"))
            .context("failed to initialise Syzygy tablebases")?;
        let max_pieces = fathom.max_pieces();
        Ok(Syzygy { fathom, max_pieces })
    }

    pub fn max_pieces(&self) -> u32 {
        self.max_pieces
    }

    /// Whether a position is a candidate for probing (few enough pieces and no
    /// castling rights, which Syzygy assumes).
    pub fn eligible(&self, pos: &Position) -> bool {
        let no_castling = pos.board.castle_rights(Color::White).has_kingside().not()
            && pos.board.castle_rights(Color::White).has_queenside().not()
            && pos.board.castle_rights(Color::Black).has_kingside().not()
            && pos.board.castle_rights(Color::Black).has_queenside().not();
        self.max_pieces > 0 && pos.piece_count() <= self.max_pieces && no_castling
    }

    /// DTZ-optimal root probe: returns the WDL, DTZ and the single best move.
    pub fn probe_root(&mut self, pos: &Position) -> Option<TbRoot> {
        if !self.eligible(pos) {
            return None;
        }
        let fpos = to_fathom(pos);
        let (mut root, _) = self.fathom.get_probers();
        let res = root.probe(&fpos)?;
        let best = fathom_move_to_chess(pos, res.best_move)?;
        Some(TbRoot { wdl: res.wdl, dtz: res.dtz, best })
    }

    /// WDL of a non-terminal position, from the side-to-move's perspective.
    fn probe_wdl(&mut self, pos: &Position) -> Option<Wdl> {
        if !self.eligible(pos) {
            return None;
        }
        let fpos = to_fathom(pos);
        let (_, prober) = self.fathom.get_probers();
        prober.probe(&fpos)
    }

    /// Among `legal` moves, return the best achievable WDL (from the side to
    /// move) and every move that achieves it. This lets a caller keep Maia-3's
    /// human move whenever it does not throw away the result.
    pub fn optimal_moves(
        &mut self,
        pos: &Position,
        legal: &[ChessMove],
    ) -> Option<(Wdl, Vec<ChessMove>)> {
        if !self.eligible(pos) {
            return None;
        }

        let mut best: Option<Wdl> = None;
        let mut scored: Vec<(ChessMove, Wdl)> = Vec::with_capacity(legal.len());

        for &mv in legal {
            let mut child = pos.clone();
            child.make_move(mv);

            // Resolve terminal children directly; the prober expects a position
            // with moves available.
            let mover_val = match child.board.status() {
                BoardStatus::Checkmate => Wdl::Win, // we just delivered mate
                BoardStatus::Stalemate => Wdl::Draw,
                BoardStatus::Ongoing => negate(self.probe_wdl(&child)?),
            };
            scored.push((mv, mover_val));
            best = Some(best.map_or(mover_val, |b| b.max(mover_val)));
        }

        let best = best?;
        let moves = scored
            .into_iter()
            .filter(|&(_, w)| w == best)
            .map(|(mv, _)| mv)
            .collect();
        Some((best, moves))
    }
}

fn negate(w: Wdl) -> Wdl {
    match w {
        Wdl::Loss => Wdl::Win,
        Wdl::BlessedLoss => Wdl::CursedWin,
        Wdl::Draw => Wdl::Draw,
        Wdl::CursedWin => Wdl::BlessedLoss,
        Wdl::Win => Wdl::Loss,
    }
}

fn bb(b: &chess::BitBoard) -> u64 {
    b.0
}

fn to_fathom(pos: &Position) -> FathomPosition {
    let board = &pos.board;
    let mut castling = 0u32;
    if board.castle_rights(Color::White).has_kingside() {
        castling |= CASTLE_WHITE_KINGSIDE;
    }
    if board.castle_rights(Color::White).has_queenside() {
        castling |= CASTLE_WHITE_QUEENSIDE;
    }
    if board.castle_rights(Color::Black).has_kingside() {
        castling |= CASTLE_BLACK_KINGSIDE;
    }
    if board.castle_rights(Color::Black).has_queenside() {
        castling |= CASTLE_BLACK_QUEENSIDE;
    }

    FathomPosition {
        white: bb(board.color_combined(Color::White)),
        black: bb(board.color_combined(Color::Black)),
        kings: bb(board.pieces(Piece::King)),
        queens: bb(board.pieces(Piece::Queen)),
        rooks: bb(board.pieces(Piece::Rook)),
        bishops: bb(board.pieces(Piece::Bishop)),
        knights: bb(board.pieces(Piece::Knight)),
        pawns: bb(board.pieces(Piece::Pawn)),
        rule50: pos.halfmove,
        castling,
        ep: pos.ep_target.map(|s| s.to_index() as u32).unwrap_or(0),
        turn: if board.side_to_move() == Color::White { 1 } else { 0 },
    }
}

fn square_from_index(idx: u8) -> Square {
    Square::make_square(
        Rank::from_index((idx / 8) as usize),
        File::from_index((idx % 8) as usize),
    )
}

/// Convert a Fathom move (from/to/promotion) back into a `chess::ChessMove`,
/// validating it against the position's legal moves.
fn fathom_move_to_chess(pos: &Position, mv: fathom_syzygy::Move) -> Option<ChessMove> {
    let from = square_from_index(u8::from(mv.from));
    let to = square_from_index(u8::from(mv.to));
    let promo = match mv.promote {
        PromotionPiece::None => None,
        PromotionPiece::Knight => Some(Piece::Knight),
        PromotionPiece::Bishop => Some(Piece::Bishop),
        PromotionPiece::Rook => Some(Piece::Rook),
        PromotionPiece::Queen => Some(Piece::Queen),
    };
    let candidate = ChessMove::new(from, to, promo);
    if pos.board.legal(candidate) {
        Some(candidate)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    #[test]
    fn fathom_position_startpos() {
        let p = Position::startpos();
        let f = to_fathom(&p);
        assert_eq!(f.white.count_ones(), 16);
        assert_eq!(f.black.count_ones(), 16);
        assert_eq!(f.kings.count_ones(), 2);
        assert_eq!(f.pawns.count_ones(), 16);
        assert_eq!(f.turn, 1, "white to move");
        assert_eq!(f.ep, 0, "no en passant");
        assert_eq!(
            f.castling,
            CASTLE_WHITE_KINGSIDE
                | CASTLE_WHITE_QUEENSIDE
                | CASTLE_BLACK_KINGSIDE
                | CASTLE_BLACK_QUEENSIDE
        );
    }

    #[test]
    fn fathom_position_black_to_move_with_ep() {
        // After 1.e4, Black to move, ep target e3 (square index 20).
        let p = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
            .unwrap();
        let f = to_fathom(&p);
        assert_eq!(f.turn, 0, "black to move");
        assert_eq!(f.ep, 20, "e3");
    }

    #[test]
    fn fathom_endgame_bitboards() {
        // White: Kd2, Qf2; Black: Ke5.
        let p = Position::from_fen("8/8/8/4k3/8/8/3K1Q2/8 w - - 0 1").unwrap();
        let f = to_fathom(&p);
        assert_eq!(f.white.count_ones(), 2);
        assert_eq!(f.black.count_ones(), 1);
        assert_eq!(f.queens.count_ones(), 1);
        assert_eq!(f.castling, 0);
    }
}
