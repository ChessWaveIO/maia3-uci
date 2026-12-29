//! Maia-3 as a standalone UCI engine.
//!
//! Maia-3 (CSSLab, ICLR 2026) is a family of chess transformers that predict
//! the move a human player of a given Elo would make. This crate runs the
//! exported ONNX models behind a UCI front-end, with optional Syzygy tablebase
//! support. No Python or PyTorch is involved at runtime.

pub mod encoding;
pub mod model;
pub mod moves;
pub mod position;
pub mod syzygy;
pub mod uci;
