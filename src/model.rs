//! Maia-3 model execution via ONNX Runtime (CPU or CUDA).

use std::cmp::Ordering;
use std::path::Path;

use anyhow::Result;
use chess::{Board, ChessMove};
use ort::execution_providers::CPUExecutionProvider;
#[cfg(feature = "cuda")]
use ort::execution_providers::CUDAExecutionProvider;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::Tensor;

use crate::encoding::{build_tokens, legal_moves, BoardTokens, TOKEN_DIM};

/// The released Maia-3 model sizes, smallest first.
pub const MODEL_KINDS: [&str; 3] = ["5m", "23m", "79m"];

/// Compute device for inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// Use CUDA if it initialises, otherwise CPU. The default.
    Auto,
    Cpu,
    /// CUDA with a device ordinal.
    Cuda(i32),
}

impl Device {
    pub fn parse(s: &str) -> Option<Device> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "auto" => Some(Device::Auto),
            "cpu" => Some(Device::Cpu),
            "cuda" | "gpu" => Some(Device::Cuda(0)),
            other => other
                .strip_prefix("cuda:")
                .and_then(|n| n.parse().ok())
                .map(Device::Cuda),
        }
    }
}

/// Win / draw / loss probabilities from some side's point of view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wdl {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
}

impl Wdl {
    pub const WIN: Wdl = Wdl { win: 1.0, draw: 0.0, loss: 0.0 };
    pub const DRAW: Wdl = Wdl { win: 0.0, draw: 1.0, loss: 0.0 };
    pub const LOSS: Wdl = Wdl { win: 0.0, draw: 0.0, loss: 1.0 };

    /// The same outcome distribution seen from the other side.
    pub fn flipped(self) -> Wdl {
        Wdl { win: self.loss, draw: self.draw, loss: self.win }
    }

    /// Expected score in `[0, 1]` (win = 1, draw = 1/2).
    pub fn expected_score(self) -> f32 {
        self.win + 0.5 * self.draw
    }

    /// `[win, draw, loss]` in permille, summing to exactly 1000 (UCI `wdl`).
    pub fn permille(self) -> [u32; 3] {
        let w = (self.win.clamp(0.0, 1.0) * 1000.0).round() as u32;
        let l = (self.loss.clamp(0.0, 1.0) * 1000.0).round() as u32;
        let (w, l) = (w.min(1000), l.min(1000));
        let l = l.min(1000 - w);
        [w, 1000 - w - l, l]
    }
}

/// The outcome of evaluating a single position.
pub struct Eval {
    /// Legal moves with their Maia-3 probability, sorted most-human first.
    pub ranked: Vec<(ChessMove, f32)>,
    /// The most likely move (`ranked[0]`).
    pub best: ChessMove,
    /// Predicted game outcome for the side to move. Note this is a prediction
    /// of how *human games* from this position end, not a search evaluation.
    pub wdl: Wdl,
}

pub struct Maia3 {
    session: Session,
}

/// Where to read the ONNX model bytes from.
#[derive(Clone, Copy)]
pub enum ModelSource<'a> {
    File(&'a Path),
    Memory(&'a [u8]),
}

/// Weights compiled into the binary (features `embed-5m`, `embed-23m`,
/// `embed-79m`, or `embed-weights` for all three), so the engine is fully
/// self-contained and needs no external model files.
#[allow(unused_variables)]
pub fn embedded_weights(kind: &str) -> Option<&'static [u8]> {
    #[cfg(feature = "embed-5m")]
    if kind == "5m" {
        return Some(&include_bytes!("../models/maia3-5m.onnx")[..]);
    }
    #[cfg(feature = "embed-23m")]
    if kind == "23m" {
        return Some(&include_bytes!("../models/maia3-23m.onnx")[..]);
    }
    #[cfg(feature = "embed-79m")]
    if kind == "79m" {
        return Some(&include_bytes!("../models/maia3-79m.onnx")[..]);
    }
    None
}

fn commit(mut builder: SessionBuilder, source: ModelSource) -> Result<Session> {
    Ok(match source {
        ModelSource::File(path) => builder.commit_from_file(path)?,
        ModelSource::Memory(bytes) => builder.commit_from_memory(bytes)?,
    })
}

/// Result of [`Maia3::load`]: the engine, the device actually in use, and an
/// optional note (e.g. when a requested GPU was unavailable and we fell back).
pub struct Loaded {
    pub engine: Maia3,
    pub device: Device,
    pub note: Option<String>,
}

impl Maia3 {
    // The builder combinators return an error parameterised by the builder
    // itself, which is not `Send`; flatten to `anyhow` messages throughout.
    fn base_builder(threads: usize) -> Result<SessionBuilder> {
        Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn commit_cpu(source: ModelSource, threads: usize) -> Result<Session> {
        let b = Self::base_builder(threads)?
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        commit(b, source)
    }

    // Attempt a CUDA session; `error_on_failure` turns a missing/incompatible
    // CUDA runtime into an `Err` we can detect and fall back from.
    #[cfg(feature = "cuda")]
    fn commit_cuda(source: ModelSource, id: i32, threads: usize) -> Result<Session> {
        let b = Self::base_builder(threads)?
            .with_execution_providers([CUDAExecutionProvider::default()
                .with_device_id(id)
                .build()
                .error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        commit(b, source)
    }

    fn cpu_loaded(source: ModelSource, threads: usize, note: Option<String>) -> Result<Loaded> {
        Ok(Loaded {
            engine: Maia3 { session: Self::commit_cpu(source, threads)? },
            device: Device::Cpu,
            note,
        })
    }

    /// Load an exported Maia-3 ONNX model onto the requested device.
    ///
    /// `Device::Auto` (the default) uses the GPU if it initialises and falls
    /// back to CPU otherwise; an explicit `Device::Cuda` that fails to
    /// initialise also falls back, but says why. The returned
    /// [`Loaded::device`]/`note` always report what actually happened, so the
    /// caller never silently runs on the wrong device.
    pub fn load(source: ModelSource, device: Device, threads: usize) -> Result<Loaded> {
        match device {
            Device::Cpu => Self::cpu_loaded(source, threads, None),

            Device::Auto => {
                #[cfg(feature = "cuda")]
                {
                    match Self::commit_cuda(source, 0, threads) {
                        Ok(session) => Ok(Loaded {
                            engine: Maia3 { session },
                            device: Device::Cuda(0),
                            note: None,
                        }),
                        Err(_) => Self::cpu_loaded(
                            source,
                            threads,
                            Some("no usable CUDA device; running on CPU".to_string()),
                        ),
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Self::cpu_loaded(source, threads, None)
                }
            }

            Device::Cuda(id) => {
                #[cfg(feature = "cuda")]
                {
                    match Self::commit_cuda(source, id, threads) {
                        Ok(session) => Ok(Loaded {
                            engine: Maia3 { session },
                            device: Device::Cuda(id),
                            note: None,
                        }),
                        Err(e) => Self::cpu_loaded(
                            source,
                            threads,
                            Some(format!(
                                "CUDA unavailable ({e}); falling back to CPU. \
                                 The GPU build needs CUDA 12 + cuDNN 9 on the library path."
                            )),
                        ),
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = id;
                    anyhow::bail!(
                        "CUDA was requested but this binary was built without the `cuda` feature. \
                         Rebuild with `--features cuda`."
                    );
                }
            }
        }
    }

    /// Evaluate a position.
    ///
    /// `history` is the tokenised position history, oldest first, ending with
    /// `board` itself (see [`crate::encoding::build_tokens`]); pass a single
    /// entry to evaluate the position with no history. `elo_self` is the Elo of
    /// the side to move, `elo_oppo` its opponent's; the model clamps both to
    /// `0..=5000`.
    ///
    /// Returns `None` if there are no legal moves (checkmate or stalemate).
    pub fn evaluate(
        &mut self,
        board: &Board,
        history: &[BoardTokens],
        elo_self: i64,
        elo_oppo: i64,
    ) -> Result<Option<Eval>> {
        let legal = legal_moves(board);
        if legal.is_empty() {
            return Ok(None);
        }

        let tokens = Tensor::from_array((vec![1_i64, 64, TOKEN_DIM as i64], build_tokens(history)))?;
        let es = Tensor::from_array((vec![1_i64], vec![elo_self]))?;
        let eo = Tensor::from_array((vec![1_i64], vec![elo_oppo]))?;

        let outputs = self.session.run(ort::inputs![
            "tokens" => tokens,
            "elo_self" => es,
            "elo_oppo" => eo,
        ])?;

        let (_, logits) = outputs["logits_move"].try_extract_tensor::<f32>()?;
        let (_, value) = outputs["logits_value"].try_extract_tensor::<f32>()?;

        // Reference: illegal logits are masked to -inf, then softmax — i.e. a
        // softmax over the legal moves only.
        let maxv = legal.iter().map(|&(i, _)| logits[i]).fold(f32::NEG_INFINITY, f32::max);
        let mut ranked: Vec<(ChessMove, f32)> =
            legal.iter().map(|&(i, mv)| (mv, (logits[i] - maxv).exp())).collect();
        let sum: f32 = ranked.iter().map(|&(_, e)| e).sum();
        for r in &mut ranked {
            r.1 /= sum;
        }
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        let best = ranked[0].0;

        // Value head: logits for [loss, draw, win] of the side to move.
        let vmax = value[0].max(value[1]).max(value[2]);
        let e: [f32; 3] = [(value[0] - vmax).exp(), (value[1] - vmax).exp(), (value[2] - vmax).exp()];
        let vsum = e[0] + e[1] + e[2];
        let wdl = Wdl { win: e[2] / vsum, draw: e[1] / vsum, loss: e[0] / vsum };

        Ok(Some(Eval { ranked, best, wdl }))
    }
}

/// Convert an expected score to a UCI centipawn score using the standard
/// logistic relationship `p = 1 / (1 + 10^(-cp/400))`.
pub fn win_prob_to_cp(p: f32) -> i32 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    let cp = 400.0 * (p / (1.0 - p)).log10();
    cp.round().clamp(-10_000.0, 10_000.0) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wdl_permille_sums_to_1000() {
        for w in [Wdl { win: 0.3335, draw: 0.3335, loss: 0.333 }, Wdl::WIN, Wdl::DRAW, Wdl::LOSS,
                  Wdl { win: 0.9996, draw: 0.0, loss: 0.0006 }] {
            let p = w.permille();
            assert_eq!(p.iter().sum::<u32>(), 1000, "{w:?} -> {p:?}");
        }
        assert_eq!(Wdl::WIN.flipped(), Wdl::LOSS);
    }

    #[test]
    fn cp_is_symmetric() {
        assert_eq!(win_prob_to_cp(0.5), 0);
        assert_eq!(win_prob_to_cp(0.75), -win_prob_to_cp(0.25));
    }
}
