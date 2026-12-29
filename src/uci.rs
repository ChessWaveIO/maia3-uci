//! Minimal UCI front-end for Maia-3.
//!
//! Maia-3 is a move-prediction model, not a search engine, so "search" here is
//! a single forward pass: the engine plays the move the model finds most human
//! for the configured Elo (or samples from the predicted distribution when
//! `Temperature` is above zero). Syzygy tablebases can optionally take over (or
//! constrain) play in the endgame.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chess::{BoardStatus, ChessMove, MoveGen};

use crate::encoding::{push_history, tokenize, BoardTokens};
use crate::model::{embedded_weights, win_prob_to_cp, Device, Maia3, ModelSource, Wdl, MODEL_KINDS};
use crate::position::Position;
use crate::syzygy::{Syzygy, TbWdl};

const NAME: &str = "Maia3-UCI";
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The model used until `setoption name Model` says otherwise: the embedded
/// one in a single-model release build (the smallest if several are embedded),
/// else `5m`, loaded from `ModelDir`.
fn default_model() -> &'static str {
    MODEL_KINDS.iter().copied().find(|k| embedded_weights(k).is_some()).unwrap_or("5m")
}

pub struct Engine {
    pos: Position,
    /// Tokenised positions leading to `pos`, oldest first, `pos` itself last.
    /// Capped at [`HISTORY`] entries.
    history: Vec<BoardTokens>,

    // Configuration.
    model_dir: PathBuf,
    model_kind: String,
    device: Device,
    threads: usize,
    self_elo: i64,
    opp_elo: i64,
    temperature: f32,
    top_p: f32,
    use_history: bool,
    multipv: usize,
    pv_depth: usize,
    show_wdl: bool,
    use_syzygy_root: bool,
    human_blend: bool,

    // Lazily-built resources.
    maia: Option<Maia3>,
    maia_dirty: bool,
    tb: Option<Syzygy>,
    rng: Rng,
}

impl Default for Engine {
    fn default() -> Self {
        let pos = Position::startpos();
        let history = vec![tokenize(&pos.board)];
        Engine {
            pos,
            history,
            model_dir: PathBuf::from("models"),
            model_kind: default_model().to_string(),
            device: Device::Auto,
            threads: 1,
            self_elo: 1500,
            opp_elo: 1500,
            temperature: 0.0,
            top_p: 1.0,
            use_history: true,
            multipv: 1,
            pv_depth: 8,
            show_wdl: true,
            use_syzygy_root: true,
            human_blend: false,
            maia: None,
            maia_dirty: true,
            tb: None,
            rng: Rng::from_entropy(),
        }
    }
}

impl Engine {
    pub fn run<R: BufRead, W: Write>(&mut self, input: R, mut out: W) -> std::io::Result<()> {
        for line in input.lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let cmd = parts.next().unwrap_or("");
            match cmd {
                "uci" => self.cmd_uci(&mut out)?,
                "isready" => {
                    // Load the model here rather than on the first `go`, so the
                    // (one-off) load time is not charged to the first move.
                    self.ensure_model(&mut out)?;
                    writeln!(out, "readyok")?
                }
                "ucinewgame" => self.set_position(Position::startpos()),
                "setoption" => self.cmd_setoption(line, &mut out)?,
                "position" => self.cmd_position(line, &mut out)?,
                "go" => self.cmd_go(line, &mut out)?,
                "stop" => {} // single-shot; nothing to interrupt
                "d" | "display" => writeln!(out, "{}", self.pos.board)?,
                "quit" | "exit" => break,
                _ => {} // ignore unknown
            }
            out.flush()?;
        }
        Ok(())
    }

    fn cmd_uci<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        writeln!(out, "id name {NAME} {VERSION}")?;
        writeln!(out, "id author chesswave (Maia-3 by CSSLab)")?;
        let vars: String = MODEL_KINDS.iter().map(|k| format!(" var {k}")).collect();
        writeln!(out, "option name Model type combo default {}{vars}", default_model())?;
        writeln!(out, "option name ModelDir type string default models")?;
        writeln!(out, "option name Device type combo default auto var auto var cpu var cuda")?;
        writeln!(out, "option name Threads type spin default 1 min 1 max 64")?;
        writeln!(out, "option name Elo type spin default 1500 min 0 max 5000")?;
        writeln!(out, "option name SelfElo type spin default 1500 min 0 max 5000")?;
        writeln!(out, "option name OppoElo type spin default 1500 min 0 max 5000")?;
        writeln!(out, "option name UCI_Elo type spin default 1500 min 0 max 5000")?;
        writeln!(out, "option name UCI_LimitStrength type check default true")?;
        writeln!(out, "option name Temperature type string default 0")?;
        writeln!(out, "option name TopP type string default 1")?;
        writeln!(out, "option name UseHistory type check default true")?;
        writeln!(out, "option name MultiPV type spin default 1 min 1 max 20")?;
        writeln!(out, "option name PVDepth type spin default 8 min 1 max 20")?;
        writeln!(out, "option name UCI_ShowWDL type check default true")?;
        writeln!(out, "option name SyzygyPath type string default <empty>")?;
        writeln!(out, "option name UseSyzygyAtRoot type check default true")?;
        writeln!(out, "option name SyzygyHumanBlend type check default false")?;
        writeln!(out, "uciok")?;
        Ok(())
    }

    fn cmd_setoption<W: Write>(&mut self, line: &str, out: &mut W) -> std::io::Result<()> {
        // setoption name <Name> [value <Value>]
        let (name, value) = parse_setoption(line);
        match name.to_ascii_lowercase().as_str() {
            "model" => {
                // Accept "5m" as well as upstream-style aliases like "maia3-5m".
                let v = value.trim().to_ascii_lowercase();
                let v = v.strip_prefix("maia3-").unwrap_or(&v).to_string();
                if MODEL_KINDS.contains(&v.as_str()) {
                    if v != self.model_kind {
                        self.model_kind = v;
                        self.maia_dirty = true;
                    }
                } else {
                    writeln!(out, "info string unknown Model '{}'; use one of {}", value.trim(), MODEL_KINDS.join(", "))?;
                }
            }
            "modeldir" => {
                self.model_dir = PathBuf::from(value.trim());
                self.maia_dirty = true;
            }
            "device" => {
                if let Some(d) = Device::parse(&value) {
                    if d != self.device {
                        self.device = d;
                        self.maia_dirty = true;
                    }
                }
            }
            "threads" => {
                if let Ok(t) = value.trim().parse::<usize>() {
                    let t = t.max(1);
                    if t != self.threads {
                        self.threads = t;
                        self.maia_dirty = true;
                    }
                }
            }
            "elo" => {
                if let Ok(e) = value.trim().parse() {
                    self.self_elo = e;
                    self.opp_elo = e;
                }
            }
            "selfelo" | "uci_elo" => {
                if let Ok(e) = value.trim().parse() {
                    self.self_elo = e;
                }
            }
            // "OppoElo" is the upstream Maia-3 name; "OppElo" is what maia2-uci uses.
            "oppoelo" | "oppelo" => {
                if let Ok(e) = value.trim().parse() {
                    self.opp_elo = e;
                }
            }
            "temperature" => {
                if let Ok(t) = value.trim().parse::<f32>() {
                    if t.is_finite() {
                        self.temperature = t.max(0.0);
                    }
                }
            }
            "topp" => {
                if let Ok(p) = value.trim().parse::<f32>() {
                    if p.is_finite() {
                        self.top_p = p.clamp(0.0, 1.0);
                    }
                }
            }
            "usehistory" => self.use_history = parse_bool(&value),
            "multipv" => {
                if let Ok(n) = value.trim().parse::<usize>() {
                    self.multipv = n.clamp(1, 20);
                }
            }
            "pvdepth" => {
                if let Ok(n) = value.trim().parse::<usize>() {
                    self.pv_depth = n.clamp(1, 20);
                }
            }
            "uci_showwdl" => self.show_wdl = parse_bool(&value),
            "syzygypath" => self.set_syzygy(&value, out)?,
            "usesyzygyatroot" => self.use_syzygy_root = parse_bool(&value),
            "syzygyhumanblend" => self.human_blend = parse_bool(&value),
            _ => {}
        }
        Ok(())
    }

    fn set_syzygy<W: Write>(&mut self, value: &str, out: &mut W) -> std::io::Result<()> {
        let path = value.trim();
        if path.is_empty() || path == "<empty>" {
            self.tb = None;
            return Ok(());
        }
        // Drop any existing tablebase first (Fathom is a global singleton).
        self.tb = None;
        match Syzygy::load(path) {
            Ok(tb) => {
                writeln!(out, "info string Syzygy: probing up to {}-man", tb.max_pieces())?;
                self.tb = Some(tb);
            }
            Err(e) => writeln!(out, "info string Syzygy load failed: {e}")?,
        }
        Ok(())
    }

    /// Replace the current position and restart the history from it.
    fn set_position(&mut self, pos: Position) {
        self.history.clear();
        self.history.push(tokenize(&pos.board));
        self.pos = pos;
    }

    fn cmd_position<W: Write>(&mut self, line: &str, out: &mut W) -> std::io::Result<()> {
        let rest = line.strip_prefix("position").unwrap_or("").trim();
        let moves_idx = rest.find(" moves ").or_else(|| {
            if rest.ends_with(" moves") { Some(rest.len() - 6) } else { None }
        });
        let (head, moves_str) = match moves_idx {
            Some(i) => (rest[..i].trim(), rest[i..].trim_start_matches(" moves").trim()),
            None => (rest, ""),
        };

        if head == "startpos" {
            self.set_position(Position::startpos());
        } else if let Some(fen) = head.strip_prefix("fen ") {
            match Position::from_fen(fen.trim()) {
                Ok(p) => self.set_position(p),
                Err(e) => {
                    writeln!(out, "info string {e}")?;
                    return Ok(());
                }
            }
        }

        for uci in moves_str.split_whitespace() {
            match self.pos.parse_uci(uci) {
                Some(mv) => {
                    self.pos.make_move(mv);
                    push_history(&mut self.history, &self.pos.board);
                }
                None => {
                    writeln!(out, "info string illegal/unparsed move: {uci}")?;
                    break;
                }
            }
        }
        Ok(())
    }

    /// Locate the ONNX model file. Tries the configured `ModelDir` first, then
    /// falls back to `models/` (and the bare directory) next to the executable,
    /// so a packaged bundle works regardless of the working directory.
    fn resolve_model_path(&self) -> PathBuf {
        let fname = format!("maia3-{}.onnx", self.model_kind);
        let configured = self.model_dir.join(&fname);
        if configured.exists() {
            return configured;
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                for cand in [dir.join("models").join(&fname), dir.join(&fname)] {
                    if cand.exists() {
                        return cand;
                    }
                }
            }
        }
        configured
    }

    /// Ensure the model is loaded (lazily, reloading on config change).
    fn ensure_model<W: Write>(&mut self, out: &mut W) -> std::io::Result<()> {
        if !self.maia_dirty && self.maia.is_some() {
            return Ok(());
        }
        // Prefer an on-disk model (configured dir or next to the exe); fall
        // back to weights compiled into the binary so a bare binary still
        // works with no external files.
        let path = self.resolve_model_path();
        let source = if path.exists() {
            Some((ModelSource::File(&path), path.display().to_string()))
        } else {
            embedded_weights(&self.model_kind)
                .map(|b| (ModelSource::Memory(b), format!("embedded:{}", self.model_kind)))
        };

        match source {
            None => {
                writeln!(
                    out,
                    "info string model load failed: {} not found and no embedded weights for '{}'",
                    path.display(),
                    self.model_kind
                )?;
                self.maia = None;
            }
            Some((src, desc)) => match Maia3::load(src, self.device, self.threads) {
                Ok(loaded) => {
                    if let Some(note) = &loaded.note {
                        writeln!(out, "info string {note}")?;
                    }
                    writeln!(out, "info string loaded {desc} on {:?}", loaded.device)?;
                    self.maia = Some(loaded.engine);
                }
                Err(e) => {
                    writeln!(out, "info string model load failed: {e}")?;
                    self.maia = None;
                }
            },
        }
        // Either way, do not retry until the configuration changes.
        self.maia_dirty = false;
        out.flush()
    }

    fn cmd_go<W: Write>(&mut self, _line: &str, out: &mut W) -> std::io::Result<()> {
        self.ensure_model(out)?;
        let bestmove = self.pick_move(out)?;
        match bestmove {
            Some(mv) => writeln!(out, "bestmove {mv}")?,
            None => writeln!(out, "bestmove (none)")?,
        }
        Ok(())
    }

    /// Decide on a move and emit `info` lines. Returns `None` only when the
    /// position is terminal (no legal moves).
    fn pick_move<W: Write>(&mut self, out: &mut W) -> std::io::Result<Option<ChessMove>> {
        // Without a working model, fall back to the first legal move.
        let Some(maia) = self.maia.as_mut() else {
            return Ok(MoveGen::new_legal(&self.pos.board).next());
        };

        let ctx = Rollout {
            self_elo: self.self_elo,
            opp_elo: self.opp_elo,
            pv_depth: self.pv_depth,
            use_history: self.use_history,
        };
        let multipv = self.multipv;
        let show_wdl = self.show_wdl;

        let root_history = model_history(&self.history, ctx.use_history);
        let eval = match maia.evaluate(&self.pos.board, root_history, ctx.self_elo, ctx.opp_elo) {
            Ok(Some(e)) => e,
            Ok(None) => return Ok(None),
            Err(e) => {
                writeln!(out, "info string inference error: {e}")?;
                return Ok(MoveGen::new_legal(&self.pos.board).next());
            }
        };

        // Build a multi-ply principal variation for each of the top-`multipv`
        // candidate moves by greedily rolling out Maia-3's most-human reply for
        // each side, and score every line with a 1-ply lookahead (play the move,
        // evaluate the reply position, take the root side's predicted
        // win/draw/loss). This is not a search, but it gives Stockfish/Leela-style
        // `pv` + `score cp` + `wdl` lines that are genuinely useful for analysis.
        // Lines stay ordered most-human first.
        //
        // Each line is emitted (and flushed) the moment it is computed, so a GUI
        // sees the analysis stream in rather than appear all at once.
        let k = multipv.min(eval.ranked.len());
        let start = Instant::now();
        let mut nodes: u64 = 1; // the root evaluation
        let mut lines: Vec<Line> = Vec::with_capacity(k);
        for i in 0..k {
            let (mv0, policy) = eval.ranked[i];
            let line = build_one_line(maia, &self.pos, &self.history, mv0, policy, &ctx, &mut nodes);
            // Maia-specific extras go on their own `info string` line. The main
            // line must end with `pv ...` because everything after `pv` is parsed
            // by GUIs as principal-variation moves.
            writeln!(
                out,
                "info string multipv {} move_prob {:.4} win {:.4} draw {:.4} loss {:.4}",
                i + 1,
                line.policy,
                line.wdl.win,
                line.wdl.draw,
                line.wdl.loss,
            )?;
            write_info_line(out, i + 1, &line, start, nodes, show_wdl)?;
            lines.push(line);
        }

        // Decide the move to play: Maia's most-human move, or a sample from the
        // predicted distribution when Temperature > 0. Syzygy may override it.
        let mut final_move = if self.temperature > 0.0 {
            sample_move(&eval.ranked, self.temperature, self.top_p, &mut self.rng)
        } else {
            eval.best
        };

        if self.use_syzygy_root {
            if let Some(tb) = self.tb.as_mut() {
                if tb.eligible(&self.pos) {
                    if self.human_blend {
                        // Keep Maia's most human move among result-preserving ones.
                        let legal: Vec<ChessMove> =
                            eval.ranked.iter().map(|&(m, _)| m).collect();
                        if let Some((wdl, set)) = tb.optimal_moves(&self.pos, &legal) {
                            let chosen = if set.contains(&final_move) {
                                final_move
                            } else {
                                eval.ranked
                                    .iter()
                                    .map(|&(m, _)| m)
                                    .find(|m| set.contains(m))
                                    .unwrap_or(eval.best)
                            };
                            writeln!(
                                out,
                                "info string Syzygy {} ({} optimal move(s)); human-blend pick {}",
                                wdl_str(wdl),
                                set.len(),
                                chosen
                            )?;
                            final_move = chosen;
                        }
                    } else if let Some(root) = tb.probe_root(&self.pos) {
                        let tb_cp = wdl_cp(root.wdl, root.dtz);
                        writeln!(
                            out,
                            "info string Syzygy {} dtz {}",
                            wdl_str(root.wdl),
                            root.dtz
                        )?;
                        // Principal line for the tablebase move, emitted last so it
                        // is the most recent `pv` a GUI sees before `bestmove`.
                        writeln!(
                            out,
                            "info depth 1 seldepth 1 multipv 1 score cp {} nodes 1 pv {}",
                            tb_cp,
                            root.best,
                        )?;
                        out.flush()?;
                        return Ok(Some(root.best));
                    }
                }
            }
        }

        // Emit the principal `info` line for the move actually played, last of all,
        // so a GUI's most recent `pv` line begins with `bestmove`.
        let principal = match lines.into_iter().find(|l| l.moves.first() == Some(&final_move)) {
            Some(l) => l,
            None => {
                // The chosen move was outside the top-`multipv` lines (a sampled
                // move or a Syzygy human-blend pick); roll one out so it still
                // gets a `pv` line.
                let policy = eval
                    .ranked
                    .iter()
                    .find(|&&(m, _)| m == final_move)
                    .map(|&(_, p)| p)
                    .unwrap_or(0.0);
                build_one_line(maia, &self.pos, &self.history, final_move, policy, &ctx, &mut nodes)
            }
        };
        write_info_line(out, 1, &principal, start, nodes, show_wdl)?;

        Ok(Some(final_move))
    }
}

/// The slice of `history` the model should see: all of it, or — with
/// `UseHistory` off — only the current position (which the encoder then repeats
/// into every history slot, the reference engine's default behaviour).
fn model_history(history: &[BoardTokens], use_history: bool) -> &[BoardTokens] {
    if use_history {
        history
    } else {
        &history[history.len() - 1..]
    }
}

/// Settings shared by every rollout of one `go`.
struct Rollout {
    self_elo: i64,
    opp_elo: i64,
    pv_depth: usize,
    use_history: bool,
}

/// One analysed line: a principal variation, the root side's predicted
/// win/draw/loss after its first move, and the model's probability of that move.
struct Line {
    moves: Vec<ChessMove>,
    score_cp: i32,
    wdl: Wdl,
    policy: f32,
}

fn write_info_line<W: Write>(
    out: &mut W,
    multipv: usize,
    line: &Line,
    start: Instant,
    nodes: u64,
    show_wdl: bool,
) -> std::io::Result<()> {
    let pv: Vec<String> = line.moves.iter().map(|m| m.to_string()).collect();
    let time_ms = start.elapsed().as_millis().max(1) as u64;
    let nps = nodes * 1000 / time_ms;
    let wdl = if show_wdl {
        let [w, d, l] = line.wdl.permille();
        format!(" wdl {w} {d} {l}")
    } else {
        String::new()
    };
    // `pv` must be the final token group on the line.
    writeln!(
        out,
        "info depth {} seldepth {} multipv {} score cp {}{} time {} nodes {} nps {} pv {}",
        line.moves.len(),
        line.moves.len(),
        multipv,
        line.score_cp,
        wdl,
        time_ms,
        nodes,
        nps,
        pv.join(" "),
    )?;
    out.flush()
}

/// Elos for a rollout position: the side to move is always "self".
fn elos_for(stm: chess::Color, root_side: chess::Color, ctx: &Rollout) -> (i64, i64) {
    if stm == root_side {
        (ctx.self_elo, ctx.opp_elo)
    } else {
        (ctx.opp_elo, ctx.self_elo)
    }
}

/// Build one PV (with score) starting from root move `mv0`, greedily rolling out
/// Maia-3's most-human reply for each side. `nodes` is incremented per forward
/// pass so the caller can report search statistics.
fn build_one_line(
    maia: &mut Maia3,
    root: &Position,
    root_history: &[BoardTokens],
    mv0: ChessMove,
    policy: f32,
    ctx: &Rollout,
    nodes: &mut u64,
) -> Line {
    let root_side = root.board.side_to_move();
    let depth = ctx.pv_depth.max(1);

    let mut cur = root.clone();
    let mut history = root_history.to_vec();
    cur.make_move(mv0);
    push_history(&mut history, &cur.board);
    let mut moves = vec![mv0];
    // Root side's outcome prediction after `mv0`, set from the first reply eval.
    let mut wdl: Option<Wdl> = None;

    loop {
        match cur.board.status() {
            BoardStatus::Checkmate => {
                // Side to move is mated; whoever moved last won.
                wdl.get_or_insert(if cur.board.side_to_move() != root_side { Wdl::WIN } else { Wdl::LOSS });
                break;
            }
            BoardStatus::Stalemate => {
                wdl.get_or_insert(Wdl::DRAW);
                break;
            }
            BoardStatus::Ongoing => {}
        }
        // Always evaluate the first reply position (it scores `mv0`), then keep
        // going only while the PV is shorter than requested.
        if wdl.is_some() && moves.len() >= depth {
            break;
        }
        let (es, eo) = elos_for(cur.board.side_to_move(), root_side, ctx);
        *nodes += 1;
        let e = match maia.evaluate(&cur.board, model_history(&history, ctx.use_history), es, eo) {
            Ok(Some(e)) => e,
            _ => break,
        };
        // First reply: the model's prediction is from the opponent's point of
        // view, so flip it to get the root side's outcome after `mv0`.
        wdl.get_or_insert(e.wdl.flipped());
        if moves.len() >= depth {
            break;
        }
        moves.push(e.best);
        cur.make_move(e.best);
        push_history(&mut history, &cur.board);
    }

    let wdl = wdl.unwrap_or(Wdl::DRAW);
    Line { moves, score_cp: win_prob_to_cp(wdl.expected_score()), wdl, policy }
}

/// Sample a move from the ranked (most-probable first) distribution, the way
/// the reference engine does: temperature-scaled softmax, then optional
/// nucleus (top-p) truncation that always keeps the top move.
fn sample_move(ranked: &[(ChessMove, f32)], temperature: f32, top_p: f32, rng: &mut Rng) -> ChessMove {
    // softmax(logits / T) is proportional to p^(1/T).
    let inv_t = 1.0 / temperature.max(1e-6);
    let mut weights: Vec<f64> = ranked.iter().map(|&(_, p)| (p as f64).powf(inv_t as f64)).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return ranked[0].0;
    }
    for w in &mut weights {
        *w /= total;
    }

    let mut keep = weights.len();
    if top_p < 1.0 {
        let mut cumulative = 0.0;
        keep = 0;
        for &w in &weights {
            cumulative += w;
            if keep > 0 && cumulative > top_p as f64 {
                break;
            }
            keep += 1;
        }
    }

    let kept_total: f64 = weights[..keep].iter().sum();
    let mut x = rng.next_f64() * kept_total;
    for (i, &w) in weights[..keep].iter().enumerate() {
        if x < w {
            return ranked[i].0;
        }
        x -= w;
    }
    ranked[keep - 1].0
}

/// Small self-contained PRNG (splitmix64) for move sampling; avoids pulling in
/// a dependency for one `f64` per move.
struct Rng(u64);

impl Rng {
    fn from_entropy() -> Rng {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Rng(nanos ^ ((std::process::id() as u64) << 32))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn wdl_str(w: TbWdl) -> &'static str {
    match w {
        TbWdl::Loss => "loss",
        TbWdl::BlessedLoss => "blessed-loss",
        TbWdl::Draw => "draw",
        TbWdl::CursedWin => "cursed-win",
        TbWdl::Win => "win",
    }
}

/// A coarse centipawn score for a tablebase result.
fn wdl_cp(w: TbWdl, dtz: u16) -> i32 {
    match w {
        TbWdl::Win => 10_000 - dtz as i32,
        TbWdl::CursedWin => 100,
        TbWdl::Draw => 0,
        TbWdl::BlessedLoss => -100,
        TbWdl::Loss => -10_000 + dtz as i32,
    }
}

fn parse_bool(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on")
}

/// Parse `setoption name <Name> value <Value>` (value optional, may contain spaces).
fn parse_setoption(line: &str) -> (String, String) {
    let after = line.strip_prefix("setoption").unwrap_or("").trim();
    let after = after.strip_prefix("name").unwrap_or(after).trim();
    if let Some(vi) = after.find(" value ") {
        let name = after[..vi].trim().to_string();
        let value = after[vi + " value ".len()..].trim().to_string();
        (name, value)
    } else {
        (after.to_string(), String::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::HISTORY;
    use chess::{ChessMove, Square};

    fn mv(a: Square, b: Square) -> ChessMove {
        ChessMove::new(a, b, None)
    }

    #[test]
    fn sampling_respects_top_p_and_temperature() {
        let ranked = vec![(mv(Square::E2, Square::E4), 0.6), (mv(Square::D2, Square::D4), 0.3), (mv(Square::A2, Square::A3), 0.1)];
        let mut rng = Rng(1);
        // A tiny nucleus always keeps just the top move.
        for _ in 0..200 {
            assert_eq!(sample_move(&ranked, 1.0, 0.1, &mut rng), ranked[0].0);
        }
        // top_p = 0.95 keeps the first two (0.6 + 0.3 <= 0.95) and never the third.
        let mut seen = [0usize; 3];
        for _ in 0..2000 {
            let m = sample_move(&ranked, 1.0, 0.95, &mut rng);
            seen[ranked.iter().position(|r| r.0 == m).unwrap()] += 1;
        }
        assert!(seen[0] > seen[1] && seen[1] > 0 && seen[2] == 0, "{seen:?}");
        // A very low temperature is effectively argmax.
        for _ in 0..200 {
            assert_eq!(sample_move(&ranked, 0.01, 1.0, &mut rng), ranked[0].0);
        }
        // Full distribution: every move shows up roughly in proportion.
        let mut seen = [0usize; 3];
        for _ in 0..5000 {
            let m = sample_move(&ranked, 1.0, 1.0, &mut rng);
            seen[ranked.iter().position(|r| r.0 == m).unwrap()] += 1;
        }
        assert!((2700..3300).contains(&seen[0]) && (300..700).contains(&seen[2]), "{seen:?}");
    }

    #[test]
    fn history_is_capped_and_tracks_moves() {
        let mut e = Engine::default();
        let mut sink = Vec::new();
        e.cmd_position("position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7", &mut sink).unwrap();
        assert_eq!(e.history.len(), HISTORY);
        assert_eq!(*e.history.last().unwrap(), tokenize(&e.pos.board));
        assert_eq!(model_history(&e.history, false).len(), 1);
        e.cmd_position("position startpos", &mut sink).unwrap();
        assert_eq!(e.history.len(), 1);
    }
}
