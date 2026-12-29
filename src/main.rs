use std::io::{self, Write};

use maia3_uci::uci::Engine;

fn main() -> io::Result<()> {
    // Greeting on stderr for humans running the binary directly; GUIs ignore it.
    let banner = format!("Maia3-UCI {} — Maia-3 human-like UCI engine\n", env!("CARGO_PKG_VERSION"));
    io::stderr().write_all(banner.as_bytes()).ok();

    let stdin = io::stdin();
    let stdout = io::stdout();
    Engine::default().run(stdin.lock(), stdout.lock())
}
