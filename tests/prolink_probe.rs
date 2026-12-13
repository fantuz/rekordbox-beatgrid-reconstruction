// Pipe one PQTZ payload through the real Prolink encoder with a stable test counter.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut payload = Vec::new();
    io::stdin().read_to_end(&mut payload)?;
    let prefix = analysis::PrefixWord::new(0x0611_4a48).unwrap();
    io::stdout().write_all(&analysis::beat_grid(&payload, prefix))
}
