// Pipe one PQTZ payload through the real Prolink encoder. An optional
// elapsed time in milliseconds exercises the server's counter without waiting.
use std::io::{self, Read, Write};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let prefix = match (args.next(), args.next()) {
        (None, None) => analysis::PrefixWord::new(0x0611_4a48).unwrap(),
        (Some(ms), None) => analysis::PrefixWord::from_elapsed(Duration::from_millis(ms.parse()?)),
        _ => return Err("usage: probe [elapsed_ms]".into()),
    };
    let mut payload = Vec::new();
    io::stdin().read_to_end(&mut payload)?;
    io::stdout().write_all(&analysis::beat_grid(&payload, prefix))?;
    Ok(())
}
