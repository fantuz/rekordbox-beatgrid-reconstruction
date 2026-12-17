// The harness copies the selected Recordbox attack.rs next to this file.
// Test the actual timing function in isolation. No A/B policy runs here.
use std::io::{self, Read};

include!("search.rs");
#[allow(dead_code)]
mod attack;

fn main() {
    let mut args = std::env::args().skip(1);
    let rate: u32 = args.next().unwrap().parse().unwrap();
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw).unwrap();
    assert_eq!(raw.len() % 4, 0);
    let stereo: Vec<f32> = raw
        .chunks_exact(4)
        .flat_map(|b| [f32::from_le_bytes(b.try_into().unwrap()); 2])
        .collect();
    for arg in args {
        let time = arg.parse::<f64>().unwrap() / 1e6;
        match attack::pulse_attack(&stereo, rate, time) {
            Some(t) => println!("{:.3}", t * 1e6),
            None => println!("skip"),
        }
    }
}
