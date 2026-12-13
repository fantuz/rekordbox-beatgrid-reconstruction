//! Experimental per-beat refinement, ported from reconstruction c06397e focus.py:147-179.
//! rustc --edition=2021 -O transient.rs
//! transient track.f32 44100 < original.txt > refined.txt
//! Both grids contain one triple per line: time_us bar centibpm.
//! Run only after selecting pulse and phase. No interpolation or bar inference.
use std::{
    env, fs,
    io::{self, BufRead, Write},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Beat {
    us: i64,
    bar: u8,
    centibpm: u32,
}

// Match the Python detector's four-sample max pooling and adjacent 3 ms
// windows. An unsupported attack leaves the original timestamp untouched.
fn attack(audio: &[f32], rate: u32, us: i64) -> Option<i64> {
    if us < 0 {
        return None;
    }
    let hz = f64::from(rate);
    let center = (us as f64 / 1e6 * hz).round_ties_even() as usize;
    if center >= audio.len() {
        return None;
    }
    let width = (0.050 * hz).round_ties_even() as usize;
    let left = center.saturating_sub(width);
    let block = &audio[left..audio.len().min(center + width)];
    let size = ((hz * 0.003 / 4.0).round_ties_even() as usize).max(1);
    if block.len() < 32 || block.len() / 4 <= 2 * size {
        return None;
    }

    let mut sums = Vec::with_capacity(block.len() / 4 + 1);
    sums.push(0.0);
    let mut sum = 0.0;
    for group in block.chunks_exact(4) {
        sum += f64::from(group.iter().map(|x| x.abs()).fold(0.0, f32::max));
        sums.push(sum);
    }
    let env = |i: usize| (sums[i + size] - sums[i]) / size as f64;
    let maximum = (0..sums.len() - size).map(env).fold(0.0, f64::max);
    let mut peak = 0;
    let mut strength = 0.0;
    for i in 0..sums.len() - 2 * size {
        let rise = env(i + size) - env(i);
        if rise > strength {
            strength = rise;
            peak = i;
        }
    }
    if strength < (0.22 * maximum).max(1e-6) {
        return None;
    }
    let start = 4 * peak;
    let stop = block.len().min(start + 8 * size);
    let threshold = env(peak) + 0.1 * strength;
    let offset = block[start..stop]
        .iter()
        .position(|x| f64::from(x.abs()) >= threshold)?;
    let sample = left + start + offset;
    Some(((sample as u128 * 1_000_000) / u128::from(rate)) as i64)
}

fn refine(audio: &[f32], rate: u32, beats: &mut [Beat]) -> usize {
    let mut changed = 0;
    for i in 0..beats.len() {
        if let Some(candidate) = attack(audio, rate, beats[i].us) {
            // Keep the list strictly increasing even for densely spaced markers.
            if candidate != beats[i].us
                && (i == 0 || candidate > beats[i - 1].us)
                && (i + 1 == beats.len() || candidate < beats[i + 1].us)
            {
                beats[i].us = candidate;
                changed += 1;
            }
        }
    }
    changed
}

fn read_grid(input: impl BufRead) -> Result<Vec<Beat>, String> {
    let mut rows = Vec::<Beat>::new();
    for (index, line) in input.lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let bad = || format!("invalid grid triple at line {}", index + 1);
        let row = Beat {
            us: fields.next().and_then(|s| s.parse().ok()).ok_or_else(bad)?,
            bar: fields.next().and_then(|s| s.parse().ok()).ok_or_else(bad)?,
            centibpm: fields.next().and_then(|s| s.parse().ok()).ok_or_else(bad)?,
        };
        if fields.next().is_some()
            || !(1..=4).contains(&row.bar)
            || row.centibpm == 0
            || rows.last().is_some_and(|p| p.us >= row.us)
        {
            return Err(bad());
        }
        rows.push(row);
    }
    Ok(rows)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: transient FILE.f32 RATE < grid.txt".into());
    }
    let rate: u32 = args[2].to_str().ok_or("invalid sample rate")?.parse()?;
    if !(8_000..=200_000).contains(&rate) {
        return Err("unsupported sample rate".into());
    }
    let raw = fs::read(&args[1])?;
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err("expected float32 LE audio".into());
    }
    let audio: Vec<f32> = raw
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    drop(raw);
    if !audio.iter().all(|x| x.is_finite()) {
        return Err("non-finite audio sample".into());
    }
    let mut beats = read_grid(io::stdin().lock())?;
    let changed = refine(&audio, rate, &mut beats);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for b in &beats {
        writeln!(out, "{} {} {}", b.us, b.bar, b.centibpm)?;
    }
    out.flush()?;
    eprintln!("changed={changed} total={}", beats.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_attacks_at_both_clocks_and_preserves_metadata() {
        for rate in [44_100, 48_000] {
            let mut audio = vec![0.0; rate as usize];
            for start in [rate as usize / 4, rate as usize * 3 / 4] {
                audio[start..start + 400].fill(-0.7);
            }
            let mut rows = read_grid(&b"240000 3 12001\n763000 4 11999\n"[..]).unwrap();
            assert_eq!(refine(&audio, rate, &mut rows), 2);
            assert_eq!(
                rows,
                read_grid(&b"250000 3 12001\n750000 4 11999\n"[..]).unwrap()
            );
        }
    }

    #[test]
    fn leaves_silence_preroll_and_distant_offbeats_alone() {
        let mut audio = vec![0.0; 48_000];
        audio[12_000..12_500].fill(1.0);
        let mut rows = read_grid(&b"-1000 4 12000\n500000 1 12000\n999999 2 12000\n"[..]).unwrap();
        assert_eq!(refine(&audio, 48_000, &mut rows), 0);
        assert_eq!(attack(&[0.5; 4800], 48_000, 50_000), None);
    }

    #[test]
    fn guards_order_and_bad_rows() {
        let mut audio = vec![0.0; 48_000];
        audio[12_000..12_500].fill(1.0);
        let mut rows = read_grid(&b"240000 1 12000\n260000 2 12000\n"[..]).unwrap();
        assert_eq!(refine(&audio, 48_000, &mut rows), 1);
        assert!(rows[0].us < rows[1].us);
        assert!(read_grid(&b"11 1 12000\n10 2 12000\n"[..]).is_err());
        assert!(read_grid(&b"10 0 12000\n"[..]).is_err());
    }
}
