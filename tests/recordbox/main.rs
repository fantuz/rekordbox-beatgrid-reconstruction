#![allow(dead_code, unused_imports)]
mod analysis;
mod model;
static STOP_ON_REJECTION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
mod audio {
    pub struct Decoded {
        pub samples: Vec<f32>,
        pub sr: u32,
    }
    impl Decoded {
        pub fn frames(&self) -> usize { self.samples.len() / 2 }
        pub fn duration(&self) -> f64 { self.frames() as f64 / f64::from(self.sr) }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let sr = args[2].parse().unwrap();
    let bytes = std::fs::read(&args[1]).unwrap();
    let mono: Vec<_> = bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
    let dec = audio::Decoded { sr, samples: mono.iter().flat_map(|&v| [v, v]).collect() };
    let mode = args[3].as_str();
    if args.get(4).map(String::as_str) == Some("--stop-on-rejection") {
        STOP_ON_REJECTION.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let settings = analysis::AnalysisSettings {
        dynamic: mode.ends_with("dynamic"),
        high_precision: mode.starts_with("refined"),
        use_recordbox_estimator: mode.starts_with("classic"),
        model_grid_mode: match mode {
            "normal" => 3, "dynamic" => 4, "auto" => 2, "standard" | "standard-dynamic"
            | "refined" | "refined-dynamic" | "classic" | "classic-dynamic" => 0,
            _ => panic!("unknown grid mode"),
        },
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let (_, grid) = analysis::analyze_grid(&dec, &mono, &settings, &|| false);
    let beats = grid.map(|g| g.beats(dec.duration())).unwrap_or_default();
    println!("{}", start.elapsed().as_micros());
    for b in beats {
        println!("{} {} {}", (b.time * 1e6).round() as i64, b.beat, (b.bpm * 100.).round() as i64);
    }
}
