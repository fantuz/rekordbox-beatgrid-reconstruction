//! Browser subset of focus.py and adaptive.py. Built as a freestanding WASM
//! module. The host owns one instance per scan, with no imports or allocator.
#![no_std]

mod bar;
mod meter;
mod pulse;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

// Same nearest-even convention as Python's round, for nonnegative inputs.
fn nearest(x: f64) -> usize {
    let n = x as usize;
    let part = x - n as f64;
    n + usize::from(part > 0.5 || (part == 0.5 && n % 2 == 1))
}

// The same aligned input is reused for PCM (f32), periods and timestamps (f64).
// These buffers never alias and all array lengths are checked on entry.
const CAP: usize = 8 * 192000 / 2;
const BINS: usize = 1700;
static mut INPUT: [f64; CAP] = [0.; CAP];
static mut OUTPUT: [f64; 8192] = [0.; 8192];

#[no_mangle]
pub extern "C" fn input() -> *mut f64 {
    (&raw mut INPUT).cast()
}

#[no_mangle]
pub extern "C" fn output() -> *mut f64 {
    (&raw mut OUTPUT).cast()
}

// The browser supplies only the paired 128 ms snippets, even on long tracks.
// Layout: 17 f64 timestamps, then 32 f32 snippets, unused slots ignored.
// An incomplete snippet is marked with NaN and cannot earn a vote.
#[no_mangle]
pub extern "C" fn compare_pulses(rate: usize, count: usize, first_label: u32) -> usize {
    if !(8000..=192000).contains(&rate) || !(2..=pulse::LIMIT + 1).contains(&count) {
        return 0;
    }
    let header = pulse::LIMIT + 1;
    let size = 2 * pulse::radius(rate);
    let floats = 2 * (count - 1) * size;
    if floats > (CAP - header) * 2 {
        return 0;
    }
    // SAFETY: checked, disjoint regions of the single-threaded host buffers.
    // All inputs have been written before entry. No JS callbacks during scoring.
    let times = unsafe { core::slice::from_raw_parts(input(), count) };
    let pcm = unsafe { core::slice::from_raw_parts(input().add(header).cast::<f32>(), floats) };
    let summary = pulse::evaluate(times, |i, _| {
        pulse::attack(&pcm[i * size..(i + 1) * size], 1, rate)
    });
    let meter = meter::packed(times, pcm, rate);
    // The adapter sends the initial label only for an unbroken 1–4 cycle.
    let mut labels = [0; pulse::LIMIT + 1];
    if (1..=4).contains(&first_label) {
        for (i, label) in labels.iter_mut().enumerate() {
            *label = (first_label as u8 - 1 + i as u8) % 4 + 1;
        }
    }
    let review = bar::packed(times, &labels[..count], pcm, rate);
    let out = unsafe { core::slice::from_raw_parts_mut(output(), 38) };
    out[..8].copy_from_slice(&[
        summary.a as f64,
        summary.b as f64,
        summary.valid as f64,
        summary.active as f64,
        summary.percent(summary.a) as f64,
        summary.percent(summary.b) as f64,
        summary.preferred().unwrap_or(0) as f64,
        u8::from(summary.confident()) as f64,
    ]);
    for (slot, vote) in out[8..].iter_mut().zip(summary.votes) {
        *slot = f64::from(vote);
    }
    out[24..31].copy_from_slice(&[
        meter.bpm,
        meter.half as f64,
        meter.current as f64,
        meter.double as f64,
        meter.valid as f64,
        meter.active as f64,
        f64::from(meter.preferred().unwrap_or(0)),
    ]);
    out[31..34].copy_from_slice(&[
        f64::from(review.beat),
        f64::from(review.support),
        f64::from(review.cycles),
    ]);
    out[34..38].copy_from_slice(&review.counts.map(f64::from));
    let text = summary.verdict().as_bytes();
    // SAFETY: the short static verdict fits in the remaining output buffer.
    unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), output().add(38).cast(), text.len()) };
    text.len()
}

fn median(x: &mut [f64]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    (x[(x.len() - 1) / 2] + x[x.len() / 2]) / 2.
}

// focus.onset_envelope and focus.legacy_pulse for one 2–8 second window.
// Direct linear correlation over the small lag interval equals zero-padded FFT
// correlation. Return [period, first, strength, bin spacing, ...attack bins].
#[no_mangle]
pub extern "C" fn pulse(rate: usize, frames: usize) -> usize {
    if !(8000..=192000).contains(&rate) || frames > rate * 8 || frames < rate * 2 {
        return 0;
    }
    let hop = nearest(rate as f64 / 200.);
    let n = frames / hop;
    let fps = rate as f64 / hop as f64;
    if n > BINS || (n as f64) < 2. * fps {
        return 0;
    }
    // SAFETY: the memory is single-threaded. INPUT is sized for 8s of PCM,
    // and no JS callback can mutate either buffer during this call.
    let pcm = unsafe { core::slice::from_raw_parts(input().cast::<f32>(), frames) };
    let result = unsafe { core::slice::from_raw_parts_mut(output(), n + 4) };
    let env = &mut result[4..];
    let mut last = 0.;
    for (i, bin) in pcm.chunks_exact(hop).enumerate() {
        let mut abs = 0.;
        let mut sum = 0.;
        for &v in bin {
            if !v.is_finite() {
                return 0;
            }
            abs += v.abs() as f64;
            sum += v as f64;
        }
        let energy = (abs + sum.abs()) / hop as f64;
        env[i] = (energy - last).max(0.);
        last = energy;
    }
    if env.iter().all(|&x| x < 1e-6) {
        return 0;
    }
    let mut centered = [0.; BINS];
    let mean = env.iter().sum::<f64>() / n as f64;
    for i in 0..n {
        centered[i] = env[i] - mean
    }
    let lo = (fps * 60. / 180.) as usize;
    let hi = (rate * 60).div_ceil(hop * 70);
    let mut corr = [0.; 200];
    let mut lag = lo;
    for k in core::iter::once(0).chain(lo - 1..=hi + 1) {
        for i in k..n {
            corr[k] += centered[i] * centered[i - k]
        }
        if k >= lo && k <= hi && corr[k] > corr[lag] {
            lag = k
        }
    }
    if corr[0] <= 0. || corr[lag] < 0.08 * corr[0] {
        return 0;
    }
    let (left, mid, right) = (corr[lag - 1], corr[lag], corr[lag + 1]);
    let mut delta = lag as f64;
    if 2. * mid > left + right {
        delta += ((right - left) / (2. * (2. * mid - left - right))).clamp(-0.5, 0.5);
    }
    let width = nearest(delta / 2.);
    let mut sums = [0.; BINS + 1];
    for i in 0..n {
        sums[i + 1] = sums[i] + env[i]
    }
    let energy = |i: usize| sums[i + width] - sums[i];
    let peak = (0..=n - width).map(energy).fold(0., f64::max);
    let start = (0..=n - width)
        .find(|&i| energy(i) >= 0.4 * peak)
        .unwrap_or(0);
    let mut first = start;
    for i in start + 1..start + width {
        if env[i] > env[first] {
            first = i
        }
    }
    result[..4].copy_from_slice(&[delta / fps, first as f64 / fps, mid / corr[0], 1. / fps]);
    n
}

// adaptive.choose_mode after the caller filters weak windows (< 0.20).
#[no_mangle]
pub extern "C" fn varied(n: usize) -> bool {
    if !(2..=8192).contains(&n) {
        return false;
    }
    let periods = unsafe { core::slice::from_raw_parts(input(), n) };
    let sorted = unsafe { core::slice::from_raw_parts_mut(output(), n) };
    sorted.copy_from_slice(periods);
    let mid = median(sorted);
    let mut previous = false;
    for p in periods {
        let change = (p - mid).abs() > 0.025 * mid;
        if change && (n <= 4 || previous) {
            return true;
        }
        previous = change;
    }
    false
}

// adaptive.local_tempos: five nearby gaps, 12% median cluster, then centi-BPM.
#[no_mangle]
pub extern "C" fn tempos(n: usize) -> bool {
    if !(2..=8192).contains(&n) {
        return false;
    }
    let t = unsafe { core::slice::from_raw_parts(input(), n) };
    let out = unsafe { core::slice::from_raw_parts_mut(output(), n) };
    let gap = |i: usize| t[i + 1] - t[i];
    let valid = |g: &f64| (0.25..=1.1).contains(g);
    let mut count = 0;
    for g in (0..n - 1).map(gap).filter(valid) {
        out[count] = g;
        count += 1
    }
    if count == 0 {
        return false;
    }
    let fallback = median(&mut out[..count]);
    for (i, value) in out.iter_mut().enumerate() {
        let mut near = [0.; 5];
        let mut size = 0;
        for g in (i.saturating_sub(2)..(i + 3).min(n - 1))
            .map(gap)
            .filter(valid)
        {
            near[size] = g;
            size += 1;
        }
        let mut step = fallback;
        if size > 0 {
            let sample = &mut near[..size];
            let mid = median(sample);
            let mut sum = 0.;
            let mut hits = 0;
            for &g in sample.iter() {
                if (g - mid).abs() <= 0.12 * mid {
                    sum += g;
                    hits += 1
                }
            }
            step = if hits == 0 { mid } else { sum / hits as f64 };
        }
        *value = (6000. / step + 0.5) as usize as f64
    }
    true
}
