"""Generate PCM, kick and hi-hat times with Recordbox's own pinned test synthesizer."""
from pathlib import Path
import subprocess

import numpy as np

from build import replace_once


PROGRAMS = (
    ("124", "normal"), ("120-126", "dynamic"), ("118-132-ramp", "dynamic"),
    ("128-86", "dynamic"), ("100-jitter", "dynamic"), ("126-break", "normal"),
    ("174", "normal"), ("72", "normal"), ("124-132-124", "dynamic"), ("90-140-ramp", "dynamic"),
)


def native_signals(recordbox, work, indices):
    """Collect the programmed start sample at the point each kick is mixed in.

    Beat one is the generator's cycle convention. Snares on 2/4 do not
    disambiguate beats 1 and 3. A rest advances the cycle without a target.
    """
    source = (recordbox / "app/src/analysis/rb_beat1.rs").read_text()
    start = source.index("pub(super) mod test_signals {")
    stop = source.index('\n#[cfg(all(test, target_os = "macos"', start)
    module = replace_once(source[start:stop], "pub(super) mod", "mod")
    module = replace_once(module, "let start = (t * sr) as usize;", """
                let start = (t * sr) as usize;
                println!("{} {} {}", start, k % 4 + 1, (tempo(t) * 100.0).round() as i32);""")
    hat = "let h = ((t + p / 2.0) * sr) as usize;"
    module = replace_once(module, hat, hat + ' if h < n { println!("hat {h}"); }')
    driver = work / "signals.rs"
    driver.write_text(module + """
fn main() {
    use std::io::Write;
    let mut args = std::env::args().skip(1);
    let index: usize = args.next().unwrap().parse().unwrap();
    let (secs, tempo, seed, gap) = test_signals::SYNTH[index];
    let stereo = test_signals::synth(secs, &tempo, seed, gap);
    let mut out = std::io::BufWriter::new(std::fs::File::create(args.next().unwrap()).unwrap());
    for pair in stereo.chunks_exact(2) {
        assert_eq!(pair[0], pair[1]);
        out.write_all(&pair[0].to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}
""")
    exe = work / "signals"
    subprocess.run(["rustc", "--edition=2021", "-O", driver, "-o", exe], check=True)
    path = work / "program.f32"
    rate = 44100
    for i in indices:
        name, mode = PROGRAMS[i]
        attacks = subprocess.check_output([exe, str(i), path], text=True).splitlines()
        positions = [tuple(map(int, line.split())) for line in attacks if not line.startswith('hat ')]
        hats = [(round(int(line.split()[1]) * 1e6 / rate),) for line in attacks if line.startswith('hat ')]
        audio = np.fromfile(path, dtype="<f4")
        if not hats or not positions or not 0 <= positions[0][0] < positions[-1][0] < len(audio):
            raise ValueError("empty or invalid native program")
        ref = [(round(sample * 1e6 / rate), bar, bpm) for sample, bar, bpm in positions]
        yield f"rb{i}-{name}", rate, audio, ref, mode, hats
