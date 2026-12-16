"""Build a temporary, CPU-only grid probe from a pinned Recordbox checkout.

Keep the application and detector sources untouched. Only the test copy has a
public NPZ weight adapter and stderr diagnostics for the selected/fallback path.
"""

from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Recordbox source drift near {old[:55]!r}")
    return text.replace(old, new, 1)


def rust_items(lines, first, last=None):
    """Extract adjacent top-level items from the pinned, unindented Rust source."""
    def locate(prefix):
        matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one Recordbox declaration for {prefix!r}")
        return matches[0]

    start = locate(first)
    stop = locate(last) if last else start
    if stop < start:
        raise ValueError(f"Recordbox declaration {last!r} precedes {first!r}")
    if start and lines[start - 1].startswith("#[derive("):
        start -= 1
    if not lines[stop].rstrip().endswith(";"):
        stop = lines.index("}\n", stop)
    return "".join(lines[start:stop + 1])


def tensors(weights, banks):
    for size in (1024, 2048, 4096):
        yield banks[f"fb{size}"]
    for layer in (21, 22, 23):
        for direction in ("forward", "backward"):
            prefix = f"bidirectional_{layer}/{direction}_rnn_"
            cell = {k.split("/")[-1]: weights[k] for k in weights.files if k.startswith(prefix)}
            for key in ("kernel", "recurrent_kernel", "bias", "input_gate_peephole_weights",
                        "forget_gate_peephole_weights", "output_gate_peephole_weights"):
                yield cell[key]
    yield weights["dense_7/kernel"]
    yield weights["dense_7/bias"]


def write_weights(work, models):
    with np.load(models / "filterbanks.npz") as banks:
        for name in ("model7", "model8"):
            folder = work / name
            folder.mkdir()
            with np.load(models / f"{name}_weights.npz") as weights:
                for i, array in enumerate(tensors(weights, banks)):
                    rows, cols = array.shape if array.ndim == 2 else (array.size, 0)
                    data = struct.pack("<II", rows, cols) + array.astype("<f4").tobytes()
                    (folder / f"{i}.bin").write_bytes(data)


def build(work, recordbox, models):
    src = recordbox / "app/src"
    out = work / "src"
    shutil.copytree(src / "analysis", out / "analysis")
    shutil.copyfile(Path(__file__).with_name("main.rs"), out / "main.rs")
    shutil.copyfile(Path(__file__).with_name("Cargo.toml"), work / "Cargo.toml")
    # Reuse Recordbox's dependency versions. Cargo drops the unused GUI packages.
    shutil.copyfile(recordbox / "app/Cargo.lock", work / "Cargo.lock")

    # Key analysis and UI changes can move these blocks between Recordbox revisions.
    model = (src / "model.rs").read_text(encoding="utf-8").splitlines(keepends=True)
    grid = rust_items(model, "pub struct BeatGrid {", "pub fn nearest_beat(")
    (out / "model.rs").write_text("use serde::{Deserialize, Serialize};\n" + grid, encoding="utf-8")
    lines = (src / "analysis.rs").read_text(encoding="utf-8").splitlines(keepends=True)
    body = (rust_items(lines, "pub struct AnalysisSettings {", "mod precision;")
            + rust_items(lines, "pub mod rb_hp;", "impl Default for AnalysisSettings {")
            + rust_items(lines, "pub fn own_beat_engine(")
            + rust_items(lines, "fn analyze_grid(")
            + rust_items(lines, "pub struct Biquad {", "pub const HIGH_CUT:")
            + rust_items(lines, "const ONSET_FPS:", "pub fn shift_grid("))
    body = replace_once(body, "fn analyze_grid(", "pub fn analyze_grid(")
    body = replace_once(body, "let using_port = ported.is_some();",
                        'let using_port = ported.is_some(); eprintln!("ported={using_port}");')
    (out / "analysis.rs").write_text(
        "use crate::{audio::Decoded, model::BeatGrid};\n"
        "use rustfft::{num_complex::Complex, FftPlanner};\n" + body, encoding="utf-8")

    hp = out / "analysis/rb_hp.rs"
    s = hp.read_text()
    s = replace_once(s, '["saved_model.pb", "variables/variables.index", '
                     '"variables/variables.data-00000-of-00001"]', '["0.bin", "40.bin"]')
    s = replace_once(s, "let bpm100 = l.bpm100();",
                     'eprintln!("varying={varying}"); let bpm100 = l.bpm100();')
    s = replace_once(s, "if (s.bpm_min..=s.bpm_max).contains(&b) && !g.is_empty() { (b, Some(g)) }",
                     'if (s.bpm_min..=s.bpm_max).contains(&b) && !g.is_empty() { '
                     'eprintln!("model_applied"); (b, Some(g)) }')
    s = replace_once(s, "match result {\n        Ok(o) => {",
                     'if let Err(reason) = &result { eprintln!("fallback={reason}"); }\n'
                     '    match result {\n        Ok(o) => {')
    hp.write_text(s)

    net = out / "analysis/rb_hp_net.rs"
    s = net.read_text()
    start = s.index("        let pb = read_model_file", s.index("pub fn load(dir:"))
    end = s.index("        let banks = fbs.map", start)
    s = s[:start] + Path(__file__).with_name("tensors.rs").read_text() + s[end:]
    start = s.index("        let mut vars: Vec", start)
    end = s.index("        let mut take =", start)
    s = s[:start] + """        let mut it = (3..41).map(tensor).collect::<Result<Vec<_>>>()?.into_iter();
""" + s[end:]
    net.write_text(s)
    # Diagnose the stalled search in the pinned source. Log only once, even
    # when the original loop repeats. Only the separately named experiment
    # may clear the continuation flag. Valid windows never enter this branch.
    uba = out / "analysis/rb_hp_uba.rs"
    s = uba.read_text()
    s = replace_once(s, "beats < 1 || self.env.cap <= start {", '''beats < 1 || self.env.cap <= start {
            static REJECT: std::sync::Once = std::sync::Once::new();
            REJECT.call_once(|| eprintln!("rejected bpm={bpm0} start={start} beats={beats} more={more}"));
            if crate::STOP_ON_REJECTION.load(std::sync::atomic::Ordering::Relaxed) {
                *more = false;
            }''')
    uba.write_text(s)
    write_weights(work, models)
    subprocess.run(["cargo", "build", "--release"], cwd=work, check=True)
    return work / "target/release/grid-probe"
