# rekordbox beat-grid detector — reconstruction

<!-- project-badges:start -->
<p align="center">
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/latest"><img src="https://img.shields.io/github/v/release/fantuz/rekordbox-beatgrid-reconstruction?label=Download&amp;color=238636" alt="Download the latest release" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/beatgrid-checks.yml?query=branch%3Amain"><img src="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/beatgrid-checks.yml/badge.svg?branch=main" alt="Beatgrid checks on main" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/compare-recordbox.yml?query=branch%3Amain"><img src="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/compare-recordbox.yml/badge.svg?branch=main" alt="Latest Recordbox grid comparison on main" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/grid-regression.yml?query=branch%3Amain"><img src="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/grid-regression.yml/badge.svg?branch=main" alt="Latest Auto grid regression on main" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/github-code-scanning/codeql?query=branch%3Amain"><img src="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/github-code-scanning/codeql/badge.svg?branch=main" alt="CodeQL analysis on main" height="20"></a>
  <br>
  <a href="#usage"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&amp;logoColor=white" alt="Python 3.11 or newer" height="20"></a>
  <a href=".github/workflows/beatgrid-checks.yml"><img src="https://img.shields.io/badge/CI-Python%203.11%20%7C%203.13%20%7C%203.14-3776ab" alt="CI tests Python 3.11, 3.13 and 3.14" height="20"></a>
  <a href="#reproducing-the-checks"><img src="https://img.shields.io/badge/tested-Linux%20%7C%20macOS%20%7C%20Windows-507269" alt="Tested on Linux, macOS and Windows" height="20"></a>
  <a href="https://fantuz.github.io/rekordbox-beatgrid-reconstruction/"><img src="https://img.shields.io/badge/Beatgrid%20Studio-open%20demo-72509a" alt="Open Beatgrid Studio in the browser" height="20"></a>
  <a href="#compare-saved-grids-with-prolink"><img src="https://img.shields.io/badge/Prolink-offline%20comparison-365aa2" alt="Compare saved beat grids with Prolink offline" height="20"></a>
  <br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-2e7d32" alt="Source code under the MIT license" height="20"></a>
  <a href="models/LICENSE-CC-BY-NC-SA-4.0.txt"><img src="https://img.shields.io/badge/models-CC%20BY--NC--SA%204.0-8250df" alt="Model data under CC BY-NC-SA 4.0" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/latest"><img src="https://img.shields.io/github/release-date/fantuz/rekordbox-beatgrid-reconstruction?label=released" alt="Date of the latest release" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/commits/main"><img src="https://img.shields.io/github/last-commit/fantuz/rekordbox-beatgrid-reconstruction/main" alt="Last commit on main" height="20"></a>
  <a href="https://github.com/fantuz/rekordbox-beatgrid-reconstruction/issues"><img src="https://img.shields.io/github/issues/fantuz/rekordbox-beatgrid-reconstruction" alt="Open issues" height="20"></a>
</p>
<!-- project-badges:end -->

A Python reconstruction of the beat/downbeat detector used by **rekordbox 7** for
automatic beat-grid analysis.

## Downloads

| Download v0.2.0 | Getting started |
| --- | --- |
| **[Beatgrid Studio ZIP](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/download/v0.2.0/beatgrid-studio-v0.2.0.zip)** | Extract the ZIP and open `index.html` in your browser. Choose **120 → 100 demo** and press **Play**. |
| **[Python detector and models ZIP](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/download/v0.2.0/beatgrid-python-v0.2.0.zip)** | For neural beat and downbeat detection, follow the [setup instructions](#usage). Requires Python 3.11+, FFmpeg and ffprobe. |

[Latest release](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/latest) · [v0.2.0 checksums](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/download/v0.2.0/SHA256SUMS) · [Model license](models/LICENSE-CC-BY-NC-SA-4.0.txt)

## How it works

The short version: rekordbox’s high-precision analysis is a C++/TensorFlow port
of **madmom’s joint beat and downbeat tracker** (Böck, Krebs & Widmer, ISMIR
2016). This repository contains the reconstructed feature pipeline, BLSTM
network, DBN/HMM decoder and a CLI that produces beat/downbeat positions from an
audio file.

It is intended for interoperability and research. It is not affiliated with or
endorsed by AlphaTheta/Pioneer DJ.

## Beatgrid Studio in the browser

[Beatgrid Studio](https://fantuz.github.io/rekordbox-beatgrid-reconstruction/)
plays a track against a click and compares grids. The [browser source and build
guide](web/README.md) include a WebAssembly port of the pulse estimate, tempo
change test and local tempo labels. For full neural detection, run the Python
CLI below and import its JSON into Studio. Both [downloads](#downloads) work
offline once installed. The Studio guide lists the limits for
[long audio files and detector JSON](web/README.md#long-audio-files-and-detector-json).

In v0.2.0, play **120 → 100 demo** and switch from **A · Current grid**
to **B · Half-beat later**. Listen for the click to move by 250 ms at
120 BPM and 300 ms at 100 BPM. The numbered markers and exported grid
stay in place. Use **Pulse rate** to compare half, current and double
tempo, or **Next gap** to inspect a break in an adaptive scan.
[Studio listening guide](web/README.md#compare-estimates)

## What rekordbox does

The installed rekordbox 7 app contains:

- `madmom::analyze`, `madmom::downbeat_tracking`
- `madmom::BarStateSpace`, `madmom::RNNDownBeatTrackingObservationModel`
- `madmom::HiddenMarkovModel<...>::viterbi`
- `models/detect_beat/model7/` and `model8/`

The two SavedModels are TF/Keras ports of madmom’s public models
`downbeats_blstm_7.pkl` and `downbeats_blstm_8.pkl`. The extracted weights are
float-for-float identical to those models.

The detector parameters recovered from the binary are:

| parameter | value |
|---|---|
| sample rate | 44100 Hz |
| fps | 100 |
| STFT frame sizes | 1024, 2048, 4096 |
| STFT hop | 441 |
| filterbank | log, 3/6/12 bands per octave, 30–17000 Hz |
| features | 314 dims (`2 × (21+45+91)`) |
| network | 3 × bidirectional peephole LSTM, 25 units/direction |
| output | softmax, columns 1:2 = beat, downbeat |
| beats per bar | 4 |
| min/max BPM | 70 / 180 |
| num tempi | 60 |
| transition lambda | 100 |
| observation lambda | 16 |
| activation threshold | 0.05 |
| beat correction | on |

## Proof

Run `validate.py` with TensorFlow and madmom installed. It compares against
rekordbox’s own TensorFlow SavedModel and madmom’s `DBNDownBeatTrackingProcessor`.

On a 60 s chunk of a test track:

```
features vs rekordbox SavedModel: max=2.079e-06 mean=3.984e-08
network vs rekordbox SavedModel:  max=5.186e-06 mean=2.978e-08
full feature+network vs SavedModel: max=3.517e-06 mean=2.804e-08
madmom beats: (129, 2), our beats: (129, 2)
HMM check: max diff 0.000e+00, exact=True
```

So the feature extraction, network and HMM are identical to
rekordbox/madmom to float32 rounding.

## Usage

Requirements: Python 3.11+, `numpy`, `ffmpeg` on `PATH`.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# detect beats and a constant grid (uses the committed models in models/)
.venv/bin/python detect.py track.mp3 --model model8 --chunk-seconds 60 --grid --json beats.json
```

The model weights and filterbanks are committed in `models/`. To refresh them
directly from madmom's public model repository:

```sh
.venv/bin/python fetch_models.py
```

`extract_model_data.py` is the alternative path: it reads the same weights and
filterbanks from a locally installed rekordbox app:

```
/Applications/rekordbox 7/rekordbox.app/Contents/Resources/models/detect_beat/modelN
```

Generated files go to `extracted/` and are ignored by git.

The optional `--grid-unit` selects the output clock (11025, 12000, 44100 or
48000 samples/s). The default remains 44100 for the fitted grid. The reference
reader distinguishes the signed playback shift from raw timestamps, verifies
paired sections and reports preroll. [Reference diagnostics and public test pairs](tests/reference/README.md)

### Check four-beat accents

When beat times sound right but the click accents the wrong beat, try
the experimental bar check included in the [Python ZIP](#downloads).

```sh
python detect.py track.wav --mode auto --grid --refine-bars --json accents.json
```

`--refine-bars` is experimental. It rotates the bar labels on the fitted
grid only. Timestamps, local tempos, the number of beats and the original
model observations stay unchanged. Check `analysis.bar_phase` for the vote
and the number of changed labels. The vote starts over after a long gap.
It requires a clear low-frequency accent on the same slot in at least three
complete cycles and 75% of the cycles in that segment. A tie, too little
evidence or a non-cyclic sequence leaves the segment alone.

An accent can be a pickup or syncopation. Check by ear before using the
result. To compare against [local audio and ANLZ](tests/reference/README.md),
run `python tests/verify_exact.py --mode auto --refine-bars --report accents-check.json`
and compare with a separate report without the flag.

### Check for a grid following hi-hats or the wrong tempo

The [Python ZIP](#downloads) includes a second experimental check for drum-led music.

```sh
python detect.py track.wav --mode dynamic --grid --refine-pulses --json pulse.json
```

This option checks the original pulses, local half-period shifts and half
or double tempo. It looks for bass attacks, quieter bright subdivisions
and an alternating backbeat in two consecutive eight-beat windows.
Conflicting evidence or a discontinuous join leaves the grid alone.
Inspect `analysis.pulse_phase` for votes and changed segments. Segment
indices refer to the original grid, with an exclusive stop. A true
`review_bars` flags a pulse correction whose bar positions need checking.

The fitted `grid.beats` can change in time, count, tempo and bar labels.
The top-level `beats` still holds the detector's observations. After a
pulse correction, read the updated beats directly. The corrected grid omits
`period_seconds`, `matched_attacks`, `half_beat` and `median_local_bpm` because
they describe the original fit. Add
`--refine-bars` to vote on the resulting grid. Both flags also work with
`tests/verify_exact.py`. Keep a separate baseline without either flag.

These tests cannot decide the intended meter of syncopated music.
A correctly timed pulse can still be two beats away from the intended
downbeat. Both experiments are off by default pending matched music and ANLZ.

## Validation setup

```sh
python3.11 -m venv /tmp/mmvenv
/tmp/mmvenv/bin/pip install numpy scipy tensorflow==2.16.1 cython
/tmp/mmvenv/bin/pip install "git+https://github.com/CPJKU/madmom.git"

/tmp/mmvenv/bin/python validate.py track.mp3 --seconds 60 \
  --model model8 \
  --tf "/Applications/rekordbox 7/rekordbox.app/Contents/Resources/models/detect_beat/model8" \
  --madmom
```

## Automatic and dynamic analysis

```sh
python detect.py track.wav --mode auto --grid --json beats.json
python detect.py mix.mp3 --mode dynamic --timeline rekordbox --grid --json mix.json
python tests/verify_exact.py --mode auto --timeline rekordbox --report comparison.json
```

| Mode | Model by default | Interpretation |
| --- | --- | --- |
| legacy (default) | model8 | Original constant fit with a fixed correction |
| normal | model8 | Focus a steady pulse using the waveform |
| dynamic | model7 | Independent windows, finite beats and a local tempo per beat |
| auto | selected by mode | Compare pulse estimates across overlapping 8 s spans |

An explicit `--model` overrides the mode default. Auto falls back to Normal
when fewer than two reliable spans are available. It can miss short changes
or switch on syncopated material. Choose Dynamic explicitly for a known ramp.

Dynamic analyzes up to 60 s at a time, splitting a short tail across the last
two windows. It reconciles bar labels at close joins and requires both a
regular neighborhood and a measured audio attack before filling one or two
missing pulses. It leaves long rests intact. Top-level observations precede
repairs. Use `grid.beats` for final times and local centi-BPM. `analysis`
reports the chosen mode, clock, timing source and any fallback.

The command spools mono float PCM to temporary storage, about 11 MiB/min
at 48 kHz. `--seconds` limits decoding. Spectra are batched in groups of
128 frames. The legacy detector still holds a full activation sequence.
`--chunk-seconds` applies to that path. Other modes require ffprobe.

The default timeline keeps FFmpeg's decoded origin. For MP3 the optional
`--timeline rekordbox` adds silence for the first packet's reported trim
and a leading Info, Xing or VBRI frame only if the next two MPEG-1/2 Layer III
headers agree. Source sample counts are converted to the analysis rate once.
Unrecognized inputs keep decoder timing. This approximates the time origin
without reconstructing discarded PCM, tail padding or a vendor decoder.
[Recordbox observations](https://github.com/fantuz/recordbox/blob/d262e82/app/src/analysis/mp3_timebase.rs)

## Normal analysis

```sh
python detect.py track.wav --mode normal --grid --json normal.json
python tests/verify_exact.py --mode normal --report normal-check.json
```

Normal analysis needs FFmpeg and ffprobe. It estimates the pulse from bass and
full-band attacks, selects up to 60 seconds starting four beats before the
first strong onset, and uses model8 by default. The top-level beats are
observations from that window in absolute seconds. The grid spans the track.

The fitter finds a steady run with 11, 20 and 30 ms tolerances, considers
octave-related pulse estimates and tests both on-beat and off-beat attacks.
It measures local rises at quarter rate and searches a ±0.05 BPM neighborhood
in 0.0000625 BPM steps against those attacks. The full period controls sample
positions. Each tempo label uses hundredths of a BPM. Bass and broadband
accents break tied downbeat votes. A weak attack profile keeps the interval
fit. Insufficient observations leave the grid absent with a reason.

The native analysis clock is 48000 for multiples of 8000 and 44100 otherwise.
The network's 441-sample hop is mapped back to seconds at that rate.
An explicit `--grid-unit` overrides only the output clock.

This Python implementation follows the stages of [Recordbox's 7.2.19 work](https://github.com/fantuz/recordbox/blob/d262e82/app/src/analysis/rb_hp.rs).
The onset estimator, candidate score and accent vote are approximations. The
private recordings still need an independent full-list comparison. The default
`--mode legacy` keeps the previous 44.1 kHz detector and fixed correction.

## Status / limitation

The detector comparison above covers a 60-second recording. Generating the
final rekordbox grid from audio remains an open question. `detect.py --grid`
fits one constant period and applies the measured 51.10 ms focus offset. It
preserves hundredths of a BPM in the tempo field and uses the detector's beat
numbers to align the four-beat bar, including when the first detection is a
pickup. Beat spacing uses the full fitted period. For changing tempos, the
`beats` array in the JSON contains the individual detector observations.

What *is* reconstructed exactly is the timestamp encoding. A beat position is
an integer on a sample lattice, and the microsecond value in ANLZ is that
position divided by the lattice unit and **truncated**:

```
us = pos * 1_000_000 // unit          # floor, not round
ms = us // 1000,  frac = us % 1000    # PQTZ and PQT2 are one value split
```

`unit` is `UnitBeatAdjust`'s `[0xc]` field (`sampleRate/4 = 11025`) for one
reference track and the raw sample rate (44100) for the other two. With the
reference lattices as given, this reproduces 930/930, 1001/1001 and 976/976
reference timestamps with zero mismatches; rounding instead of truncating
matches only about half of them. See `writer.py` for the implementation and a
self-test.

The open question is exact agreement with the vendor's `pos` from audio (`createBeatData`,
`findBeatPositionForBeat`, `offsetBeatPosition`). The following observations
come from the three original reference pairs.

* In these tracks, `PQTZ` stores a single constant BPM (`12200`, `12300`) and every beat
  repeats it; the beat *positions*, however, correspond to a slightly different
  rate (e.g. 122.00051 for a stored 122.00, 123.00038 for a stored 123.00), i.e.
  the positions are not produced by evaluating the stored BPM — they come from
  accumulating per-beat intervals, which is why the grid is a near-lattice rather
  than an exact one;
* the older 0.001 BPM scan misses these values. The Recordbox high-precision
  implementation evaluates candidates at 0.0000625 BPM spacing. A close rate
  alone does not establish how the reference was computed;
* for Hutchula and Giv Me Luv the reference positions are only ever +-1 unit
  away from a constant-step lattice with a periodic (~8-beat) deviation pattern.

An isolated adjustment pass reproduced its input positions. Later
[focus experiments](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/commit/131df1f7)
produced the expected step pattern with a different start. Normal mode now
tests this part of the pipeline with audio-derived inputs. The original
observations below refer to the earlier implementation.

The exactness gate is `tests/verify_exact.py`. It generates the grid from audio
only and compares bar, BPM×100 and PQT2 microseconds against local reference
ANLZ files. The table records the original results at commit `1db1df8`, before
the short-track and fitted-grid corrections. The recordings are held locally
by their owners.

```
                mismatching beats   first mismatch
dodonpachi      914 / 930           beat 2,  +23 us
givmeluv        957 / 976           beat 0, +454 us
hutchula       1001 / 1001          beat 0, -454 us
```

The fitted phase and period still need a fresh audio-to-ANLZ comparison on
those recordings. The exactness gate requires every bar, tempo and timestamp
to match at the precision present in a populated fractional table.

### Reproducing the checks

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
python writer.py
```

The public tests generate a 20-second drum pattern at 120 BPM and check all
40 detected beats. They also cover fractional tempo, tracks starting mid-bar,
overlapping analysis windows and synthetic DAT/EXT companions. Install FFmpeg
on your PATH to run the file-to-JSON tests, which decode stereo 48 kHz audio
and check the resampled timestamps. Other public tests use NumPy and the
included models. Private reference tracks are optional.

GitHub Actions builds a source ZIP from the commit under test, then runs the
suite from that ZIP on Linux, Windows and macOS. Linux tests the minimum
Python 3.11 and NumPy 1.26.0 combination. Windows and macOS exercise Python
3.13 and 3.14 with newer NumPy releases. The `regressions` check collects the
archive and platform results. The tested ZIP is available as the
`beatgrid-source` workflow artifact.

`.github/test-platforms.json` lists the test platforms. Draft pull
requests run the Linux and Windows x86_64 tests and skip macOS and any ARM
runner. The source job leaves those entries out of the matrix, so no runner
starts for them, and `regressions` checks the remaining platforms. Mark
the pull request **Ready for review** to run every platform. Pushes to
`main`, the merge queue and manual runs always use the full list. The
Recordbox comparison and the Auto grid regression run only on Linux and
treat drafts like any other pull request. CodeQL uses GitHub's default code
scanning setup, which is configured in the repository settings rather than
in `.github/workflows`.

When you request `validate.py --tf` or `--madmom`, the command exits
unsuccessfully if that reference is unavailable or disagrees. TensorFlow
comparisons require matching shapes and finite values within a maximum
absolute error of `1e-5`. Use `--tf-atol` to set an explicit tolerance.
Madmom comparisons require exact beat positions and bar numbers.

For full-track analysis the Viterbi decoder records a predecessor for the
216 states that have a choice among incoming transitions. The other 12,636
states have a fixed predecessor. For 60 seconds of activations at 100 frames
per second this uses 2.47 MiB of traceback history. The previous dense table
used 294 MiB. The transition scores and first-edge tie rule are preserved.

A desktop grid edit can leave a populated `PQTZ` in the DAT and a cleared
`PQT2` of revision `0x02000002` in the EXT. That pair records whole
milliseconds. Use `--allow-millisecond` to compare every stored beat, tempo
and millisecond. A populated fractional table still requires microsecond
agreement. The desktop companion handling draws on observations from recordbox.
[Reference-file instructions](tests/reference/README.md) · [recordbox grid-edit findings](https://github.com/fantuz/recordbox/blob/60e934e8b8a605b1fa2dff818d6439e5e20cae7f/docs/LIBRARY-SYNC.md)

The separate [Recordbox comparison](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/workflows/compare-recordbox.yml)
tests the detector against [Recordbox after #242](https://github.com/fantuz/recordbox/tree/30209975a616060df3c14e61129848af31b66147).
The [Classic report](tests/recordbox/CLASSIC.md) compares both pulse positions
with an independent estimate. A [release comparison](tests/recordbox/RELEASES.md)
checks Auto grids against five releases and measures the Recordbox timing preview.
The optional [human performance test](tests/recordbox/GROOVE.md) compares
grid positions with played kicks and the drummer’s click.
It runs short controls and ten drum programs. The results measure beat
timing and bar position separately. A passing run can still contain
downbeat errors. Each comparison JSON keeps the original `results`, the
bar-only `candidates` and the combined `pulse_candidates` separate.
Within `direct`, `pulse` compares unchanged Recordbox to the combined
Python grid in both directions. `transfer` also applies the Python passes
to a copy of Recordbox’s output. This is an offline transfer experiment.

### Compare saved grids with Prolink

The Linux job also compiles the [Prolink v0.8.3 encoder](https://github.com/fantuz/prolink/blob/7e21f9740fb5c97f5bfb88fa4d57ce8890a04b04/crates/prolink-proto/src/analysis.rs)
with `rustc`. To run this comparison locally, use a trusted Prolink checkout
at `7e21f9740fb5c97f5bfb88fa4d57ce8890a04b04` and run
`python tests/verify_prolink.py ../prolink`. No device or audio is required.

| Context | Timing for the same beat |
| --- | --- |
| DAT record | Unsigned whole milliseconds, bar position and centi-BPM |
| Reconstruction | Signed header edit applied once, plus validated EXT fractions when present |
| Prolink 0x4602 binary argument | Raw whole milliseconds in little-endian records. The encoder receives only the DAT payload. |

The check covers all 368 P016 and 257 P053 entries. It compares the full
list, including bar resets and local tempo, and checks the 20-byte prefix
and 16-byte records. On a synthetic edited grid, the check also simulates
more than 29 hours of uptime. The fifth prefix word stops at its maximum
while every other byte stays the same.

For example, 100 ms with an edit of −166 ms and a fraction of 999 µs
plays at −65,001 µs in the Python reference. The encoder still receives
100 ms. A cleared mirror drops the fraction, giving −66,000 µs.

With [local reference files](tests/reference/README.md), run
`python tests/verify_exact.py --report comparison.json`. The
`raw_pqtz_grid_match` field checks the generated grid against the raw DAT
records. A match here alongside a playback mismatch can flag a saved edit.
The optional `bar_origin_beat` field identifies the original beat marked
**Set 1.1**, counting from one even when the grid starts before playback.
The pass criteria still use the effective time at the available precision.

This tests the current software transform. Confirming how a deck handles
an edited grid needs a matching DAT/EXT pair and a captured reply. Treat CDJ
playhead positions as separate observations from the saved beat grid.

## Licensing

The source code in this repository is MIT-licensed (see `LICENSE`).

The model data in `models/` is **CC BY-NC-SA 4.0** (see `models/README.md` and
`models/LICENSE-CC-BY-NC-SA-4.0.txt`). It is madmom’s public model data; it is
not MIT-licensed and may not be used commercially without permission from the
original rights holders.

## Files

```
models/                  madmom folds 7/8 (CC BY-NC-SA 4.0) + filterbanks
fetch_models.py          download/convert the public madmom models
protobuf_min.py          minimal protobuf reader (no TensorFlow needed)
extract_weights.py       read TensorBundle variables.index/data
extract_model_data.py    extract weights + filterbanks to extracted/*.npz
features.py              audio -> 314-dim madmom features
network.py               BLSTM + dense forward pass
hmm.py                   madmom DBN/HMM decoder
detect.py                end-to-end CLI
validate.py              proof against TensorFlow and madmom
inspect_model.py         inspect the SavedModel graph
```

## Attribution

The HMM/decoder logic follows **madmom** (BSD-3-Clause, CPJKU) and the model
weights are madmom’s public downbeat models (folds 7 and 8). See `NOTICE.md`.
No rekordbox binaries, user databases, audio or artwork are included.
