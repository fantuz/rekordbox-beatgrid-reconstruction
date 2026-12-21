# Auto grid regression across releases

Run one job for each baseline. The workflow pins the current Recordbox checkout and the two Beatgrid and three Recordbox release checkouts by commit. The script reads the selected checkout paths. The tag names the baseline in the report. It does not fetch a release.

From the current Beatgrid checkout with NumPy, Rust and Cargo installed, run the command for the selected baseline. Use a separate output directory or preserve `release-gate.json` between calls.

```sh
python tests/recordbox/test_release_gate.py
python tests/recordbox/release_gate.py --project beatgrid --tag v0.1.0 --baseline ../beatgrid-010 --recordbox ../rb-current
python tests/recordbox/release_gate.py --project recordbox --tag v0.11.1 --baseline ../rb-0111 --recordbox ../rb-current
```

Beatgrid uses the checkout containing the script as current. For Recordbox, `--recordbox` is current. Both need the pinned Recordbox generator for identical drum programs. A minimal Recordbox checkout includes `app/src/analysis/`, `app/src/analysis.rs`, `app/src/model.rs` and `app/Cargo.lock`. Beatgrid needs its detector sources and models.

- The four default programs are steady 120 BPM, fractional 127.4 BPM at 44.1 kHz, the 120→100 BPM step and Recordbox’s 120→126 BPM program. Use `--full` for all 22, including the 48 kHz control, rests, tempo ramps, offbeat bass and missing kicks.
- `--repeat 3` runs three pairs per track and alternates order. The default is one. Each trial starts a fresh process. The Python adapter supplies predecoded mono PCM. The Rust probe runs the target revision’s grid code using the shared model adapter. The timing excludes process startup and audio decoding.
- Each complete Auto grid must preserve every timestamp in microseconds, beat number and tempo in hundredths of a BPM. Empty, unordered, unstable or different grids fail the job. The JSON contains both grids, the first differing index, the input audio hash, detector routes, timing samples and one-to-one kick hits within 5 and 50 ms. A failed build or interrupted measurement can leave an incomplete report.
- Detector timings and hit counts are descriptive. Matching a historical grid can preserve historical errors. Do not use shared-runner timings as a pass threshold. Deliberate estimator changes need a separately reviewed baseline decision. Test the GUI and explicit non-Auto modes independently.
- Each Recordbox pair also runs the current [Classic estimator](CLASSIC.md) once on the same input. The report keeps its runtime, beat list, timing and bar scores and a comparison with the current Auto grid. Dynamic fixtures use Classic Dynamic. Classic disagreements never replace Auto markers or affect the timing comparison.

## Require a Recordbox kick recovery

The reusable workflow accepts the optional boolean input `require_kick_recovery`. Its default is false. Set it to true only on a Recordbox revision that implements the phase repair. The equivalent command is

```sh
python tests/recordbox/release_gate.py --project recordbox --tag v0.11.1 --baseline ../rb-0111 --recordbox ../rb-current --require-kick-recovery
```

This runs the full 22 programs against each Recordbox baseline in CI. It requires exactly five changed grids. On 120→126 BPM, the 118→132 BPM ramp, quiet hats, loud hats and gradual tempo, the release must match every programmed hi-hat and zero kicks within 50 ms. The candidate must match all kicks within 5 ms with no extra markers or hi-hat hits within 50 ms. The model path, bar numbers and tempo fields for retained rows must stay the same. Only the ramp and gradual cases drop one unsupported final marker. The other 17 grids must still match exactly. Beatgrid comparisons always require equality.

Successful repairs report `kick-recovery` and keep the first difference, both grids and scores for review. The timing preview still runs the candidate’s localization code. It takes its input from the corresponding release grid because the corrected Auto midpoints now fall between kicks.

## Require onset timing recovery as well

For the next Recordbox Auto change, pass both reusable workflow inputs
`require_kick_recovery: true` and `require_onset_recovery: true`. The command-line
equivalent is `--require-kick-recovery --require-onset-recovery`. The second
option cannot run alone. Without it the original comparison policies apply.

The combined check still requires all five kick recoveries above. The five
short programs must now correct 330 early markers. The other 12 grids must
still match exactly. The baseline identifies consecutive runs of at least
12 grid rows that match consecutive reference beats 6–20 ms later. Each
target must move within 5 ms of that same programmed attack.

| Program | Historical markers | Required corrections | Unchanged markers |
|---|---:|---:|---:|
| Steady | 40 | 40 | 0 |
| Fractional at 44.1 kHz | 32 | 32 | 0 |
| Fractional at 48 kHz | 32 | 32 | 0 |
| Tempo step | 117 | 116 | 1 |
| Rest across the tempo step | 119 | 110 | 9 |

The detector route, bar numbers, tempo fields and all 50 ms reference
associations must stay fixed. The late step marker, the isolated early
marker at the rest, and the eight unmatched rest markers stay untouched.
A passing report records `kick-and-onset-recovery` and the five reference
grids. The independent timing preview still uses the historical hi-hat
grids. Beatgrid comparisons continue to require exact equality.

## Check the timing preview

After the v0.11.3 comparison, run the following against the same current Recordbox checkout.

```sh
python tests/recordbox/test_midpoints.py
python tests/recordbox/check_midpoints.py ../rb-current release-gate.json --release
```

This checks attack localization on the 120→126 BPM Auto grid and adds 118→132 BPM on a full run. The separate Dynamic comparison also covers 124→132→124 BPM, where Auto can choose a different phase. These controlled programs deliberately place kicks near B. Each requires at least 98% of midpoints to receive an estimate, at least 98% to end within 5 ms, and all to remain within 50 ms. No grid is edited. This test cannot establish that a listener would choose B.
