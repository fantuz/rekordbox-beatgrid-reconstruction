# Optional human-performance check

Use [Google’s Groove MIDI Dataset v1.0.0](https://magenta.withgoogle.com/datasets/groove) to test against independently captured MIDI events. This exercise compares grid placement and examines the timing estimator used by Recordbox’s B preview. It runs separately from the synthetic suite. It never opens a music library or changes a grid.

## Reproduce

Use Python 3.11+, NumPy and a Rust release toolchain with Cargo. Run from the Beatgrid source root. The adjacent Recordbox checkout must contain `app/src/analysis/precision/attack.rs` and its parent `precision.rs`. Use the same Recordbox revision throughout a comparison. Record both commit IDs alongside your results.

```sh
python tests/recordbox/groove_compare.py ../recordbox --cache ../groove-cache --download --out ../groove.json
```

The first run fetches about 27.5 MB, including a MIDI ZIP and five small byte ranges from Google’s audio archive. Input sizes and SHA-256 hashes are checked before decoding. No complete audio archive is needed. Omit `--download` to use only cached music. Cargo may fetch dependencies when building the CPU probe. Keep the cache outside the repository.

Run the five independent performances separately. These add 18.2 MB if the MIDI cache already exists.

```sh
python tests/recordbox/groove_compare.py ../recordbox --cache ../groove-cache --holdout --download --out ../holdout.json
```

To retest the timing estimator alone, reuse the measured grids. This path compiles the selected Recordbox onset source directly with rustc. It skips Cargo and both detectors. The JSON records hashes of the normalized onset source and the earlier report.

```sh
python tests/recordbox/groove_compare.py ../recordbox --cache ../groove-cache --replay ../groove.json --out ../replay.json
python tests/recordbox/groove_compare.py ../recordbox --cache ../groove-cache --replay ../holdout.json --holdout --out ../holdout-replay.json
```

## Read the results

- Each clip uses its first 20 seconds downmixed to mono. The grid comparison uses Recordbox Auto, Dynamic and Classic Dynamic alongside Beatgrid Python Auto and Dynamic.
- `clock` measures matches with interior MIDI quarter-note positions. `kicks` uses the nearest played MIDI kick within 50 ms of each such position, at most one per quarter. This excludes syncopated hits as grid targets. The two references can differ because drummers play ahead of or behind the click.
- Each grid and its raw midpoints are scored separately. Ordered matches use a 50 ms limit. `hits5` counts the tighter subset. Errors are in microseconds and negative numbers indicate early markers. A high match count can coexist with extra emitted markers.
- `simulated` is a separate timing experiment. It treats existing Auto markers as candidate times for the B timing function, duplicates the mono channel into stereo and keeps the starting position if the function declines. The same MIDI matches are scored before and after, even when an adjustment moves a marker outside tolerance. This measures local attack timing only. It does **not** count A/B recommendations, modify automatic markers or estimate the chance that B is preferable. See each track’s `events` for the paired residuals.
- `test` and `train` are the original dataset splits. The five default clips informed development. The five holdout clips were chosen from metadata after freezing the timing code. Two holdout drummers did not appear in the development set. If the code is tuned using these results, reserve further recordings for independent evaluation.
- The material contains human performers playing electronic kits. Full mixes with melodic bass and independent listeners’ beat annotations remain separate tests.

### Development clips

| Groove ID | Style | BPM | Split |
|---|---|---:|---|
| drummer1/session3/7 | Disco | 120 | train |
| drummer8/eval_session/1 | Funk | 138 | test |
| drummer7/session2/53 | Rock | 135 | test |
| drummer7/session2/93 | Hip-hop | 75 | test |
| drummer5/eval_session/7 | Pop | 138 | test |

### Holdout clips

| Groove ID | Style | BPM | Split |
|---|---|---:|---|
| drummer3/session1/11 | Rock | 120 | test |
| drummer5/eval_session/3 | Soul | 86 | test |
| drummer7/session2/112 | Jazz fusion | 96 | test |
| drummer8/eval_session/2 | Funk | 105 | test |
| drummer9/session1/7 | Rock | 100 | test |

## Attribution

Groove MIDI Dataset v1.0.0 © Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [dataset, download and attribution information](https://magenta.withgoogle.com/datasets/groove) and Gillick et al., [Learning to Groove with Inverse Sequence Transformations](https://proceedings.mlr.press/v97/gillick19a.html). The local test crops and downmixes the recordings, parses MIDI note 36 and tempo events, and computes aggregate and per-event errors. No audio or MIDI files are distributed with these tests.
