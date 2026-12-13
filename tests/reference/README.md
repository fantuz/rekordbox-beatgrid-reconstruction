# Reference tracks

The exactness gate needs local reference pairs:

```
tests/reference/<name>/
  audio.m4a
  ANLZ.DAT
  ANLZ.EXT   (optional; required for PQT2 microsecond comparison)
```

These files are deliberately not committed: they are user audio and
rekordbox-generated analysis data. Put them here locally to run:

```sh
python tests/verify_exact.py
```

The generator takes only audio. The verifier compares the results with the ANLZ
bar numbers, hundredths of a BPM and recorded timestamps. A populated, matching
`PQT2` supplies the sub-millisecond part of each timestamp.

A missing fractional table or a cleared desktop mirror leaves whole-millisecond
evidence. The default exactness check reports this and exits unsuccessfully.
For those pairs, run a comparison at the stored precision with
`python tests/verify_exact.py --allow-millisecond`. This option still requires
the exact beat count, bar numbers and tempos, and continues to check all
microseconds when they are available.

## Raw and effective times

The signed big-endian PQTZ field at 0x12 shifts playback in milliseconds.
The exactness check compares effective times. An edited reference can therefore
disagree with an audio-only estimate. The lattice check uses raw times because
the edit can move a beat off its original sample clock. Negative effective
times remain visible in the report and keep their original indices.

Use `--grid-unit 48000` to select the output clock, or 44100, 11025 or 12000.
Use `--report results.json` with a fresh filename for JSON diagnostics. Deltas
compare matching indices in microseconds after quantizing to the available
precision. Counts, bar errors and tempo errors are separate.

[Public timing fixtures](../public_grids.json) contain only the PQTZ and PQT2
numeric sections from two [rekordcrate demo pairs](https://github.com/Holzhaus/rekordcrate/tree/68cd702e9c78bde4b9eab477e0a7547a0cb69768/data/complete_export/demo_tracks/PIONEER/USBANLZ).
The test wraps them in minimal PMAI containers and checks 368 and 257 beats
against **fitted** lattice parameters. These data exercise timestamp encoding.
They supply no audio or evidence about the detector. The full-file hashes are
[recorded by Workbench](https://github.com/fantuz/rekordbox-migration-helper/blob/f4f7a41/docs/RECORDBOX-INTEGRITY-REVIEW.md#L57-L70).

## Comparing analysis modes

Supply exactly one file named `audio` with extension m4a, mp3, wav, flac, aif
or aiff per folder. The optional `--mode` accepts legacy, normal, dynamic
or auto. The default timeline is decoder. For an MP3 comparison rerun with
`--timeline rekordbox` and a new report filename. The report records the
selected model, mode, clock, measured trim and inserted lead. The grid
estimator receives audio only. Include both failures and successes when
assessing quality, since matching the first beat alone does not verify the rest.
