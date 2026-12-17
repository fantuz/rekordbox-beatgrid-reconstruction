# Review a pulse against Recordbox Classic

The comparison suite already runs Recordbox Classic once per fixture. Reuse that independent timing estimate to inspect disagreements in both Recordbox and Beatgrid. This step reads the existing JSON, requires only Python’s standard library and leaves every grid untouched.

From the Beatgrid project root, after running `tests/recordbox/compare.py`, run

```sh
python tests/recordbox/test_classic_review.py
python tests/recordbox/classic_review.py grid-comparison.json > classic-review.json
```

## Reading the report

Each fixture names the Classic mode the suite actually measured. Dynamic fixtures use Classic Dynamic. This is a controlled comparison using a known mode. It does not select a mode for unfamiliar music.

- `results` covers Auto plus Normal or Dynamic in both engines. `pulse_candidates` repeats the check on their existing experimental outputs. Bar-only candidates have the same timestamps as the original, so that comparison is omitted.
- Each complete interval supplies **A**, the current marker, and **B**, the exact midpoint before the next marker. The last marker has no midpoint. A or B must match Classic within 50 ms while the other misses. The two `longest_` counts are uninterrupted runs of such agreements. These counts measure timing agreement with Classic and do not use the GUI bass votes.
- `octave` counts approximate half-time or double-time spacing, including isolated skipped pulses. `tempo` counts other local disagreements exceeding 12.5%. The comparison clock uses the median interval among up to eight nearby Classic markers. `gap` covers intervals outside 250–1,100 ms. `uncovered` covers insufficient nearby markers. `both` and `neither` describe ambiguous or absent support. All six conditions abstain.
- `reference` checks the decisions against programmed kicks after the timing comparison. For each phase, `_hit` means the supported marker matched, `_other` means the opposite marker matched, and `_neither` means both missed. These interval counts do not replace the existing one-to-one accuracy scores. `classic_score` keeps the Classic result’s 5 ms, 50 ms and bar-label measures visible.

## Known limitations

On the 120→126, 118→132 and 124→132→124 programs in the [initial comparison](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/runs/49946538898), Classic Dynamic agreed with B for all 1,293 raw Recordbox Dynamic intervals and 1,290 raw Beatgrid Dynamic intervals. It agreed with A for all 1,291 intervals of each engine’s pulse candidates. The candidate beat counts differ from the originals.

Agreement can still be misleading. Classic placed 788 of the 1,294 matched kicks on a different beat of the bar from the generator. The 126 BPM break produced 63 agreements through silence for each engine. The raw 174 and 72 BPM cases skipped 434 and 359 intervals per engine because the pulse rates differed by an octave. Treat disagreements as listening cues. Never shift a grid or relabel a bar from these counts alone.
