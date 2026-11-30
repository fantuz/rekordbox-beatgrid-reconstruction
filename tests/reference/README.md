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
