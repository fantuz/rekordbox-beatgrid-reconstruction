# Paired mixed-music timing check

Use the same six fragments with Recordbox Auto and Studio Adaptive. The first three are earlier development controls. The next three were held back for the initial hi-hat and offbeat-bass comparison. Keep the groups separate and choose new material for any subsequent blind test.

## Inputs

Daniel Gómez-Marín, Rafael Ospina and Javier Díaz-Celi published the [Salsa Dataset](https://doi.org/10.5281/zenodo.13120822) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use IDs 1 through 6 from `audio_fragments.zip` and the original `beat_annotations.zip`. No audio or annotations are included here.

The manifest pins each original WAV, the mono samples passed to the analyzers and the full annotation text by SHA-256. The six public fragments contain 30 seconds of mono, signed 16-bit PCM at 48 kHz. Convert the samples to little-endian float32 by dividing by 32768. Use the unmodified sequence. Feed the same bytes to [Recordbox’s CPU adapter](../recordbox/main.rs) in Auto mode with model weights and to [Studio](../../web/adaptive.js) with its matching WebAssembly module. Reuse the full marker lists, including unmatched pickups. Convert Studio times in seconds to the nearest microsecond.

The labels cover the whole song. For each clip we compared the audio signal with 24 frequency bands in the full-song mel plot independently of the detected beats. The largest correlation landed at the first time column on all six. We therefore used a zero origin for every fragment. The raster plot is too coarse to establish sample-level accuracy. The sensitivity check shifts the selected expert beat times by −20 and +20 ms while holding membership fixed. The output has no bar or 5 ms score.

## Score saved outputs

Use a JSON object keyed by the six IDs as strings. Each entry has two fields, `recordbox` and `studio`. Each field contains `pcm_sha256` computed from the actual input and `times_us`, a strictly increasing list of integer microseconds. Use an empty list for a completed scan with no markers. An interrupted scan is an incomplete run. Record the source revisions and model path alongside the report.

```sh
python tests/grid_transfer/mixed_music.py beat_annotations.zip markers.json > mixed-report.json
python -m unittest discover -s tests -p test_mixed_music.py
```

The evaluator checks both declared input hashes against the manifest and hashes each label file. It reports ordered one-to-one hits, misses, extras and F1 against expert taps at 50 and 70 ms. Pool counts within each split before calculating a combined F1. The two agreement fractions use the same number of paired markers but divide by each grid's own size. An empty denominator returns null. Keep agreement independent of correctness. These excerpts provide one small genre-specific check.
