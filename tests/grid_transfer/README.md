# Select a pulse before moving individual beats

This offline experiment uses the existing [Recordbox probe](../recordbox) in both directions. The detector, Studio and exported beat grids are unchanged. No recordings or new model data are required.

## Reproduce

Use a checkout of [Recordbox d262e82](https://github.com/fantuz/recordbox/tree/d262e82ee316e14d59469466fc316114729cb655), Python 3.11+, NumPy and Rust with Cargo. Run from the reconstruction root. For the ten long programs, extract the two native JSON artifacts from [the same CI run](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/actions/runs/49163889684), placing each in a separate directory. They can also be generated locally with the two native suites below. Use separate output filenames for each experiment.

```sh
python tests/recordbox/compare.py ../recordbox --suite native-0-4
mv grid-comparison.json first.json
python tests/recordbox/compare.py ../recordbox --suite native-5-9
mv grid-comparison.json second.json
python tests/grid_transfer/paired.py first.json second.json -o effects.md
python tests/grid_transfer/transfer.py ../recordbox --native first.json second.json --output replay.json
python tests/grid_transfer/transfer.py ../recordbox --output challenge.json
python -m unittest discover -s tests -p test_grid_transfer.py
rustc --edition=2021 --test tests/grid_transfer/transient.rs -o /tmp/transient-tests
/tmp/transient-tests
```

The replay checks the generator clock, duration and every kick and hat position before using previously inferred grids. The input artifacts lack PCM hashes. Keep the local PCM digest and source revisions with the output. The long programs use the benchmark's explicit Normal or Dynamic mode. The seven new controls use Python Auto to choose a mode for all candidates. The two suites answer different questions.

## What to measure

### Opt-in pulse and bar passes

Use a fresh matching pair of native comparison JSON files from the same
run of [Recordbox grid comparison](../../.github/workflows/compare-recordbox.yml).
Use the Recordbox revision pinned in that workflow for local reproduction.
The historical artifacts above predate these passes.

```sh
python tests/grid_transfer/pulse_effects.py first.json second.json -o pulse-effects.md
```

The report recomputes one-to-one matches from emitted beats and reference
events. It pairs the ten programs before and after both passes and reports
kick F1, hi-hat matches, and bar labels on shared and recovered kicks.
Recordbox trials run the Python passes on a copy of the Rust grid. The
original results and both directions of agreement remain in the comparison
JSON. All ten programs use one generator and informed development.

### Earlier selection and timing experiment

1. **Recordbox to Python.** Compare Python, Classic and Refined grids against the same low-frequency rises. Rank candidates by amplitude-weighted support within 55 ms. Keep Python if the best score is below 0.40 or its gain is below 0.08. These are exploratory thresholds. No reference labels enter the selector.
2. **Python to Recordbox.** Apply the Rust port of [focus.transient](../../focus.py) to the explicit model and separately to the selected candidate. Each update must preserve beat count, order, bar positions and centi-BPM. An existing half-beat error lies outside this local search.
3. **Separate the effects.** Inspect hits at 5 and 50 ms, unmatched output, hat matches, bar labels and local tempo. Pooled F1 is twice the total hits divided by the sum of emitted beats and targets. The paired report weights each program equally and includes a two-sided sign-flip test, Holm adjustment and whole-program resampling. All ten long programs use one generator.

## Results to challenge

On the 3,546 programmed kicks from the pinned benchmark, the explicit Recordbox model gained 507 matches within 5 ms from the timing pass alone, from 1,378 to 1,885. It still matched 1,963 offbeat hats at 50 ms. The selector alone recovered 3,544 kicks at 50 ms but only 2,361 at 5 ms. Both stages together recovered 3,544 at 5 ms with 3,612 output beats. Of the 68 extra outputs, 63 occur in the program containing the long rest.

On the seven new controls the combined score fell to 389/466 tight hits with 470 emitted beats, or 83.1% pooled F1. Classic alone had 367 hits and 426 outputs, or 82.3%. The strong offbeat bass control is a counterexample. Classic found all 71 kicks while the combined path found zero. A strong low note can dominate a quieter kick. Preserve competing phases for inspection and test confidence on unseen, annotated music before considering a default.

Related work includes [phase and octave selection](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/issues/14), [bar positions](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/issues/12) and [Recordbox timing and clocks](https://github.com/fantuz/recordbox/issues/222).
