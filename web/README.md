# Beatgrid Studio

**[Download Studio v0.2.0](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/download/v0.2.0/beatgrid-studio-v0.2.0.zip)** · [Latest release](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/latest)

Extract the ZIP and open `index.html` in a modern browser. Select **120 → 100 demo** and press **Play**. Playback, analysis and export run on the device. The page embeds its WebAssembly module and requires no web server, network requests, microphone or account.

## Build and verify

Use Python 3.11+, Rust 1.82+ with rustup, and the following commands from the repository root. The build uses only the standard libraries. The comparison tests also need NumPy and Node.js 20+.

```sh
rustup target add wasm32-unknown-unknown
python web/build.py
python web/test.py
```

The test builds Studio and reads the WebAssembly back from the generated HTML.
To also run the offline browser check, install `playwright-core@1.62.1` and
Chrome, then run `python web/test.py --browser`. Set `STUDIO_BROWSER=msedge`
to use an installed Edge. The check exercises the two-tempo demo and passes
Python detections and a fitted 127.4 BPM grid through Studio's JSON reader and
exporter, checking beat numbers, tempo labels and microsecond timestamps.

The Linux job in **Beatgrid checks** runs both checks from the source archive.
For a development build, the **beatgrid-studio** artifact contains the tested
page. Publishing the file to Pages is a separate step.

Open `web/dist/index.html`. The checked-in `studio.html` is a template. The build inserts `adaptive.js` and compiles `tempo.rs` into an embedded module. The generated file is ignored by Git. To publish, put the built HTML at the root of the separate `gh-pages` branch as `index.html`. Check for changes on that branch before replacing it. The starting UI here comes from the [published browser edition](https://github.com/fantuz/rekordbox-beatgrid-reconstruction/commit/c8936677b922bfe382cca42d95f561ec699180b5).

## Compare estimates

### Compare two pulse positions

To try **Pulse confidence**, play the **120 → 100 demo** and switch
the click between **A · Current grid** and **B · Half-beat later**.
B uses the midpoint of each adjacent pair of beats. Look for dashed aqua markers at +250 ms in the first section and
+300 ms after the change. A stays numbered. Only the click and overlay change.
Switching sources or editing the grid resets the preview to A. Loops, bar
labels and JSON exports always use the original grid.

Each block covers one of up to 16 nearby intervals. The two percentages show
how often a bass attack clearly favors A or B on the first audio channel.
The [Rust scorer](pulse.rs) checks for an increase in low-frequency energy.
Ordinarily a 2.25× advantage in energy rise wins. When both positions have
bass, the scorer also looks for a falling pitch in the first 64 ms, a common
feature of a kick. It can also check a shorter quiet period before a hit when
the previous note overlaps. These extra cues must recur on at least half the
valid intervals before they can change any votes. In such windows a single
falling pitch wins over a competing bass note. A sustained conflict without
a distinct pitch sweep gets no vote. Ties and silence support neither
side, so the percentages can sum to less than 100%. Incomplete audio windows
and gaps are excluded. Scores need eight complete intervals and four with
bass attacks. Strong support starts at 75%. A weaker preference requires at
least 50% with a lead of 25 percentage points.

These are local evidence counts. Even 100% can follow a deliberate offbeat
bass line. Check by ear before moving the grid. Neither score identifies
beat one, verifies the tempo octave or measures millisecond alignment.

The Studio test runs 512 deterministic loops through the packaged WebAssembly
module at four sample rates. It swaps the kick between A and B, includes
louder sustained offbeats and reverses the relative lengths of the two sounds.
It checks both wrong choices and how often the scorer withholds a choice.
Pitched bass lines can still resemble kicks. Listen before making edits.
Marker-only and streamed tracks allow click preview without audio scores.

### Offbeat bass during analysis

A loud bass note between kicks can dominate the initial attack sequence.
During **Analyse tempo**, Studio checks the other phase in blocks of 8–16
intervals. It moves to the quieter attacks only if at least 75% of *each*
block both vote for the midpoint and have less bass power there in the
first 32 ms. The final block overlaps if needed. This extra check uses the
same pitch-sensitive comparison as the pulse panel.

The scan must also find a bass attack near every midpoint, within 10% of a
beat and at most 40 ms away. Studio checks for actual attacks just before
and after the sequence as well. Missing interior attacks, conflicting
sections or long gaps keep the original chain. The scan never fills a rest
with calculated timestamps. Pitched notes can still resemble kicks, so
listen to both click positions. Manual grids, imported grids and the A/B
preview controls are unchanged.

`python web/test.py` checks this at 8 to 48 kHz on steady 120 and 133 BPM
programs with a quarter-beat edit, and on programs with uneven kick and bass
levels through a step from 124 to 130 BPM and a ramp from 122 to 132 BPM. It
requires every kick within 5 ms with no extra markers, and keeps the bass
train when the kicks lack a falling pitch.

### Check gaps after a scan

Use **Next gap** to inspect breaks longer than 1.5 seconds in an adaptive grid. The review skips a quarter second next to the bordering beats and looks for at least half a second above −55 dBFS in 10 ms frames. Quiet breaks and audio without a steady pulse remain available for inspection. A scan that finds no usable grid still falls back to manual review.

**Preview extra clicks** appears when the separate pass finds a steady sequence of rising attacks in a gap. Ten or more attacks must follow a tight local clock. Runs with at least eight attacks can also qualify if their low-frequency waveforms repeat. Each amber mark corresponds to a measured attack. Listen for subdivisions, speech and misleading patterns. The preview gives no bar numbers and leaves the normal beat count, tempo curve, loops and JSON untouched. Select A or B, edit the grid or start a beat loop to clear it.

### Half-time and double-time

**Pulse rate** checks how often similar attacks recur. At a local 120 BPM the candidates are 60, 120 and 240 BPM. The B click is still a shift by half a beat at the original rate.

Each pair of grid intervals supplies four positions, two markers and their midpoints. A single recurring hit in the same slot can support half rate. Alternating hits support the current rate. Four comparable attacks support double rate. A second check uses sharp broadband onsets when the bass pattern is sparse. Repeated hi-hats, contrasting timbres and unbalanced levels can suppress a vote. The percentages show pattern support after these checks, including quiet pairs in the denominator. Only rates from about 54.5 to 240 BPM are evaluated. A rate hint requires support from every complete pair, with at least four pairs available. The scores measure repeated attacks. Even 100% support cannot establish the musical tempo. Gaps, unstable intervals and missing evidence can suppress the suggestion.

The panel shows how many complete pairs contain an attack. For example, **6/8 active pairs** means that the detector found an attack in six of eight pairs. Percentages still use all eight pairs. With fewer than four complete or active pairs the panel withholds percentages. Uneven spacing can prevent a rate estimate altogether.

When there is enough audio, the panel distinguishes no repeating pattern, partial support for one rate and pairs supporting different rates. Even seven agreeing pairs out of eight leave the choice open. Try a steadier passage or listen across the change. The review keeps the same window and never moves markers.

A kick played every other beat, regular bass subdivisions and syncopation can all suggest a different rate from the intended tempo. Listen across several phrases before adjusting the grid. The panel never applies a tempo change.

### Review the bar

**Accent review** follows A's existing four-beat count. With at least three complete groups, one position can stand out if all four attacks are present, one is clearly stronger than the others, and the same position wins in at least three groups with no conflicting winner. When the pattern has fewer strong kicks, you may instead see four counts. Each is the number of strong bass attacks at that grid position in four complete groups, in order from 1 to 4.

The panel checks marker spacing, label continuity and competing midpoint attacks. It hides uncertain patterns. Bass can accent beat three or a syncopation. Listen for a phrase boundary before treating any accent as beat one. The panel leaves numbering intact.

### Compare beat sources

1. Choose **120 → 100 demo**. The 32-second loop has 58 synthetic attacks. The graph drops from 120 BPM to 100 BPM around 16 seconds. Click either side of the curve and check the green local BPM value.
2. Play with the click. Switch **Beat source** between **Local grid** and **Adaptive grid** to compare constant and changing tempo. Manual tempo and anchor changes belong to Local grid.
3. Choose **Audio** and **Analyse tempo** to try your own track. The scan uses the first channel of a browser-decoded track from eight seconds to 15 minutes, up to 80 MiB and 192 kHz. Larger tracks retain local streaming, manual grids and JSON import.
4. For a native comparison, run the Python detector on the same track. Reopen the audio and import `beats.json`. **Detected beats** plays observations. **Fitted grid** displays refined timestamps and the per-beat BPM curve when supplied.

```sh
python detect.py track.mp3 --mode dynamic --grid --json beats.json
```

The browser export includes displayed beat times in seconds and beat positions in the bar. The adaptive and labelled fitted views also include grid timestamps in microseconds and tempo labels in hundredths of a BPM. Exported timestamps follow the browser's playback timeline.

## Long audio files and detector JSON

Audio and JSON stay in the browser. Studio uploads nothing and has no fixed
audio file-size limit. The timeline accepts tracks from 0.1 seconds up to 12
hours, depending on browser and codec support.

| Track | What Studio does |
| --- | --- |
| Decodable, up to 15 minutes and 80 MiB | Decodes the whole file, draws the waveform and estimates a local grid. **Analyse tempo** is available from 8 seconds and up to 192 kHz. |
| Longer or larger standard PCM WAV | Streams playback and reads the file in blocks of up to 2 MiB, drawing the waveform as it goes. The local grid comes from the first 90 seconds of the first channel. |
| Longer or larger in any other format | Streams playback without a waveform. Tap the tempo or import detector JSON. |

The streamed WAV path accepts 8-, 16-, 24- and 32-bit integer or 32-bit float
PCM, including `WAVE_FORMAT_EXTENSIBLE`, at 8 to 384 kHz. The `fmt ` and `data`
headers must lie in the first 64 KiB and the data length must agree with the
duration the browser reports. Streamed tracks have no **Analyse tempo** scan and
no audio scores in the pulse panels, so use the Python detector for them.

To compare detector output, open the matching audio first, then **Import JSON**
from the [Python detector](../README.md#usage):

```sh
python detect.py track.mp3 --model model8 --grid --json beats.json
```

**Detected beats** plays the top-level observations. **Fitted grid** plays
`grid.beats` and shows a tempo curve when every row has an integer centi-BPM.
Import accepts files up to 32 MiB with 300,000 beats per list. `beats` needs at
least two `[seconds, beat]` pairs in increasing order, with beat numbers 1 to 4.
Without audio the markers play against the click alone. Studio warns when the
JSON duration differs from the open track and shows only the markers inside it.

The [live page](https://fantuz.github.io/rekordbox-beatgrid-reconstruction/)
is the `index.html` on the separate `gh-pages` branch. A merge to `main` does
not update the live page. Publish a tested build as described in
[Build and verify](#build-and-verify).

## Scope of the port

| Native code | Browser implementation |
| --- | --- |
| `focus.onset_envelope`, `focus.legacy_pulse` | Compute full-band and bass attacks and search the same lags by direct autocorrelation in eight-second windows. |
| `adaptive.choose_mode` | Apply the strength and sustained period-change thresholds to windows spaced four seconds apart. Show the result as advice. |
| `adaptive.local_tempos` | Apply the same median and interval clustering rules to obtain per-beat tempo labels. |

The JavaScript adapter chooses a sequence of strong attacks near the local period. It starts a four-beat count at the first retained attack and restarts after long gaps. Syncopation, weak attacks, sparse intros and pickup notes can yield missing beats or incorrect bar positions. Browser decoding can resample or trim padding differently from FFmpeg. The Python detector remains the reference for neural beat observations, downbeat inference, transient repair and native clock handling. No neural model data, FFmpeg or Python runtime is bundled.

The tests compare native pulse estimates and mode selection at 24, 44.1 and 48 kHz, check interval labels and require synthetic steady and stepped beats to land within 5 ms of the programmed attacks. They also check silent input and isolated tempo deviations.

### Start offsets and bar position

`python web/test.py` also scans each steady, stepped and three-beat-rest
fixture after removing 43, 97, 137, 211, 313 and 487 ms. The test restores
the exact number of removed samples before comparing each complete attack
with both the programmed timestamp and the original scan. Both comparisons
must stay within 5 ms. A cut through a kick can leave a single detectable
fragment inside the remaining 160 ms waveform. The log counts it separately.

The rest fixture mutes three consecutive kicks after synthesis, preserving the
original accents and four-beat count. Studio currently restarts its counter
after the gap. On the uncut signal all 61 attacks land within 5 ms but only
the first 16 have the programmed position in the bar. The 487 ms cut also
removes the first kick, leaving 60 timed attacks and zero matching bar labels.
The test checks the original bar positions up to the first interruption and
reports agreement after it so a future correction can improve the count.
These synthetic checks exercise the adapter and packaged WebAssembly on PCM.
They cannot establish downbeat accuracy on music or browser decoding offsets.
