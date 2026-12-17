"""Compare opt-in pulse + bar candidates with their own native baseline.

python pulse_effects.py first.json second.json -o effects.md
"""

import argparse
import glob
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

if __package__:
    from . import paired
else:
    import paired


PATHS = {"py-model": "Python explicit", "py-auto": "Python Auto",
         "rb-model": "Recordbox explicit", "rb-auto": "Recordbox Auto"}


def load(patterns):
    cases, sources = {}, []
    for pattern in patterns:
        roots = sorted(map(Path, glob.glob(pattern, recursive=True)))
        if not roots:
            raise ValueError(f"No input found for {pattern}")
        for root in roots:
            files = sorted(root.rglob("grid-comparison.json")) if root.is_dir() else [root]
            for path in files:
                raw = path.read_bytes()
                native = {k: v for k, v in json.loads(raw).items() if re.fullmatch(r"rb\d+-\S+", k)}
                if not native:
                    continue
                if cases.keys() & native.keys():
                    raise ValueError(f"Duplicate native program in {path}")
                cases.update(native)
                sources.append(f"- `{path.parent.name}/{path.name}` SHA-256 `{hashlib.sha256(raw).hexdigest()}`")
    if sorted(k.split("-")[0] for k in cases) != [f"rb{i}" for i in range(10)]:
        raise ValueError("Expected the ten native programs rb0 through rb9 exactly once")
    return dict(sorted(cases.items())), sources


def matches(reference_us, rows, tolerance):
    """Same chronological one-to-one pairing as tests/recordbox/compare.py."""
    j = 0
    for i, time in enumerate(reference_us):
        while j < len(rows) and rows[j][0] < time - tolerance:
            j += 1
        if j < len(rows) and rows[j][0] <= time + tolerance:
            yield i, j
            j += 1


@dataclass(frozen=True)
class Score(paired.Score):
    bars: dict[int, bool]  # Reference kick index -> correct beat within the bar.


def score(case, rows):
    ref = case["reference"]
    kicks, hats = [r[0] for r in ref], case["hat_times_us"]
    for times in (kicks, hats, [r[0] for r in rows]):
        if not times or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("Expected nonempty, strictly ordered native event times")
    bars = {i: ref[i][1] == rows[j][1] for i, j in matches(kicks, rows, 50000)}
    return Score(len(kicks), len(rows), len(list(matches(kicks, rows, 5000))), len(bars),
                 len(hats), len(list(matches(hats, rows, 50000))), bars)


def compare(track, case):
    modes = [m for m in ("normal", "dynamic") if f"py-{m}" in case["results"]]
    if len(modes) != 1:
        raise ValueError(f"Expected one explicit mode on {track}")
    pairs = {}
    for path in PATHS:
        key = path.replace("model", modes[0])
        try:
            pairs[path] = [score(case, case[source][key]["beats"])
                           for source in ("results", "pulse_candidates")]
        except KeyError as error:
            raise ValueError(f"Missing {error} for {track} {key}") from error
    return pairs


def report(cases):
    tracks = {name: compare(name, case) for name, case in cases.items()}
    kicks = sum(len(c["reference"]) for c in cases.values())
    hats = sum(len(c["hat_times_us"]) for c in cases.values())
    lines = [
        "# Opt-in pulse and bar refinement",
        "",
        f"Ten synthetic Recordbox programs contain {kicks:,} kicks and {hats:,} hi-hats. "
        "Each path compares its original grid with the same grid after both Python passes. "
        "Explicit uses the fixture's Normal or Dynamic mode. Auto uses the engine's choice.",
        "",
        "| Path | Mean F1 at 5 ms, before → after | Δ (pp) | 95% range | Wins / ties / losses | Exact p | Holm p | Δ F1 at 50 ms (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = {path: [t[path] for t in tracks.values()] for path in PATHS}
    changes = {path: [b.f1(5) - a.f1(5) for a, b in group] for path, group in pairs.items()}
    ps = [paired.exact_p(d) for d in changes.values()]
    for path, p, adj in zip(PATHS, ps, paired.holm(ps)):
        d, group = changes[path], pairs[path]
        low, high = paired.resample(d)
        before, after = [fmean(x.f1(5) for x in scores) for scores in zip(*group)]
        loose = fmean(b.f1(50) - a.f1(50) for a, b in group)
        lines.append(
            f"| {PATHS[path]} | {before:.2%} → {after:.2%} | {100*fmean(d):+.2f} "
            f"| {low:+.2f} to {high:+.2f} | {sum(x > 0 for x in d)} / {d.count(0)} / {sum(x < 0 for x in d)} "
            f"| {float(p):.4f} | {float(adj):.4f} | {100*loose:+.2f} |"
        )
    lines += [
        "",
        "## Per-program change in kick F1 at 5 ms (percentage points)",
        "",
        "| Program | " + " | ".join(PATHS.values()) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(tracks):
        lines.append(f"| {name} | " + " | ".join(f"{100*float(d[i]):+.2f}" for d in changes.values()) + " |")
    lines += [
        "",
        "## Event counts across all programs",
        "",
        "| Path | Grid | Outputs | Kicks 5 ms | Misses 5 ms | Extras 5 ms | Kicks 50 ms | Hats 50 ms | Correct bars 50 ms | Wrong bars 50 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path, group in pairs.items():
        for label, scores in zip(("Before", "After"), zip(*group)):
            outputs, hits, loose, offbeat = [sum(getattr(s, k) for s in scores)
                                             for k in ("output", "hits5", "hits50", "hats50")]
            right = sum(sum(s.bars.values()) for s in scores)
            lines.append(f"| {PATHS[path]} | {label} | {outputs:,} | {hits:,} | {kicks-hits:,} "
                         f"| {outputs-hits:,} | {loose:,} | {offbeat:,} | {right:,} | {loose-right:,} |")
    lines += [
        "",
        "## Beat within the bar on the same kicks",
        "",
        "Common kicks match within 50 ms on both grids. Count label changes on those kicks "
        "separately from correct labels on recovered kicks that previously had no match.",
        "",
        "| Path | Common kicks | Wrong → correct | Correct → wrong | Correct / recovered | Programs with fixes or regressions |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for path, group in pairs.items():
        labels = [(a.bars[i], b.bars[i]) for a, b in group for i in a.bars.keys() & b.bars.keys()]
        recovered = [b.bars[i] for a, b in group for i in b.bars.keys() - a.bars.keys()]
        changed = [name for name, (a, b) in zip(tracks, group)
                   if any(a.bars[i] != b.bars[i] for i in a.bars.keys() & b.bars.keys())]
        lines.append(f"| {PATHS[path]} | {len(labels):,} | {labels.count((False, True)):,} "
                     f"| {labels.count((True, False)):,} | {sum(recovered):,} / {len(recovered):,} "
                     f"| {', '.join(changed) or 'None'} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "Ordered one-to-one matches use the synthesized reference events and emitted beats. "
        "Kick F1 equals twice the matches divided by reference kicks plus outputs. "
        "A continuous grid through silence can count as extra beats. "
        "Bar labels measure agreement with the programmed four-beat cycle.",
        "",
        "Each program has equal weight in the paired F1 changes. Positive changes favor the candidate. "
        "The ranges resample whole program pairs 20,000 times with seed 20261213. "
        "Two-sided exact tests flip the sign of each paired change under exchangeability. "
        "Holm adjusts the four exploratory 5 ms comparisons. With few changed programs, "
        "a resampling range can exclude zero while the exact test remains inconclusive.",
        "",
        "The programs share a synthesizer and informed development. These in-sample results "
        "cannot establish performance on unseen music or isolate the two passes. "
        "The Recordbox rows measure Python post-processing of Recordbox outputs.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Directory, JSON file or glob")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data, sources = load(args.inputs)
    args.output.write_text(report(data) + "\n## Inputs\n\n" + "\n".join(sources) + "\n", encoding="utf-8")
