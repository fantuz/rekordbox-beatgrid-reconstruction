"""Audit native Recordbox comparison jobs using Python 3.10+ and no dependencies.

python paired.py grid-comparison.csv -o effects.md
python paired.py native-0-4.zip native-5-9.zip -o effects.md
python paired.py first-job.log second-job.log -o effects.md
"""

import argparse
import ast
import csv
import hashlib
import itertools
import json
import random
import re
import statistics
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


ENGINES = {
    "rb-standard": "Standard", "rb-refined": "Refined", "rb-classic": "Classic",
    "rb-model": "RB model", "rb-auto": "RB Auto",
    "py-model": "Python", "py-auto": "Python Auto",
}
CONTRASTS = (
    ("rb-refined", "rb-standard"),
    ("py-model", "rb-model"),
    ("py-auto", "rb-auto"),
    ("rb-refined", "py-model"),
    ("rb-classic", "rb-refined"),
)
LOG_LINE = re.compile(r"\b(rb\d+-\S+) ((?:rb|py)-\S+) \[.*?\] [0-9.]+ (\{.*?\})")


@dataclass(frozen=True)
class Score:
    reference: int
    output: int
    hits5: int
    hits50: int
    hats: int
    hats50: int

    def __post_init__(self):
        if not (self.reference > 0 and self.output > 0
                and 0 <= self.hits5 <= self.hits50 <= self.reference
                and 0 <= self.hats50 <= self.hats
                and self.hits50 + self.hats50 <= self.output):
            raise ValueError(f"Inconsistent score or empty native grid {self}")

    def f1(self, ms):
        hits = {5: self.hits5, 50: self.hits50}[ms]
        return Fraction(2 * hits, self.reference + self.output)


def raw_rows(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["direction"] == "kicks":
                    yield row["track"], row["mode"], row
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            data = json.loads(archive.read("grid-comparison.json"))
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        for match in LOG_LINE.finditer(path.read_text(encoding="utf-8-sig")):
            track, mode, score = match.groups()
            yield track, mode, ast.literal_eval(score)
        return
    for track, case in data.items():
        for mode, result in case["results"].items():
            if "score" in result:
                yield track, mode, result["score"]


def load(paths):
    tracks = {}
    for path in paths:
        for track, mode, row in raw_rows(path):
            if not re.fullmatch(r"rb\d+-\S+", track):
                continue  # Short controls have no independent offbeat labels.
            engine = re.sub(r"^(rb|py)-(normal|dynamic)$", r"\1-model", mode)
            engine = engine.removesuffix("-dynamic")
            if engine not in ENGINES:
                continue
            current = tracks.setdefault(track, {})
            if engine in current:
                raise ValueError(f"Duplicate {track} {engine}")
            current[engine] = Score(**{k: int(row[k]) for k in Score.__annotations__})
    if sorted(k.split("-")[0] for k in tracks) != [f"rb{i}" for i in range(10)]:
        raise ValueError("Expected the ten native fixtures rb0 through rb9 exactly once")
    for track, cases in tracks.items():
        if cases.keys() != ENGINES.keys():
            raise ValueError(f"Missing scores on {track} for {ENGINES.keys() - cases.keys()}")
        if len({(x.reference, x.hats) for x in cases.values()}) != 1:
            raise ValueError(f"Inconsistent labels on {track}")
    return dict(sorted(tracks.items()))


def exact_p(diffs):
    """Two-sided sign flips of paired differences. Ties cancel from both counts."""
    nonzero = [x for x in diffs if x]
    cutoff = abs(sum(nonzero))
    extreme = sum(abs(sum(s * x for s, x in zip(signs, nonzero))) >= cutoff
                  for signs in itertools.product((-1, 1), repeat=len(nonzero)))
    return Fraction(extreme, 2 ** len(nonzero))


def holm(values):
    adjusted = [None] * len(values)
    prior = 0
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        prior = min(1, max(prior, (len(values) - rank) * values[i]))
        adjusted[i] = prior
    return adjusted


def resample(diffs):
    """A reproducible percentile interval for mean change in percentage points."""
    rng = random.Random(20261213)
    points = [100 * float(x) for x in diffs]
    means = [statistics.fmean(rng.choices(points, k=len(points))) for _ in range(20000)]
    cuts = statistics.quantiles(means, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def changes(tracks, a, b, ms):
    return [case[a].f1(ms) - case[b].f1(ms) for case in tracks]


def report(cases):
    tracks = list(cases.values())
    kicks = sum(case["rb-standard"].reference for case in tracks)
    lines = [
        "# How much does the estimator change the grid?",
        "",
        f"Ten synthetic Recordbox programs contain {kicks:,} labelled kicks. Each program "
        "gets one vote, so long tracks do not dominate. Positive values favor the first estimator.",
        "",
        "| Comparison | Δ F1 at 5 ms (pp) | 95% resampling range | Wins / ties / losses | Exact p | Holm p | Δ F1 at 50 ms (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    paired = [changes(tracks, a, b, 5) for a, b in CONTRASTS]
    p = [exact_p(diffs) for diffs in paired]
    for (a, b), d, raw, adj in zip(CONTRASTS, paired, p, holm(p)):
        low, high = resample(d)
        lines.append(
            f"| {ENGINES[a]} vs {ENGINES[b]} | {100 * statistics.fmean(d):+.2f} "
            f"| {low:+.2f} to {high:+.2f} | {sum(x > 0 for x in d)} / {d.count(0)} / {sum(x < 0 for x in d)} "
            f"| {float(raw):.4f} | {float(adj):.4f} | {100 * statistics.fmean(changes(tracks, a, b, 50)):+.2f} |"
        )
    lines += [
        "",
        "## Where the gains come from",
        "",
    ]
    for a, b in CONTRASTS[:2]:
        gains = sorted(((case[a].hits5 - case[b].hits5, name.split("-", 1)[1])
                        for name, case in cases.items()), reverse=True)
        total = sum(x for x, _ in gains)
        loose = sum(case[a].hits50 - case[b].hits50 for case in tracks)
        parts = ", ".join(f"{program} ({x:+d})" for x, program in gains if x)
        lines.append(f"- **{ENGINES[a]} vs {ENGINES[b]}** changed the kick count by {total:+,} at 5 ms "
                     f"and {loose:+,} at 50 ms. Changes at 5 ms came from {parts or 'no programs'}.")
    lines += [
        "",
        "| Engine | Mean F1 at 5 ms | Mean F1 at 50 ms | Unmatched outputs at 5 ms | Missed kicks at 5 ms | Hi-hats matched at 50 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in ENGINES.items():
        scores = [case[key] for case in tracks]
        f5, f50 = [statistics.fmean(x.f1(ms) for x in scores) for ms in (5, 50)]
        lines.append(
            f"| {name} | {f5:.1%} | {f50:.1%} | {sum(x.output - x.hits5 for x in scores):,} "
            f"| {sum(x.reference - x.hits5 for x in scores):,} | {sum(x.hats50 for x in scores):,} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "F1 is twice the one-to-one matches divided by kicks plus emitted beats. "
        "The deltas use percentage points (pp). Explicit modes use Normal on steady "
        "programs and Dynamic on changing programs. Auto picks its own route. "
        "An estimator that hits every kick and doubles the grid earns 66.7%. "
        "Unmatched outputs count as false positives only for the audible kick task. "
        "A continuous grid through silence can still be musically correct.",
        "",
        "The two-sided exact test flips estimator labels independently within each program "
        "under an exchangeable-pairs null. Holm adjusts the five exploratory 5 ms comparisons. "
        "The 95% ranges resample whole paired programs 20,000 times with a fixed seed. "
        "A range can exclude zero even if the exact test is inconclusive because the "
        "resampling step cannot create losses when none occurred. "
        "The small, deliberately chosen set shares one synthesizer. These are sensitivity "
        "checks on this suite and cannot establish generalization to real music. "
        "Only Refined vs Standard isolates the refinement toggle. Differences between "
        "engines combine many changes.",
        "",
        "For a transfer decision, evaluate the toggle on previously unseen songs with paired "
        "human or ANLZ reference grids. Separate kick timing, pulse subdivision, downbeats "
        "and continuity across breaks. A live radio excerpt alone cannot supply these labels.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = report(load(args.inputs)) + "\n## Inputs\n\n"
    for path in args.inputs:
        result += f"- {path.name} (SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()})\n"
    if args.output is None:
        print(result, end="")
    else:
        args.output.write_text(result, encoding="utf-8")
