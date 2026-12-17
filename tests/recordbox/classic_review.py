"""Compare two local phases against the separately measured Recordbox Classic grid.

Use the JSON produced by tests/recordbox/compare.py. Report evidence only.
No inference function receives the reference kicks, audio, labels or prior scores.
"""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
from statistics import median


TOL_US = 50_000
MODES = {"rb-normal", "rb-dynamic", "rb-auto", "py-normal", "py-dynamic", "py-auto"}


def times(rows):
    markers = [row[0] for row in rows]
    if (any(type(t) is not int or t < 0 for t in markers)
            or any(t >= u for t, u in zip(markers, markers[1:]))):
        raise ValueError("expected increasing integer microsecond positions")
    return markers


def nearby(markers, t):
    start = bisect_left(markers, t - TOL_US)
    return start < len(markers) and markers[start] <= t + TOL_US


def verdicts(markers, classic):
    """Compare a marker and its exact local midpoint. Never extrapolate at EOF."""
    for t, u in zip(markers, markers[1:]):
        period = u - t
        mid = (t + u) / 2
        j = bisect_left(classic, mid)
        # Local spacing matters at a tempo change. Ignore isolated long
        # intervals in the comparison clock by taking a median over neighbours.
        region = classic[max(0, j - 4):j + 4]
        if (len(region) < 4 or mid < classic[0] - period or mid > classic[-1] + period):
            yield "uncovered"
            continue
        clock = median(b - a for a, b in zip(region, region[1:]))
        ratio = period / clock
        # Check both octave directions before applying absolute tempo limits.
        if 0.4375 <= ratio <= 0.5625 or 1.75 <= ratio <= 2.25:
            yield "octave"
        elif not 250_000 <= period <= 1_100_000 or not 250_000 <= clock <= 1_100_000:
            yield "gap"
        elif not 0.875 <= ratio <= 1.125:
            yield "tempo"
        else:
            a, b = nearby(classic, t), nearby(classic, mid)
            yield ("both" if a else "B") if b else ("A" if a else "neither")


def review_grid(rows, classic, reference=None):
    if not rows:
        return {"status": "missing_grid"}
    markers = times(rows)
    decisions = list(verdicts(markers, classic))
    counts = Counter(decisions)
    result = dict(intervals=len(decisions), **{k: counts[k] for k in
                  ("A", "B", "neither", "both", "octave", "gap", "tempo", "uncovered")})
    # These are descriptive runs of consecutive agreements. Never count a
    # skipped interval as supporting a phase or bridge it across a rest.
    for key in ("A", "B"):
        run = longest = 0
        for vote in decisions:
            run = run + 1 if vote == key else 0
            longest = max(longest, run)
        result["longest_" + key] = longest
    if reference is not None:
        # Score only after all votes are fixed. A Classic pulse can also
        # continue through silence, or align to the wrong subdivision.
        audit = Counter()
        for vote, t, u in zip(decisions, markers, markers[1:]):
            if vote in ("A", "B"):
                a, b = nearby(reference, t), nearby(reference, (t + u) / 2)
                hit, other = (a, b) if vote == "A" else (b, a)
                audit[vote + ("_hit" if hit else "_other" if other else "_neither")] += 1
        result["reference"] = {v + end: audit[v + end] for v in ("A", "B")
                               for end in ("_hit", "_other", "_neither")}
    return result


def review_case(case):
    results = case["results"]
    names = results.keys() & {"rb-classic", "rb-classic-dynamic"}
    if len(names) != 1:
        raise ValueError("expected exactly one Classic mode per fixture")
    name = names.pop()
    rows = results[name]["beats"]
    if not rows:
        return {"classic": name, "status": "missing_classic"}
    classic = times(rows)
    reference = times(case["reference"]) if "reference" in case else None
    review = {"classic": name}
    for group in ("results", "pulse_candidates"):
        if group in case:
            review[group] = {key: review_grid(entry["beats"], classic, reference)
                             for key, entry in case[group].items() if key in MODES}
    if "score" in results[name]:
        # Preserve the existing one-to-one timing and bar audit separately.
        score = results[name]["score"]
        review["classic_score"] = {k: score[k] for k in
                                   ("reference", "output", "hits5", "hits50", "bars_wrong")}
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text(encoding="utf-8"))
    print(json.dumps({key: review_case(case) for key, case in data.items()}, indent=2))


if __name__ == "__main__":
    main()
