"""Optional Groove drum performance check. See GROOVE.md before interpreting the results."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile

from groove import SECONDS, signals


def references(meta):
    """MIDI quarter positions and performed near-beat kicks are distinct references."""
    period = meta["period_us"]
    # Exclude incomplete first/last intervals. Avoid scoring syncopated kicks
    # against a metrical grid. Keep at most one kick within 50 ms per quarter.
    clocks = list(range(period, SECONDS * 1_000_000 - period // 2, period))
    kicks = []
    for tick in clocks:
        near = min(meta["kicks_us"], key=lambda t: abs(t - tick))
        if abs(near - tick) <= 50000:
            kicks.append(near)
    return clocks, kicks


def pairs(points, targets):
    """One-to-one chronological matches with a 50 ms tolerance."""
    i = 0
    for t in targets:
        while i < len(points) and points[i] < t - 50000:
            i += 1
        if i < len(points) and points[i] <= t + 50000:
            yield i, t
            i += 1


def summary(residuals):
    return dict(hits50=sum(abs(x) <= 50000 for x in residuals),
                hits5=sum(abs(x) <= 5000 for x in residuals),
                median_us=median(residuals) if residuals else None,
                median_abs_us=median(map(abs, residuals)) if residuals else None)


def metrics(rows, clocks, kicks):
    points = [b[0] for b in rows]
    midpoints = [(a + b) / 2 for a, b in zip(points, points[1:])]

    def score(times, targets):
        errors = [times[i] - t for i, t in pairs(times, targets)]
        return dict(targets=len(targets), **summary(errors))

    return dict(n=len(rows), clock=score(points, clocks), kicks=score(points, kicks),
                midpoint_clock=score(midpoints, clocks), midpoint_kicks=score(midpoints, kicks))


def compile_attack(recordbox, work):
    src = recordbox / "app/src/analysis"
    # Read the real search radius from the parent without copying unrelated application code.
    radius = re.search(r"^const SEARCH_SECONDS: f64 = [0-9.]+;$",
                       (src / "precision.rs").read_text(encoding="utf-8"), re.MULTILINE)
    if not radius:
        raise ValueError("Review Recordbox SEARCH_SECONDS before rerunning")
    (work / "search.rs").write_text(radius.group() + "\n", encoding="utf-8")
    shutil.copyfile(src / "precision/attack.rs", work / "attack.rs")
    shutil.copyfile(Path(__file__).with_name("groove_attack.rs"), work / "main.rs")
    code = (work / "attack.rs").read_text(encoding="utf-8")
    exe = work / ("timing.exe" if os.name == "nt" else "timing")
    subprocess.run(["rustc", "--edition=2021", "-O", work / "main.rs", "-o", exe], check=True)
    return exe, dict(attack_sha256=hashlib.sha256(code.encode()).hexdigest(),
                     search_constant=radius.group())


def timing_probe(exe, times, kicks, rate, pcm):
    """Run the B timing estimator on known near-kick Auto markers, without invoking a UI."""
    out = subprocess.run([str(exe), str(rate), *map(str, times)], check=True,
                         input=pcm.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=15)
    estimates = out.stdout.decode().splitlines()
    if len(estimates) != len(times):
        raise ValueError("Incomplete timing probe output")
    events = []
    # Freeze the marker-to-kick association before estimating. A moved marker
    # that leaves the tolerance still contributes to the error distribution.
    for i, t in pairs(times, kicks):
        accepted = estimates[i] != "skip"
        after = float(estimates[i]) if accepted else times[i]
        events.append(dict(index=i, accepted=accepted, before_us=times[i] - t, after_us=after - t))
    return events


def compare_errors(events):
    before = [x["before_us"] for x in events]
    after = [x["after_us"] for x in events]
    return dict(paired=len(events), accepted=sum(x["accepted"] for x in events),
                before=summary(before), after=summary(after),
                improved=sum(abs(a) < abs(b) for a, b in zip(after, before)),
                worsened=sum(abs(a) > abs(b) for a, b in zip(after, before)),
                lost5=sum(abs(b) <= 5000 < abs(a) for a, b in zip(after, before)))


def measure(args, work):
    here = Path(__file__).resolve().parent
    recordbox = args.recordbox.resolve()
    exe, provenance = compile_attack(recordbox, work)
    if args.replay:
        baseline = json.loads(args.replay.read_text(encoding="utf-8"))["tracks"]
        provenance["replay_sha256"] = hashlib.sha256(args.replay.read_bytes()).hexdigest()
    else:
        from compare import build, python_grid, rust_grid
        os.environ.pop("PREPDECK_BEAT", None)
        os.environ.pop("PREPDECK_HP_MODE", None)
        os.environ["PREPDECK_RB_MODELS"] = str(work)
        probe = build(work, recordbox, here.parents[1] / "models")
    report = {}
    for name, rate, data, meta in signals(args.cache, args.download, holdout=args.holdout):
        clocks, kicks = references(meta)
        if args.replay:
            saved = baseline[name]
            if (saved["performance"], saved["split"], saved["bpm"]) != (meta["id"], meta["split"], meta["bpm"]):
                raise ValueError(f"{name} replay metadata differs")
        else:
            audio = work / "audio.f32"
            data.astype("<f4", copy=False).tofile(audio)
        grids = {}
        for key in ["rb-auto", "rb-dynamic", "rb-classic-dynamic", "py-auto", "py-dynamic"]:
            prefix, mode = key.split("-", 1)
            if args.replay:
                row = saved["results"][key]
                rows, route = row["beats"], row["route"]
            elif prefix == "rb":
                rows, route, _ = rust_grid(probe, audio, rate, mode)
            else:
                rows, route, _ = python_grid(data, rate, mode)
            if not rows or any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
                raise ValueError(f"{name} {key} produced an empty or unordered grid")
            grids[key] = dict(route=route, beats=rows, **metrics(rows, clocks, kicks))
        times = [b[0] for b in grids["rb-auto"]["beats"]]
        events = timing_probe(exe, times, kicks, rate, data)
        report[name] = dict(performance=meta["id"], split=meta["split"], bpm=meta["bpm"],
                            results=grids, simulated=compare_errors(events), events=events)
    totals = {}
    for group in ("all", "test", "train"):
        clips = [r for r in report.values() if group == "all" or r["split"] == group]
        if not clips:
            continue
        totals[group] = compare_errors([x for r in clips for x in r["events"]])
        print(group, "simulated timing on Auto positions", totals[group])
    return dict(source="Groove MIDI Dataset v1.0.0, Google LLC, https://magenta.withgoogle.com/datasets/groove",
                license="https://creativecommons.org/licenses/by/4.0/",
                changes="First 20 seconds in mono, interior MIDI clock positions and aligned kick events",
                cohort="holdout" if args.holdout else "development",
                provenance=provenance, simulated=totals, tracks=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordbox", type=Path, help="Recordbox source checkout")
    parser.add_argument("--cache", required=True, type=Path, help="local directory outside the repository")
    parser.add_argument("--download", action="store_true", help="allow fetching the selected CC BY test inputs")
    parser.add_argument("--holdout", action="store_true", help="use five independent test performances")
    parser.add_argument("--replay", type=Path, help="reuse detector output from a previous run")
    parser.add_argument("--out", type=Path, default=Path("groove-results.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        result = measure(args, Path(d))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
