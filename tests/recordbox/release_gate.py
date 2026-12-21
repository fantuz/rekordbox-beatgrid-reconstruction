"""Compare Auto grids from one pinned release and the current source on identical PCM."""
import argparse
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SIDES = ("baseline", "current")
SMALL = ("steady", "fractional-44100", "step", "rb1-120-126")
# Programmed kick and hi-hat counts. The historical grids start one
# extrapolated marker before the first hat on these five inputs.
KICK_RECOVERY = {
    "rb1-120-126": (372, 371),
    "rb2-118-132-ramp": (416, 416),
    "quiet-hats": (71, 70),
    "loud-hats": (71, 70),
    "gradual": (66, 66),
}


# Reference beats, historical markers, matches within 50 ms and the
# subset in uninterrupted runs of early hits. Keep transition rows exact.
ONSET_RECOVERY = {
    "steady": (40, 40, 40, 40),
    "fractional-44100": (32, 32, 32, 32),
    "fractional-48000": (32, 32, 32, 32),
    "step": (117, 117, 117, 116),
    "rest": (113, 119, 111, 110),
}


def check_onsets(name, pair):
    """Validate individual hits. An aggregate gain could hide a lost beat."""
    from compare import match

    ref = pair["reference"]
    old, new = pair["baseline"], pair["current"]
    before, after = old["beats"], new["beats"]
    pairs = match(ref, before, 50_000)
    runs = []
    for i, j, delta in pairs:
        if -20_000 <= delta <= -6_000:
            # A missing kick or an extra marker breaks a consecutive run.
            if not runs or runs[-1][-1] != (i - 1, j - 1):
                runs.append([])
            runs[-1].append((i, j))
    targets = {j: i for run in runs if len(run) >= 12 for i, j in run}
    counts = (len(ref), len(before), len(pairs), len(targets))
    if counts != ONSET_RECOVERY[name] or any(abs(d) <= 5000 for _, _, d in pairs):
        raise ValueError(f"{name} historical onset offsets were not reproduced")
    if old["route"] != new["route"] or "model_applied" not in new["route"]:
        raise ValueError(f"{name} changed Auto model path")
    if len(after) != len(before):
        raise ValueError(f"{name} changed marker count")
    for j, (a, b) in enumerate(zip(before, after, strict=True)):
        if a[1:] != b[1:]:
            raise ValueError(f"{name} changed bar number or tempo at marker {j}")
        if j in targets:
            if abs(b[0] - ref[targets[j]][0]) > 5000:
                raise ValueError(f"{name} marker {j} missed its onset by more than 5 ms")
        elif b != a:
            raise ValueError(f"{name} changed protected marker {j}")
    if [(i, j) for i, j, _ in match(ref, after, 50_000)] != [(i, j) for i, j, _ in pairs]:
        raise ValueError(f"{name} changed the 50 ms alignment")


def programs(recordbox, work, full):
    from compare import short_signals
    from programs import native_signals

    for item in short_signals():
        if full or item[0] in SMALL:
            yield item
    yield from native_signals(recordbox, work, range(10) if full else [1])
    if full:
        from grid_transfer.controls import fixtures_with_hats

        for name, rate, pcm, ref, hats in fixtures_with_hats():
            yield name.replace(" ", "-"), rate, pcm, ref, "auto", hats


def python_auto(source, path, rate):
    adapter = Path(__file__).with_name("release_detect.py")
    raw = subprocess.check_output([sys.executable, "-B", adapter, source, path, str(rate)],
                                  text=True, timeout=120)
    item = json.loads(raw)
    return [tuple(row) for row in item["beats"]], item["route"], item["us"]


def rust_probes(sources, work):
    from build import build

    # Share dependencies. Keep each compiled probe and its weights separate,
    # even when Cargo reuses the same package name for both revisions.
    target = work / "target"
    os.environ["CARGO_TARGET_DIR"] = str(target)
    probes = {}
    for side, source in sources.items():
        folder = work / side
        folder.mkdir()
        build(folder, source, ROOT / "models")
        name = "grid-probe.exe" if os.name == "nt" else "grid-probe"
        probes[side] = shutil.copy2(target / "release" / name, folder / name)
    return probes


def measure_pair(run, repeat, index):
    """Alternate order and check exact reproducibility before comparing builds."""
    data = {}
    for trial in range(repeat):
        for side in SIDES if (index + trial) % 2 == 0 else reversed(SIDES):
            beats, route, us = run(side)
            if not beats or any(a[0] >= b[0] for a, b in zip(beats, beats[1:])):
                raise ValueError(f"{side} produced an empty or unordered grid")
            record = data.setdefault(side, dict(beats=beats, route=route, times_us=[]))
            if record["beats"] != beats or record["route"] != route:
                raise ValueError(f"{side} produced different Auto grids between repeats")
            record["times_us"].append(us)
    for record in data.values():
        record["median_ms"] = statistics.median(record["times_us"]) / 1000
    first = next((dict(index=i, baseline=a, current=b) for i, (a, b) in enumerate(
        zip_longest(data["baseline"]["beats"], data["current"]["beats"])) if a != b), None)
    return dict(**data, identical=first is None, first_difference=first)


def check_grids(cases, require_kick_recovery, require_onset_recovery=False):
    """Default to exact equality. An opted-in comparison must prove every repair."""
    changed = {name for name, pair in cases.items() if not pair["identical"]}
    expected = set(KICK_RECOVERY) if require_kick_recovery else set()
    if require_onset_recovery:
        if not require_kick_recovery:
            raise ValueError("Onset recovery requires kick recovery")
        expected.update(ONSET_RECOVERY)
    if changed != expected:
        raise ValueError(f"Unexpected changes: {sorted(changed - expected)}, "
                         f"missing recoveries: {sorted(expected - changed)}")
    if not require_kick_recovery:
        return "identical"
    for name, (kicks, hats) in KICK_RECOVERY.items():
        old = cases[name]["baseline"]
        new = cases[name]["current"]
        before, after = old["score"], new["score"]
        if (before["reference"] != kicks or before.get("hats") != hats
                or before["output"] != hats + 1 or before["hits50"] or before["hats50"] != hats):
            raise ValueError(f"{name} historical hi-hat lock was not reproduced")
        if (after["output"] != kicks or after["hits5"] != kicks
                or after["hits50"] != kicks or after["hats50"]):
            raise ValueError(f"{name} requires one marker within 5 ms of every kick and no hats")
        if new["route"] != old["route"] or "model_applied" not in new["route"]:
            raise ValueError(f"{name} changed Auto model path")
        if any(a[1:] != b[1:] for a, b in zip(old["beats"][:kicks], new["beats"], strict=True)):
            raise ValueError(f"{name} changed bar numbers or tempos")
    if require_onset_recovery:
        for name in ONSET_RECOVERY:
            check_onsets(name, cases[name])
        return "kick-and-onset-recovery"
    return "kick-recovery"


def compare_pair(args, work, cases):
    from classic_review import review_grid, times
    from compare import rust_grid, score, score_program

    sources = {"baseline": args.baseline, "current": ROOT if args.project == "beatgrid" else args.recordbox}
    if sources["baseline"] == sources["current"]:
        raise ValueError("the release and current checkout must be separate")
    probes = rust_probes(sources, work) if args.project == "recordbox" else {}
    audio = work / "input.f32"
    for index, (name, rate, pcm, ref, mode, hats) in enumerate(programs(args.recordbox, work, args.full)):
        if name in cases:
            raise ValueError(f"duplicate fixture {name}")
        pcm = pcm.astype("<f4", copy=False)
        pcm.tofile(audio)

        def run(side):
            if not probes:
                return python_auto(sources[side], audio, rate)
            os.environ["PREPDECK_RB_MODELS"] = str(probes[side].parent)
            return rust_grid(probes[side], audio, rate, "auto", timeout=120)

        print(name, flush=True)
        pair = measure_pair(run, args.repeat, index)
        pair.update(rate=rate, pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
        if args.require_onset_recovery and name in ONSET_RECOVERY:
            pair["reference"] = ref
        for side in SIDES:
            data = pair[side]
            data["score"] = score_program(ref, data["beats"], hats)
            print(side, data["median_ms"], "ms", data["score"], flush=True)
        if not pair["identical"]:
            print("First changed beat", pair["first_difference"], flush=True)
        if probes:
            # The independent estimator is advisory. Its time stays out of
            # the paired Auto measurements, and its output never replaces A.
            setting = "classic-dynamic" if mode == "dynamic" else "classic"
            os.environ["PREPDECK_RB_MODELS"] = str(probes["current"].parent)
            classic, route, us = rust_grid(probes["current"], audio, rate, setting, timeout=120)
            if not classic:
                raise ValueError(f"{name} empty Classic control")
            review = review_grid(pair["current"]["beats"], times(classic), times(ref))
            pair["classic"] = dict(mode=setting, beats=classic, route=route, us=us,
                                   score=score(ref, classic), review=review)
        cases[name] = pair
    if len(cases) != (22 if args.full else len(SMALL)) or not set(SMALL).issubset(cases):
        raise ValueError("incomplete fixture set")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=("beatgrid", "recordbox"), required=True)
    parser.add_argument("--tag", required=True, help="release name for the report")
    parser.add_argument("--baseline", type=Path, required=True, help="checkout at that release")
    parser.add_argument("--recordbox", type=Path, required=True, help="current pinned Recordbox checkout")
    parser.add_argument("--full", action="store_true", help="all 22 programs instead of four")
    parser.add_argument("--require-kick-recovery", action="store_true",
                        help="require all five Recordbox kick recoveries on the full comparison")
    parser.add_argument("--require-onset-recovery", action="store_true",
                        help="also require measured onset corrections on the five short programs")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if args.require_onset_recovery and not args.require_kick_recovery:
        parser.error("--require-onset-recovery requires --require-kick-recovery")
    if args.require_kick_recovery:
        if args.project != "recordbox":
            parser.error("--require-kick-recovery is only for Recordbox Auto")
        args.full = True
    args.baseline, args.recordbox = args.baseline.resolve(), args.recordbox.resolve()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    for name in ("PREPDECK_BEAT", "PREPDECK_HP_MODE"):
        os.environ.pop(name, None)
    report = dict(project=args.project, tag=args.tag, mode="auto", full=args.full,
                  repeat=args.repeat, require_kick_recovery=args.require_kick_recovery,
                  require_onset_recovery=args.require_onset_recovery, status="incomplete", cases={})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            compare_pair(args, Path(tmp), report["cases"])
        report["status"] = "changed"
        report["status"] = check_grids(report["cases"], args.require_kick_recovery,
                                       args.require_onset_recovery)
        print(f"Compared {len(report['cases'])} Auto grids against {args.tag}: {report['status']}.")
    finally:
        Path("release-gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
