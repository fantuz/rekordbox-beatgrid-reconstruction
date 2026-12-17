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


def programs(recordbox, work, full):
    from compare import short_signals
    from programs import native_signals

    for name, rate, pcm, ref, mode, _ in short_signals():
        if full or name in SMALL:
            yield name, rate, pcm, ref, mode
    indices = range(10) if full else [1]
    for name, rate, pcm, ref, mode, _ in native_signals(recordbox, work, indices):
        yield name, rate, pcm, ref, mode
    if full:
        from grid_transfer.controls import fixtures

        for name, rate, pcm, ref in fixtures():
            yield name.replace(" ", "-"), rate, pcm, ref, "auto"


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


def compare_pair(args, work, cases):
    from classic_review import review_grid, times
    from compare import rust_grid, score

    sources = {"baseline": args.baseline, "current": ROOT if args.project == "beatgrid" else args.recordbox}
    if sources["baseline"] == sources["current"]:
        raise ValueError("the release and current checkout must be separate")
    probes = rust_probes(sources, work) if args.project == "recordbox" else {}
    audio = work / "input.f32"
    for index, (name, rate, pcm, ref, mode) in enumerate(programs(args.recordbox, work, args.full)):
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
        for side in SIDES:
            data = pair[side]
            data["score"] = score(ref, data["beats"])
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
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    args.baseline, args.recordbox = args.baseline.resolve(), args.recordbox.resolve()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    for name in ("PREPDECK_BEAT", "PREPDECK_HP_MODE"):
        os.environ.pop(name, None)
    report = dict(project=args.project, tag=args.tag, mode="auto", full=args.full,
                  repeat=args.repeat, status="incomplete", cases={})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            compare_pair(args, Path(tmp), report["cases"])
        changed = [k for k, pair in report["cases"].items() if not pair["identical"]]
        report["status"] = "changed" if changed else "identical"
        if changed:
            raise SystemExit(f"Changed Auto grids against {args.tag}: {', '.join(changed)}")
        print(f"All {len(report['cases'])} Auto grids match {args.tag}.")
    finally:
        Path("release-gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
