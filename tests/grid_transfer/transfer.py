"""Offline comparisons of pulse selection and local timing. No library writes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from controls import fixtures
from selection import bass, peaks, select

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recordbox"))
import compare
from programs import native_signals


def refine(exe, raw, rate, grid):
    lines = "".join(f"{t} {b} {v}\n" for t, b, v in grid)
    proc = subprocess.run([exe, raw, str(rate)], text=True, input=lines,
                          capture_output=True, check=True, timeout=20)
    rows = [tuple(map(int, line.split())) for line in proc.stdout.splitlines()]
    if (len(grid) != len(rows)
            or any(tuple(a[1:]) != b[1:] or abs(a[0] - b[0]) > 50000 for a, b in zip(grid, rows))
            or any(a[0] >= b[0] for a, b in zip(rows, rows[1:]))):
        raise ValueError("local update violated time, count or metadata constraints")
    return rows


def infer(pcm, rate, raw, exe, candidates):
    if not all(candidates.values()):
        raise ValueError("empty input grid")
    options = {k: candidates[k] for k in ("python", "classic", "refined")}
    best, support = select(peaks(*bass(pcm, rate)), options, "python")
    grids = dict(candidates, selected=options[best], combined=refine(exe, raw, rate, options[best]))
    if "model" in candidates:
        grids["model_refined"] = refine(exe, raw, rate, candidates["model"])
    return best, support, grids


def evaluate(recordbox, work, artifacts):
    exe = work / ("transient.exe" if os.name == "nt" else "transient")
    subprocess.run(["rustc", "--edition=2021", "-O", HERE / "transient.rs", "-o", exe], check=True)
    raw = work / "input.f32"
    cases = {}
    if artifacts:
        for path in artifacts:
            part = json.loads(path.read_text(encoding="utf-8"))
            if cases.keys() & part.keys():
                raise ValueError("duplicate case in artifacts")
            cases.update(part)
        if len(cases) != 10:
            raise ValueError("pass the two native job JSON files")
        signals = native_signals(recordbox, work, range(10))
    else:
        os.environ["PREPDECK_RB_MODELS"] = str(work)
        probe = compare.build(work, recordbox, compare.ROOT / "models")
        signals = ((n, r, x, ref, "auto", []) for n, r, x, ref in fixtures())

    report = {}
    for name, rate, pcm, reference, mode, hats in signals:
        pcm.tofile(raw)
        if artifacts:
            case = cases[name]
            if (case["rate"] != rate or case["duration"] != len(pcm) / rate
                    or case["reference"] != list(map(list, reference))
                    or case["hat_times_us"] != [h[0] for h in hats]):
                raise ValueError(f"{name} does not match the local generator")
            items = case["results"]
            model = items["rb-" + mode]
            if "model_applied" not in model["path"]:
                raise ValueError(f"{name} needs an explicit model grid")
            route = items["py-" + mode]["path"]
            suffix = "-dynamic" if mode == "dynamic" else ""
            candidates = dict(python=items["py-" + mode]["beats"], model=model["beats"],
                              refined=items["rb-refined" + suffix]["beats"],
                              classic=items["rb-classic" + suffix]["beats"])
        else:
            py, route, _ = compare.python_grid(pcm, rate, "auto")
            suffix = "-dynamic" if route[0] == "dynamic" else ""
            candidates = {"python": py}
            for label in ("classic", "refined"):
                candidates[label] = compare.rust_grid(probe, raw, rate, label + suffix, timeout=30)[0]
        best, support, grids = infer(pcm, rate, raw, exe, candidates)
        scores = {k: compare.score(reference, rows) for k, rows in grids.items()}
        if hats:
            for key, rows in grids.items():
                scores[key]["hats50"] = len(compare.match(hats, rows, 50000))
        report[name] = dict(rate=rate, pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                            route=route, chosen=best, support=support, scores=scores)
        print(name, best, {k: (v["hits5"], v["output"]) for k, v in scores.items()}, flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recordbox", type=Path)
    cli.add_argument("--native", nargs=2, type=Path, help="replay both native comparison JSONs")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    for key in ("PREPDECK_BEAT", "PREPDECK_HP_MODE"):
        os.environ.pop(key, None)
    with tempfile.TemporaryDirectory() as directory:
        result = evaluate(args.recordbox.resolve(), Path(directory), args.native)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
