"""Measure both estimators and the gap between them on identical PCM."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from build import build

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import adaptive
import detect
import focus
from test_focus import pulses


def signals():
    # Keep the Normal fixture byte-identical to tests/test_focus.py.
    yield "steady", 44100, 20, .25 + np.arange(40) / 2, [12000] * 40, "normal"
    for rate in (44100, 48000):
        times = .25 + np.arange(32) * 60 / 127.4
        yield f"fractional-{rate}", rate, 15.2, times, [12740] * 32, "normal"
    times = np.r_[.25 + .5 * np.arange(64), 32.25 + .6 * np.arange(53)]
    yield "step", 44100, 64, times, [12000] * 64 + [10000] * 53, "dynamic"
    # Remove a whole bar straddling the join. Only audible attacks are targets.
    yield "rest", 44100, 64, np.delete(times, np.s_[62:66]), [12000] * 62 + [10000] * 51, "dynamic"


def make_pcm(name, rate, seconds, times):
    audio = pulses(rate, times, seconds)
    if name == "steady":
        noise = np.random.default_rng(32)
        t = np.arange(round(.16 * rate)) / rate
        for sec in times[1::2]:
            i = round(sec * rate)
            audio[i:i + len(t)] += .17 * noise.normal(size=len(t)) * np.exp(-42 * t)
        audio = (np.clip(audio, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768
    return audio.astype("<f4")


def python_grid(audio, rate, mode):
    start = time.perf_counter_ns()
    choice = adaptive.choose_mode(audio, rate) if mode == "auto" else mode
    method = adaptive.dynamic if choice == "dynamic" else focus.normal
    _, grid, info = method(audio, rate, detect.detect)
    rows = [(row["us"], row["bar"], row["bpm"]) for row in grid["beats"]] if grid else []
    return rows, [choice, info.get("fallback", "")], (time.perf_counter_ns() - start) // 1000


def rust_grid(probe, path, rate, mode):
    result = subprocess.run([str(probe), str(path), str(rate), mode],
                            capture_output=True, check=True, text=True, timeout=15)
    lines = result.stdout.splitlines()
    return [tuple(map(int, row.split())) for row in lines[1:]], result.stderr.splitlines(), int(lines[0])


def match(reference, result, tol):
    """Ordered one-to-one alignment. Never credit two beats for one hit."""
    pairs = []
    i = j = 0
    while i < len(reference) and j < len(result):
        delta = result[j][0] - reference[i][0]
        if delta < -tol:
            j += 1
        elif delta > tol:
            i += 1
        else:
            pairs.append((i, j, delta))
            i += 1
            j += 1
    return pairs


def score(ref, rows):
    pairs = match(ref, rows, 50000)
    diffs = [d for _, _, d in pairs]
    hits = len(match(ref, rows, 5000))
    return dict(reference=len(ref), output=len(rows), hits5=hits, hits50=len(pairs),
                missing5=len(ref) - hits, extra5=len(rows) - hits,
                exact=sum(ref[i] == rows[j] for i, j, _ in pairs),
                bars_wrong=sum(ref[i][1] != rows[j][1] for i, j, _ in pairs),
                tempo_wrong=sum(ref[i][2] != rows[j][2] for i, j, _ in pairs),
                first_us=rows[0][0] - ref[0][0] if rows and ref else None,
                median_abs_us=statistics.median(map(abs, diffs)) if diffs else None,
                max_abs_us=max(map(abs, diffs), default=None),
                drift_us=diffs[-1] - diffs[0] if len(diffs) >= 2 else None)


def measured(fn, repeat):
    elapsed = []
    for _ in range(repeat):
        rows, route, us = fn()
        if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError("non-monotonic output")
        if elapsed and (rows != previous or route != prev_route):
            raise ValueError("non-reproducible grid")
        previous, prev_route = rows, route
        elapsed.append(us)
    return dict(beats=rows, path=route, times_us=elapsed,
                median_ms=round(statistics.median(elapsed) / 1000, 2))


def trace_timeout(probe, path, rate, mode):
    """Sample a fresh run under the debugger after a timeout on Linux."""
    if not shutil.which("gdb") or sys.platform != "linux":
        return
    command = ["gdb", "-nx", "-q", "-batch", "-ex", "set auto-load off",
               "-ex", "set debuginfod enabled off", "-ex", "run", "-ex", "bt 14",
               "--args", str(probe), str(path), str(rate), mode]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True) as child:
        try:
            output, _ = child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGINT)
            try:
                output, _ = child.communicate(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                output, _ = child.communicate()
        print(output[-3500:])


def run(probe, work, repeat):
    cases = {}
    for name, rate, seconds, times, tempos, mode in signals():
        pcm = make_pcm(name, rate, seconds, times)
        path = work / "audio.f32"
        pcm.tofile(path)
        ref = [(round(round(t * rate) * 1e6 / rate), i % 4 + 1, tempo)
               for i, (t, tempo) in enumerate(zip(times, tempos, strict=True))]
        results = {}
        suffix = "-dynamic" if mode == "dynamic" else ""
        for setting in ("standard" + suffix, "refined" + suffix, "classic" + suffix, mode, "auto"):
            try:
                results["rb-" + setting] = measured(lambda: rust_grid(probe, path, rate, setting), repeat)
            except subprocess.TimeoutExpired as exc:
                route = (exc.stderr or b"").decode(errors="replace").splitlines()
                print(f"::warning::{name} {setting}: exceeded 15 seconds, route {route}")
                results["rb-" + setting] = dict(status="timeout", path=route, beats=None)
                trace_timeout(probe, path, rate, setting)
        for setting in (mode, "auto"):
            results["py-" + setting] = measured(lambda: python_grid(pcm, rate, setting), repeat)
        for engine, value in results.items():
            if value["beats"] is None:
                continue
            value["score"] = score(ref, value["beats"])
            print("first-4", name, engine, value["beats"][:4])
            print(name, engine, value["path"], value["median_ms"], value["score"], flush=True)
        # Keep both denominators, even if one implementation adds or drops beats.
        direct = {}
        for setting in (mode, "auto"):
            rb = results["rb-" + setting]["beats"]
            py = results["py-" + setting]["beats"]
            if rb is None:
                direct[setting] = {"status": "timeout"}
                continue
            direct[setting] = {"rb_to_py": score(rb, py), "py_to_rb": score(py, rb)}
            print(name, setting, "rb_to_py", direct[setting]["rb_to_py"], flush=True)
        cases[name] = dict(rate=rate, duration=seconds, reference=ref, results=results, direct=direct)
    if not all(any("model_applied" in case["results"]["rb-" + mode]["path"]
                   for case in cases.values() if "rb-" + mode in case["results"])
               for mode in ("normal", "dynamic")):
        print("WARNING: an explicit model mode always fell back. Inspect the recorded routes.")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordbox", type=Path)
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    os.environ.pop("PREPDECK_BEAT", None)
    os.environ.pop("PREPDECK_HP_MODE", None)
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        os.environ["PREPDECK_RB_MODELS"] = d
        binary = build(work, args.recordbox.resolve(), ROOT / "models")
        cases = run(binary, work, args.repeat)
        Path("grid-comparison.json").write_text(json.dumps(cases, indent=2) + "\n")
        missing = [(name, key) for name, case in cases.items() for key, value in case["results"].items()
                   if value["beats"] is None]
        if missing:
            raise SystemExit(f"Incomplete grid comparisons: {missing}")
