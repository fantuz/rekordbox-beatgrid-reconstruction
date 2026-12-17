"""Measure both estimators and the gap between them on identical PCM."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from build import build
from programs import native_signals

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import adaptive
import detect
import focus
from phase_bars import refine_bars
from pulse_phase import refine_pulses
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


def rust_grid(probe, path, rate, mode, *, timeout=15, guard=False):
    command = [str(probe), str(path), str(rate), mode]
    if guard:
        command.append("--stop-on-rejection")
    result = subprocess.run(command,
                            capture_output=True, check=True, text=True, timeout=timeout)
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


def experiment(pcm, rate, rows):
    """Refine a copy of the generated list with no access to reference labels."""
    grid = {"beats": [dict(us=u, bar=b, bpm=t) for u, b, t in rows], "unit": rate}
    candidate, info = refine_bars(pcm, rate, grid)
    beats = [(r["us"], r["bar"], r["bpm"]) for r in candidate["beats"]]
    if [(u, t) for u, _, t in beats] != [(u, t) for u, _, t in rows]:
        raise ValueError("bar refinement changed timing or tempo")
    return dict(beats=beats, bar_phase=info)


def pulse_experiment(pcm, rate, rows):
    """Run the opt-in passes on a copy of either engine's finite grid."""
    grid = {"beats": [dict(us=u, bar=b, bpm=t) for u, b, t in rows], "unit": rate}
    candidate, info = refine_pulses(pcm, rate, grid)
    timed = [(r["us"], r["bar"], r["bpm"]) for r in candidate["beats"]]
    return dict(pulse_phase=info, **experiment(pcm, rate, timed))


def score_program(ref, rows, hats):
    value = score(ref, rows)
    if hats:
        # The shortest kick-to-hat interval here is 172 ms. The
        # 50 ms windows cannot credit a beat as both kick and hat.
        value.update(hats=len(hats), hats5=len(match(hats, rows, 5000)),
                     hats50=len(match(hats, rows, 50000)))
    return value


def check_pulse(name, engine, candidate, baseline):
    """Use programmed labels only after inference. Keep bar errors visible."""
    result = candidate["score"]
    program = name.split("-", 1)[0]
    if program in ("rb1", "rb2", "rb8", "rb7") or (program == "rb4" and engine == "py-dynamic"):
        if result["missing5"] or result["extra5"] or result["hats50"]:
            raise ValueError(f"{name} {engine}: missed a kick or counted an extra pulse")
    if program in ("rb4", "rb5", "rb6") or name in FRACTIONAL | {"step", "rest", "steady"}:
        if candidate["beats"] != baseline["beats"]:
            raise ValueError(f"{name} {engine}: pulse pass changed a control grid")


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


def short_signals():
    for name, rate, seconds, times, tempos, mode in signals():
        pcm = make_pcm(name, rate, seconds, times)
        ref = [(round(round(t * rate) * 1e6 / rate), i % 4 + 1, tempo)
               for i, (t, tempo) in enumerate(zip(times, tempos, strict=True))]
        yield name, rate, pcm, ref, mode, []


def run(probe, work, repeat, test_guard, fixtures, timeout):
    cases = {}
    for name, rate, pcm, ref, mode, hats in fixtures:
        path = work / "audio.f32"
        pcm.tofile(path)
        seconds = len(pcm) / rate
        results = {}
        suffix = "-dynamic" if mode == "dynamic" else ""
        settings = ("standard" + suffix, "refined" + suffix, "classic" + suffix, mode, "auto")
        for setting in settings:
            try:
                results["rb-" + setting] = measured(lambda: rust_grid(probe, path, rate, setting, timeout=timeout), repeat)
            except subprocess.TimeoutExpired as exc:
                stderr = exc.stderr or ""
                if isinstance(stderr, bytes):
                    stderr = stderr.decode(errors="replace")
                route = stderr.splitlines()
                print(f"::warning::{name} {setting}: exceeded {timeout} seconds, route {route}")
                results["rb-" + setting] = dict(status="timeout", path=route, beats=None)
                if not (test_guard and setting == "normal" and name.startswith("fractional-")
                        and any(line.startswith("rejected bpm=-0.05 ") and "more=true" in line for line in route)):
                    continue
                candidate = measured(lambda: rust_grid(probe, path, rate, setting, guard=True), repeat)
                if not candidate["beats"] or "model_applied" not in candidate["path"] or route != candidate["path"][:len(route)]:
                    raise ValueError("candidate did not resolve the same rejected search with a model grid")
                results["experiment-stop-on-rejection"] = candidate
        for setting in (mode, "auto"):
            results["py-" + setting] = measured(lambda: python_grid(pcm, rate, setting), repeat)
        for engine, value in results.items():
            if value["beats"] is None:
                continue
            value["score"] = score_program(ref, value["beats"], hats)
            print("first-4", name, engine, value["beats"][:4])
            print(name, engine, value["path"], value["median_ms"], value["score"], flush=True)
        # Keep both denominators, even if one implementation adds or drops beats.
        direct = {}
        for setting in settings:
            rb = results["rb-" + setting]["beats"]
            counterpart = "auto" if setting == "auto" else mode
            py = results["py-" + counterpart]["beats"]
            if rb is None:
                direct[setting] = {"status": "timeout"}
                continue
            direct[setting] = {"python": counterpart, "rb_to_py": score(rb, py), "py_to_rb": score(py, rb)}
            for direction in ("rb_to_py", "py_to_rb"):
                print(name, setting, direction, direct[setting][direction], flush=True)
        # Keep the original estimator results and both comparison directions intact.
        candidates = {}
        for key in ("py-" + mode, "py-auto"):
            candidate = experiment(pcm, rate, results[key]["beats"])
            candidate["score"] = score(ref, candidate["beats"])
            print(name, key, "bar vote", candidate["bar_phase"], candidate["score"], flush=True)
            if name in FRACTIONAL | {"step", "rest"}:
                # Match by index. A missing pickup must not silently renumber a later bar.
                rows = candidate["beats"]
                if len(rows) != len(ref) or any(abs(a[0] - b[0]) > 5000 or a[1] != b[1]
                                               for a, b in zip(ref, rows)):
                    raise ValueError(f"{name} {key}: beat time or bar differs from the programmed cycle")
            candidates[key] = candidate
        pulse_candidates = {}
        for key, value in results.items():
            if value["beats"] is None:
                continue
            trial = pulse_experiment(pcm, rate, value["beats"])
            trial["score"] = score_program(ref, trial["beats"], hats)
            print(name, key, "pulse and bar votes", trial["pulse_phase"]["segments"],
                  trial["score"], flush=True)
            if key in candidates:
                check_pulse(name, key, trial, candidates[key])
            pulse_candidates[key] = trial
        for setting, pair in direct.items():
            if "python" in pair:
                row = candidates["py-" + pair["python"]]["beats"]
                original = results["rb-" + setting]["beats"]
                pair["refined"] = {"rb_to_py": score(original, row), "py_to_rb": score(row, original)}
                combined = pulse_candidates["py-" + pair["python"]]["beats"]
                transferred = pulse_candidates["rb-" + setting]["beats"]
                pair["pulse"] = {"rb_to_py": score(original, combined), "py_to_rb": score(combined, original)}
                pair["transfer"] = {"rb_to_py": score(transferred, combined),
                                    "py_to_rb": score(combined, transferred)}
        cases[name] = dict(rate=rate, duration=seconds, reference=ref, results=results, direct=direct,
                           candidates=candidates, pulse_candidates=pulse_candidates,
                           hat_times_us=[t for (t,) in hats])
    return cases


FRACTIONAL = {"fractional-44100", "fractional-48000"}


def check_fractional_fallback(name, case):
    """The guarded Recordbox build must retain the complete standard grid."""
    if name not in FRACTIONAL:
        return
    result = case["results"]["rb-normal"]
    if (not result["beats"] or len(result["beats"]) != 32
            or result["beats"] != case["results"]["rb-standard"]["beats"]
            or not any(line.startswith("fallback=") for line in result["path"])
            or "model_applied" in result["path"]
            or result["score"]["hits5"] != 32 or result["score"]["bars_wrong"] != 0):
        raise SystemExit(f"{name} did not recover the expected standard grid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordbox", type=Path)
    parser.add_argument("--test-guard", action="store_true", help="test stopping a rejected scan after a reproduced timeout")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--suite", choices=("short", "native-0-4", "native-5-9"), default="short")
    parser.add_argument("--expect-fractional-fallback", action="store_true",
                        help="require both #223 controls to use the standard grid on the patched build")
    args = parser.parse_args()
    if args.expect_fractional_fallback and (args.test_guard or args.suite != "short"):
        parser.error("use the fractional fallback check alone with the short suite")
    os.environ.pop("PREPDECK_BEAT", None)
    os.environ.pop("PREPDECK_HP_MODE", None)
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        os.environ["PREPDECK_RB_MODELS"] = d
        binary = build(work, args.recordbox.resolve(), ROOT / "models")
        if args.suite == "short":
            fixtures = short_signals()
            timeout = 15
        else:
            indices = range(5) if args.suite == "native-0-4" else range(5, 10)
            fixtures = native_signals(args.recordbox.resolve(), work, indices)
            timeout = 60
        cases = run(binary, work, args.repeat, args.test_guard, fixtures, timeout)
        Path("grid-comparison.json").write_text(json.dumps(cases, indent=2) + "\n")
        if args.expect_fractional_fallback and not FRACTIONAL.issubset(cases):
            raise SystemExit("Both 127.4 BPM controls are required")
        for name, case in cases.items():
            if args.expect_fractional_fallback:
                check_fractional_fallback(name, case)
            for key, value in case["results"].items():
                if value["beats"] == []:
                    raise SystemExit(f"{name} {key} produced an empty grid")
                if (key in ("rb-normal", "rb-dynamic", "rb-auto") and value["beats"] is not None
                        and "model_applied" not in value["path"]):
                    if args.expect_fractional_fallback and key == "rb-normal" and name in FRACTIONAL:
                        continue
                    raise SystemExit(f"{name} {key} unexpectedly fell back, see grid-comparison.json")
        missing = [(name, key) for name, case in cases.items() for key, value in case["results"].items()
                   if value["beats"] is None]
        for name, key in missing:
            if key != "rb-normal" or "experiment-stop-on-rejection" not in cases[name]["results"]:
                raise SystemExit(f"Incomplete grid comparisons: {missing}")
            print(f"::warning::{name}: baseline timed out. Only the separate experiment completed.")
        print(f"Original Recordbox timeouts: {len(missing)}. All experiments stored separately.")
