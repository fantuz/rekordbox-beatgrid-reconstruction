"""Exactness gate for the reconstructed rekordbox beat-grid writer.

For every reference track (audio + rekordbox ANLZ), this script:

1. generates a grid from the audio only,
2. compares bar, BPM*100 and the timing precision available in the ANLZ pair,
3. requires microsecond evidence unless --allow-millisecond was requested.

The reference PQTZ/PQT2 values are used only as expected output; they are never
passed to the generator.

Usage:
  python tests/verify_exact.py
  python tests/verify_exact.py --only hutchula
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anlz import read_grid  # noqa: E402
import detect  # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference"


def recording(folder):
    candidates = [p for p in folder.iterdir() if p.is_file() and p.stem == "audio"
                  and p.suffix.lower() in {".m4a", ".mp3", ".wav", ".aiff", ".aif", ".flac"}]
    if len(candidates) > 1:
        raise ValueError(f"{folder.name}: multiple audio sources")
    return candidates[0] if candidates else folder / "audio.m4a"


def generated_grid(folder, model, chunk_seconds, unit=None, mode="legacy",
                   timeline="decoder", report=None, *, bar_phase=False, pulse_phase=False):
    result = detect.analyze_file(recording(folder), model, chunk_seconds,
                                 mode=mode, grid_unit=unit, timebase=timeline,
                                 bar_phase=bar_phase, pulse_phase=pulse_phase)
    if report is not None:
        report.update(analysis=result["analysis"], model=result["model"],
                      grid_unit=result.get("grid", {}).get("unit", unit))
    grid = result.get("grid")
    if grid is None:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    bars = np.array([b["bar"] for b in grid["beats"]], dtype=np.int64)
    bpms = np.array([b["bpm"] for b in grid["beats"]], dtype=np.int64)
    us = np.array([b["us"] for b in grid["beats"]], dtype=np.int64)
    return bars, bpms, us


def compare(name: str, folder: Path, model: str, chunk_seconds: float,
            allow_millisecond: bool = False, *, grid_unit: int | None = None, mode: str = "legacy",
            timeline: str = "decoder", report: dict | None = None,
            bar_phase: bool = False, pulse_phase: bool = False) -> bool:
    ref = read_grid(folder / "ANLZ.DAT", folder / "ANLZ.EXT")
    if report is not None:
        report.update(track=name, expected_count=len(ref.time_us), resolution_us=ref.resolution_us,
                      header_shift_ms=ref.header_shift_ms, preroll=ref.has_preroll,
                      bar_origin_beat=ref.bar_origin_beat,
                      mirror=ref.mirror_state, revision=ref.revision, grid_unit=grid_unit, mode=mode)
    if not len(ref.time_us):
        print(f"{name}: empty reference grid, no beat timing to verify")
        return False
    bars, bpms, actual_us = generated_grid(folder, model, chunk_seconds, grid_unit, mode, timeline,
                                           report, bar_phase=bar_phase, pulse_phase=pulse_phase)
    resolution = ref.resolution_us
    unit = "us" if resolution == 1 else "ms"
    print(f"\n{name}: expected {len(ref.time_us)} beats, generated {len(actual_us)}"
          f" (reference precision: {unit})")
    ok = len(ref.time_us) == len(actual_us)
    if not ok:
        print(f"  COUNT MISMATCH: expected {len(ref.time_us)}, got {len(actual_us)}")
    n = min(len(ref.time_us), len(actual_us))
    expected = ref.time_us[:n] // resolution
    actual = actual_us[:n] // resolution
    mismatches = np.flatnonzero((ref.bars[:n] != bars[:n]) | (ref.bpm100[:n] != bpms[:n])
                                | (expected != actual))
    if report is not None:
        delta = (actual - expected) * resolution
        report.update(generated_count=len(actual_us), compared=n,
                      unmatched_count=abs(len(ref.time_us) - len(actual_us)),
                      timing_mismatches=int(np.count_nonzero(delta)),
                      bar_mismatches=int(np.count_nonzero(ref.bars[:n] != bars[:n])),
                      tempo_mismatches=int(np.count_nonzero(ref.bpm100[:n] != bpms[:n])),
                      first_mismatch=int(mismatches[0]) if len(mismatches) else (n if not ok else None),
                      first_delta_us=int(delta[0]) if n else None,
                      last_delta_us=int(delta[-1]) if n else None,
                      max_abs_delta_us=int(np.abs(delta).max()) if n else None)
        # PQTZ records carry whole milliseconds before any playback edit.
        # Quantize each timestamp separately so a 1 us boundary crossing counts.
        raw_delta_ms = actual_us[:n] // 1000 - ref.raw_time_us[:n] // 1000
        raw_errors = int(np.count_nonzero(raw_delta_ms))
        report.update(raw_pqtz_timing_mismatches=raw_errors,
                      raw_pqtz_first_delta_ms=int(raw_delta_ms[0]) if n else None,
                      raw_pqtz_last_delta_ms=int(raw_delta_ms[-1]) if n else None,
                      raw_pqtz_max_abs_delta_ms=int(np.abs(raw_delta_ms).max()) if n else None,
                      raw_pqtz_grid_match=(report["unmatched_count"] == 0 and raw_errors == 0
                                           and report["bar_mismatches"] == report["tempo_mismatches"] == 0))
    if len(mismatches):
        print(f"  MISMATCHES: {len(mismatches)}/{n}")
        for i in mismatches[:10]:
            fields = []
            if ref.bars[i] != bars[i]:
                fields.append(f"bar {ref.bars[i]} != {bars[i]}")
            if ref.bpm100[i] != bpms[i]:
                fields.append(f"bpm {ref.bpm100[i]} != {bpms[i]}")
            if expected[i] != actual[i]:
                fields.append(f"{unit} {expected[i]} != {actual[i]} (delta {actual[i]-expected[i]:+d})")
            print(f"    beat {i}: " + ", ".join(fields))
        if len(mismatches) > 10:
            print(f"    ... {len(mismatches)-10} more")
        ok = False
    if resolution == 1000:
        if ok:
            print("  MATCH at stored millisecond precision")
        if not allow_millisecond:
            print("  Microsecond evidence unavailable. Use --allow-millisecond for a millisecond check.")
            return False
    elif ok:
        print("  EXACT MATCH")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, choices=("model7", "model8"))
    parser.add_argument("--chunk-seconds", type=float, default=60.0)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--allow-millisecond", action="store_true",
                        help="accept a match at millisecond precision when the EXT has no fractions")
    parser.add_argument("--grid-unit", choices=detect.writer.GRID_UNITS, type=int, default=None)
    parser.add_argument("--mode", choices=("legacy", "normal", "dynamic", "auto"), default="legacy")
    parser.add_argument("--timeline", choices=("decoder", "rekordbox"), default="decoder")
    parser.add_argument("--report", type=Path, help="write per-track JSON diagnostics even on a mismatch")
    parser.add_argument("--refine-bars", action="store_true", help="evaluate the experimental accent vote")
    parser.add_argument("--refine-pulses", action="store_true", help="evaluate local pulse alternatives")
    args = parser.parse_args()

    folders = []
    for folder in sorted(REFERENCE.iterdir() if REFERENCE.exists() else []):
        if not folder.is_dir():
            continue
        if args.only and folder.name not in args.only:
            continue
        try:
            audio_file = recording(folder)
        except ValueError as err:
            raise SystemExit(str(err)) from err
        missing = [p.name for p in (audio_file, folder / "ANLZ.DAT") if not p.exists()]
        if missing:
            print(f"{folder.name}: missing {', '.join(missing)}; skipping")
            continue
        folders.append(folder)
    if not folders:
        raise SystemExit(
            "No reference tracks found. Add tests/reference/<name>/audio.<extension> and ANLZ.DAT."
        )

    if args.only:
        missing = sorted(set(args.only) - {f.name for f in folders})
        if missing:
            raise SystemExit("Missing requested reference pairs: " + ", ".join(missing))
    reports = []
    for f in folders:
        row = dict(track=f.name)
        try:
            row["passed"] = compare(f.name, f, args.model, args.chunk_seconds, args.allow_millisecond,
                                    grid_unit=args.grid_unit, mode=args.mode, timeline=args.timeline,
                                    report=row, bar_phase=args.refine_bars, pulse_phase=args.refine_pulses)
        except (ValueError, OSError, subprocess.CalledProcessError) as err:
            print(f"{f.name}: {err}")
            row.update(passed=False, error=str(err))
        reports.append(row)
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(reports, stream, indent=2)
    if not all(r["passed"] for r in reports):
        raise SystemExit(1)
    print("\nAll reference tracks match at the requested precision.")


if __name__ == "__main__":
    main()
