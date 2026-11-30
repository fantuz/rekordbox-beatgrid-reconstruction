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
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anlz import read_grid  # noqa: E402
import detect  # noqa: E402
from features import load_audio  # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference"


def generated_grid(folder: Path, model: str, chunk_seconds: float):
    audio = load_audio(folder / "audio.m4a")
    duration = len(audio) / 44100.0
    beats = detect.detect(audio, model, chunk_seconds)
    if len(beats) < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    grid = detect.constant_grid(beats, duration)
    bars = np.array([b["bar"] for b in grid["beats"]], dtype=np.int64)
    bpms = np.array([b["bpm"] for b in grid["beats"]], dtype=np.int64)
    us = np.array([b["us"] for b in grid["beats"]], dtype=np.int64)
    return bars, bpms, us


def compare(name: str, folder: Path, model: str, chunk_seconds: float,
            allow_millisecond: bool = False) -> bool:
    ref = read_grid(folder / "ANLZ.DAT", folder / "ANLZ.EXT")
    if not len(ref.time_us):
        print(f"{name}: empty reference grid, no beat timing to verify")
        return False
    bars, bpms, actual_us = generated_grid(folder, model, chunk_seconds)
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
    parser.add_argument("--model", default="model8", choices=("model7", "model8"))
    parser.add_argument("--chunk-seconds", type=float, default=60.0)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--allow-millisecond", action="store_true",
                        help="accept a match at millisecond precision when the EXT has no fractions")
    args = parser.parse_args()

    folders = []
    for folder in sorted(REFERENCE.iterdir() if REFERENCE.exists() else []):
        if not folder.is_dir():
            continue
        if args.only and folder.name not in args.only:
            continue
        missing = [
            p.name
            for p in (folder / "audio.m4a", folder / "ANLZ.DAT")
            if not p.exists()
        ]
        if missing:
            print(f"{folder.name}: missing {', '.join(missing)}; skipping")
            continue
        folders.append(folder)
    if not folders:
        raise SystemExit(
            "No reference tracks found. Add tests/reference/<name>/audio.m4a and ANLZ.DAT."
        )

    if args.only:
        missing = sorted(set(args.only) - {f.name for f in folders})
        if missing:
            raise SystemExit("Missing requested reference pairs: " + ", ".join(missing))
    results = []
    for f in folders:
        try:
            results.append(compare(f.name, f, args.model, args.chunk_seconds, args.allow_millisecond))
        except ValueError as err:
            print(f"{f.name}: {err}")
            results.append(False)
    if not all(results):
        raise SystemExit(1)
    print("\nAll reference tracks match at the requested precision.")


if __name__ == "__main__":
    main()
