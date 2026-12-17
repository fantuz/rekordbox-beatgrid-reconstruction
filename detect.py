"""End-to-end high-precision beat detection, as used by rekordbox 7.

Pipeline (recovered from rekordbox 7.2.18):

  audio -> 314-dim madmom features -> BLSTM fold 7 or 8 -> beat/downbeat
  activations -> DBNDownBeatTrackingProcessor HMM -> beat positions

The detector is a 1:1 copy; see validate.py for the checks against madmom and
against rekordbox's own TensorFlow SavedModel.

Usage:
  python detect.py track.mp3 --model model8 --json beats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import adaptive
import focus
import hmm
import timeline
from phase_bars import refine_bars
from pulse_phase import refine_pulses
import writer
from features import HOP, SAMPLE_RATE, load_filterbanks, features
from network import activations


def detect_activations(signal: np.ndarray, model: str = "model8",
                       chunk_seconds: float = 60.0,
                       overlap_seconds: float | None = None) -> np.ndarray:
    """Return beat/downbeat probabilities on the same frame clock in both paths."""
    if not np.isfinite(chunk_seconds):
        raise ValueError("chunk_seconds must be finite")
    filterbanks = load_filterbanks()

    def beat_columns(piece: np.ndarray) -> np.ndarray:
        return activations(features(piece, filterbanks), model)[:, 1:3]

    if chunk_seconds <= 0:
        return beat_columns(signal)
    if overlap_seconds is None:
        overlap_seconds = min(30.0, chunk_seconds / 2)
    if not np.isfinite(overlap_seconds) or not 0 <= overlap_seconds < chunk_seconds:
        raise ValueError("overlap_seconds must be in [0, chunk_seconds)")
    if len(signal) <= chunk_seconds * SAMPLE_RATE:
        return beat_columns(signal)

    chunk = int(chunk_seconds * SAMPLE_RATE) // HOP * HOP
    if chunk < HOP:
        raise ValueError("a chunk must cover at least one activation frame")
    step = max(HOP, chunk - int(overlap_seconds * SAMPLE_RATE) // HOP * HOP)
    total_frames = (len(signal) + HOP - 1) // HOP + 1
    accum = np.zeros((total_frames, 2), dtype=np.float64)
    weight = np.zeros(total_frames, dtype=np.float64)
    start = 0
    while start < len(signal):
        # Anchor the tail on a global frame boundary so every sample is covered.
        if start + chunk >= len(signal):
            start = (len(signal) - chunk + HOP - 1) // HOP * HOP
        stop = min(len(signal), start + chunk)
        piece = signal[start:stop]
        act = beat_columns(piece)
        frame = start // HOP
        end = min(total_frames, frame + len(act))
        accum[frame:end] += act[: end - frame]
        weight[frame:end] += 1.0
        if stop >= len(signal):
            break
        start += step
    return (accum / weight[:, None]).astype(np.float32)


def detect(signal: np.ndarray, model: str = "model8",
           chunk_seconds: float = 60.0) -> np.ndarray:
    return hmm.downbeat_tracking(detect_activations(signal, model, chunk_seconds))


FOCUS_OFFSET = 0.05110  # half of the 4096-sample STFT window + filter delay

# Beat positions are integers on a sample lattice; `UnitBeatAdjust` carries the
# resolve unit in its [0xc] field (sampleRate/4 = 11025). Reference grids use
# 11025 for one track and 44100 for the others, so keep it parameterisable.
GRID_UNIT = 44100


def _fit_tempo(times: np.ndarray) -> tuple[float, float]:
    """Robust linear fit of beat index -> time (seconds).

    Fits once, drops beats more than 50 ms off the line, and refits.
    """
    index = np.arange(len(times), dtype=float)
    keep = np.ones(len(times), dtype=bool)
    for _ in range(5):
        slope, intercept = np.polyfit(index[keep], times[keep], 1)
        residual = times - (intercept + slope * index)
        updated = np.abs(residual - np.median(residual[keep])) < 0.05
        if updated.sum() < 2 or np.array_equal(updated, keep):
            break
        keep = updated
    slope, intercept = np.polyfit(index[keep], times[keep], 1)
    return float(slope), float(intercept)


def constant_grid(beats: np.ndarray, duration: float,
                  bpm: float | None = None,
                  phase: float | None = None, *, unit: int = GRID_UNIT) -> dict:
    """Fit the constant-BPM grid.

    Keep the fitted period for timing and report tempo in hundredths of a BPM.
    Vote on the phase of the four-beat bar using the detected beat numbers.
    """
    if unit not in writer.GRID_UNITS:
        raise ValueError("unsupported grid clock")
    beats = np.asarray(beats, dtype=float)
    if beats.ndim != 2 or beats.shape[1] != 2 or len(beats) < (2 if bpm is None else 1):
        raise ValueError("grid fitting needs (seconds, beat number) rows and a tempo or two detections")
    times, numbers = beats.T
    if (not np.isfinite(beats).all() or times[0] < 0 or (np.diff(times) <= 0).any()
            or not np.isin(numbers, (1, 2, 3, 4)).all()):
        raise ValueError("expected increasing beat times and bar numbers 1 to 4")
    if not np.isfinite(duration) or duration < 0 or (phase is not None and not np.isfinite(phase)):
        raise ValueError("duration and phase must be finite, with a nonnegative duration")
    if bpm is None:
        period, intercept = _fit_tempo(times)
    else:
        if not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("bpm must be positive and finite")
        period = 60.0 / bpm
        intercept = float(times[0])
    bpm100 = int(np.floor(6000.0 / period + 0.5))
    if not 1 <= bpm100 <= 65535:
        raise ValueError("fitted tempo is outside the PQTZ tempo range")
    if phase is None:
        phase = intercept + FOCUS_OFFSET
    phase = float(phase % period)
    # Include a preceding beat that rounds onto sample zero. Tiny fit errors
    # can otherwise move a track-length-dependent leading beat off the grid.
    if (phase - period) * unit >= -0.5:
        phase -= period
    indices = np.rint((times + FOCUS_OFFSET - phase) / period).astype(np.int64)
    offsets = (numbers.astype(np.int64) - 1 - indices) % 4
    votes = np.bincount(offsets, minlength=4)
    # Break ties using the earliest observation supporting a winning phase.
    first_bar = int(offsets[votes[offsets] == votes.max()][0])
    count = max(0, int(np.floor((duration + 0.03 - phase) / period)) + 1)
    # Rekordbox stores beat positions as integers on a sample lattice
    # (UnitBeatAdjust[0xc] units) and derives the microsecond timestamp by
    # truncation, not rounding:
    #     us = floor(pos * 1_000_000 / unit)
    # PQTZ (ms) and PQT2 (fraction) are then just the decimal split of `us`.
    pos = writer.lattice_positions(phase * unit, period * unit,
                                   count, unit)
    us = writer.encode_timestamps(pos, unit)
    return {
        "bpm": bpm100 / 100,
        "count": int(len(us)),
        "first": float(us[0] / 1e6) if len(us) else None,
        "beats": [
            {"bar": (first_bar + i) % 4 + 1, "bpm": bpm100, "us": int(u)}
            for i, u in enumerate(us)
        ],
    }


def analyze_file(path, model=None, chunk_seconds=60., seconds=0., mode="legacy",
                 grid_unit=None, include_grid=True, timebase="decoder", *,
                 bar_phase=False, pulse_phase=False):
    if (bar_phase or pulse_phase) and not include_grid:
        raise ValueError("refinement requires grid output")
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and nonnegative")
    if not np.isfinite(chunk_seconds):
        raise ValueError("chunk_seconds must be finite")
    if model is not None and model not in ("model7", "model8"):
        raise ValueError("unknown model")
    if grid_unit is not None and grid_unit not in writer.GRID_UNITS:
        raise ValueError("unsupported grid clock")
    if mode not in ("legacy", "normal", "auto", "dynamic"):
        raise ValueError("unknown mode")
    rate = SAMPLE_RATE if mode == "legacy" else writer.analysis_rate(focus.source_rate(path))
    grid = None
    with timeline.decode(path, rate, seconds, timebase) as (signal, clock):
        duration = len(signal) / rate
        selected = adaptive.choose_mode(signal, rate) if mode == "auto" else mode
        model = model or ("model7" if selected == "dynamic" else "model8")
        if not len(signal):
            beats = np.empty((0, 2))
            info = dict(mode=selected, analysis_rate=rate, fallback="empty input")
        elif selected == "legacy":
            beats = detect(signal, model, chunk_seconds)
            info = dict(mode=selected, analysis_rate=rate)
            if include_grid and len(beats) > 1:
                grid = constant_grid(beats, duration, unit=grid_unit or rate)
                grid["unit"] = grid_unit or rate
        elif selected == "dynamic":
            beats, grid, info = adaptive.dynamic(signal, rate, detect, model, grid_unit)
        else:
            beats, grid, info = focus.normal(signal, rate, detect, model, grid_unit)
        if pulse_phase:
            grid, pulses = refine_pulses(signal, rate, grid)
            info = {**info, "pulse_phase": pulses}
        if bar_phase:
            grid, vote = refine_bars(signal, rate, grid)
            info = {**info, "bar_phase": vote}
        info.update(requested_mode=mode, **clock)
    result = dict(model=model, duration=duration, count=len(beats),
                  first=float(beats[0, 0]) if len(beats) else None,
                  last=float(beats[-1, 0]) if len(beats) else None,
                  beats_per_bar=4, beats=beats.tolist(), analysis=info)
    if include_grid and grid is not None:
        result["grid"] = grid
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--model", default=None, choices=("model7", "model8"))
    parser.add_argument("--chunk-seconds", type=float, default=60.0,
                        help="0 disables chunking")
    parser.add_argument("--seconds", type=float, default=0,
                        help="only analyse the first N seconds (debug)")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--grid", action="store_true",
                        help="also emit the fitted grid")
    parser.add_argument("--refine-bars", action="store_true",
                        help="experimental: use recurring accents to label a fitted four-beat grid")
    parser.add_argument("--refine-pulses", action="store_true",
                        help="experimental: compare local pulse and tempo alternatives before bar voting")
    parser.add_argument("--mode", choices=("legacy", "normal", "auto", "dynamic"), default="legacy",
                        help="normal uses a focus window, dynamic preserves local tempo")
    parser.add_argument("--timeline", choices=("decoder", "rekordbox"), default="decoder",
                        help="opt into the estimated Rekordbox MP3 time origin")
    parser.add_argument("--grid-unit", type=int, choices=writer.GRID_UNITS, default=None,
                        help="integer samples per second for grid output")
    args = parser.parse_args()
    if (args.refine_bars or args.refine_pulses) and not args.grid:
        parser.error("use --grid with --refine-bars or --refine-pulses")

    result = analyze_file(args.audio, args.model, args.chunk_seconds, args.seconds,
                          args.mode, args.grid_unit, args.grid, args.timeline,
                          bar_phase=args.refine_bars, pulse_phase=args.refine_pulses)
    summary = {k: v for k, v in result.items() if k not in ("beats", "grid")}
    if "grid" in result:
        summary["grid"] = {k: v for k, v in result["grid"].items() if k != "beats"}
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
