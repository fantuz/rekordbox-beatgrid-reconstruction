"""Audio-informed constant-tempo reconstruction.

This is an independent NumPy implementation of the stages described in
Recordbox's rb_hp, rb_hp_focus, rb_hp_uba and rb_hp_vote. It uses a compact
onset detector and robust timing fits. It does not emulate binary arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np

import writer
from features import SAMPLE_RATE


@dataclass(frozen=True)
class Pulse:
    period: float
    first: float
    strength: float


def source_rate(path: str | Path) -> int:
    """Read the same first audio stream that the decoder selects."""
    args = ["ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(args))["streams"]
    if not streams or not streams[0].get("sample_rate"):
        raise ValueError("unable to determine audio sample rate")
    return int(streams[0]["sample_rate"])


def onset_envelope(audio, rate):
    """Full-band and bass attacks in ~5 ms bins. Process bounded PCM blocks."""
    hop = round(rate / 200)
    n = len(audio) // hop
    power = np.empty(n)
    low = np.empty(n)
    for i in range(0, n, 4096):
        end = min(i + 4096, n)
        block = audio[i * hop:end * hop].reshape(-1, hop)
        power[i:end] = np.mean(np.abs(block), axis=1)
        low[i:end] = np.abs(np.mean(block, axis=1))
    if n < 2:
        return np.zeros(n), hop
    env = power + low
    return np.maximum(np.diff(env, prepend=0), 0), hop


def legacy_pulse(audio, rate):
    """Independent pulse estimate from onset autocorrelation and low-band energy."""
    env, hop = onset_envelope(audio, rate)
    if len(env) < 2 * rate / hop or env.max() < 1e-6:
        return None
    fps = rate / hop
    # Use up to a minute per FFT, accumulating only the plausible beat lags.
    lo, hi = int(fps * 60 / 180), int(np.ceil(fps * 60 / 70))
    corr = np.zeros(hi + 2)
    block = round(60 * fps)
    for i in range(0, len(env), block):
        x = env[i:i + block]
        if len(x) <= hi + 1:
            continue
        n = 1 << (2 * len(x) - 1).bit_length()
        spec = np.fft.rfft(x - x.mean(), n)
        corr += np.fft.irfft(np.abs(spec) ** 2, n)[:hi + 2]
    lag = int(np.argmax(corr[lo:hi + 1])) + lo
    if corr[0] <= 0 or corr[lag] < 0.08 * corr[0]:
        return None
    left, mid, right = corr[lag - 1:lag + 2]
    if 2 * mid > left + right:
        lag += float(np.clip((right - left) / (2 * (2 * mid - left - right)), -.5, .5))
    # Locate the first substantial half-beat, ignoring isolated weak pickups.
    width = max(1, round(lag / 2))
    sums = np.cumsum(np.r_[0., env])
    energy = sums[width:] - sums[:-width]
    first = int(np.argmax(energy >= .4 * energy.max()))
    first += int(np.argmax(env[first:first + width]))
    return Pulse(lag / fps, first / fps, float(mid / corr[0]))


def normal_window(frames, rate, pulse):
    length = min(frames, rate * 60)
    offset = round((pulse.first - 4 * pulse.period) * rate) if pulse else 0
    return min(max(0, offset), frames - length), length


def observe(audio, rate, detector, model, offset=0):
    """One native-rate window. The network hop is always 441 samples."""
    if not len(audio) or np.max(np.abs(audio)) < 1e-7:
        return np.empty((0, 2))
    raw = np.array(detector(audio, model, 0), dtype=float, copy=True).reshape(-1, 2)
    raw[:, 0] = (raw[:, 0] * SAMPLE_RATE + offset) / rate
    return raw[(raw[:, 0] >= offset / rate) & (raw[:, 0] < (offset + len(audio)) / rate)]


def beat_list(beats, rate):
    """Intermediate sample, beat-in-bar, local centi-BPM list and median tempo."""
    rows = np.asarray(beats, dtype=float)
    if (rows.ndim != 2 or rows.shape[1] != 2 or len(rows) < 2
            or not np.isfinite(rows).all() or rows[0, 0] < 0
            or not np.isin(rows[:, 1], (1, 2, 3, 4)).all()):
        raise ValueError("expected at least two ordered beat observations")
    ms = np.floor(rows[:, 0] * 1000 + .5).astype(np.int64)
    intervals = np.diff(ms)
    if (intervals <= 0).any():
        raise ValueError("collapsed or unordered observations")
    tempi = 6_000_000 // intervals
    local = np.r_[tempi, tempi[-1]]
    data = np.column_stack((ms * rate // 1000, rows[:, 1].astype(int), local))
    return data, float(np.median(local)) / 100


def steady_run(times):
    """Find the first steady stretch, relaxing the interval-change tolerance."""
    gaps = np.diff(times)
    need = min(37, len(gaps))
    best = slice(0, 2)
    for tolerance in (.011, .020, .030):
        breaks = np.flatnonzero(np.abs(np.diff(gaps)) > tolerance) + 1
        for run in np.split(np.arange(len(gaps)), breaks):
            if len(run) >= need:
                return slice(int(run[0]), int(run[-1]) + 2)
            if len(run) + 1 > best.stop - best.start:
                best = slice(int(run[0]), int(run[-1]) + 2)
    return best


def _line(x, y, period):
    """Robust fit with fixed beat indices so omissions do not shift later beats."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    intercept = np.median(y - period * x)
    for _ in range(4):
        err = y - (intercept + period * x)
        cap = min(.050, max(.002, 4 * float(np.median(np.abs(err)))))
        keep = np.abs(err) <= cap
        if keep.sum() < 2 or np.ptp(x[keep]) < 1:
            break
        period, intercept = np.polyfit(x[keep], y[keep], 1)
    return float(period), float(intercept)


def transient(audio, rate, seconds):
    """Fold local energy to quarter rate and find the attack of a ±50 ms peak.

    Return time and attack strength. Refuse weak or ambiguous boundaries rather
    than dragging every beat to the loudest sample in stationary audio.
    """
    center = int(round(seconds * rate))
    width = round(.050 * rate)
    left, right = max(center - width, 0), min(center + width, len(audio))
    if right - left < 32:
        return seconds, 0.
    block = np.abs(audio[left:right])
    groups = block[:len(block) // 4 * 4].reshape(-1, 4).max(axis=1)
    # Three milliseconds of forward energy compared to the preceding window.
    size = max(1, round(rate * .003 / 4))
    if len(groups) <= 2 * size:
        return seconds, 0.
    integral = np.cumsum(np.r_[0., groups], dtype=float)
    envelope = (integral[size:] - integral[:-size]) / size
    rise = envelope[size:] - envelope[:-size]
    peak = int(np.argmax(rise))
    strength = float(rise[peak])
    if strength < max(1e-6, .22 * float(envelope.max())):
        return seconds, 0.
    start = 4 * peak
    stop = min(len(block), start + 8 * size)
    threshold = float(envelope[peak]) + .1 * strength
    active = np.flatnonzero(block[start:stop] >= threshold)
    if not len(active):
        return seconds, 0.
    sample = left + start + int(active[0])
    return sample / rate, strength


def _refine_tempo(indices, times, period, intercept):
    """Score 1/16000 BPM candidates by clipped distance to measured attacks."""
    if len(indices) < 4 or np.ptp(indices) < 3:
        return period, intercept
    period, intercept = _line(indices, times, period)
    if not 60 / 200 <= period <= 60 / 60:
        raise ValueError("unsupported refined period")
    # A centred anchor removes the dependency on window offset. Limit scoring
    # to 256 evenly distributed attacks and 64 candidates per batch.
    take = np.linspace(0, len(times) - 1, min(256, len(times)), dtype=int)
    x = indices[take] - np.median(indices)
    y = times[take]
    center = round(60 / period * 16000)
    candidates = (center + np.arange(-800, 801)) / 16000
    costs = []
    for start in range(0, len(candidates), 64):
        slopes = 60 / candidates[start:start + 64]
        offsets = y - slopes[:, None] * x
        errors = offsets - np.median(offsets, axis=1)[:, None]
        costs.extend(np.minimum(errors ** 2, .01 ** 2).mean(axis=1))
    best = int(np.argmin(costs))
    period = 60 / float(candidates[best])
    return period, float(np.median(times - indices * period))


def bar_vote(times, bars, period, phase, audio, rate):
    """Use model votes, breaking ties with relative bass/full-band accents."""
    indices = np.rint((times - phase) / period).astype(int)
    votes = (bars.astype(int) - 1 - indices) % 4
    count = np.bincount(votes, minlength=4)
    energy = np.zeros(4)
    seen = np.zeros(4)
    for i in indices:
        p = round((phase + i * period) * rate)
        if p < 0:
            continue
        samples = audio[p:p + round(rate * .08)]
        if len(samples) < 32:
            continue
        bass = samples[:len(samples) // 32 * 32].reshape(-1, 32).mean(axis=1)
        slot = (-i) % 4
        energy[slot] += np.mean(np.abs(bass)) + .25 * np.mean(np.abs(samples))
        seen[slot] += 1
    energy /= np.maximum(seen, 1)
    eligible = np.flatnonzero(count == count.max())
    if len(eligible) > 1 and np.ptp(energy[eligible]) > 1e-6:
        return int(eligible[np.argmax(energy[eligible])])
    return int(votes[count[votes] == count.max()][0])


def make_grid(times, bars, tempi, unit, bpm, **info):
    """Materialize a finite list while retaining the independent tempo labels."""
    if unit not in writer.GRID_UNITS:
        raise ValueError("unsupported grid clock")
    steps = np.floor(np.asarray(times) * unit + .5).astype(np.int64)
    if (len(bars) != len(steps) or len(tempi) != len(steps)
            or (steps < 0).any() or (np.diff(steps) <= 0).any()
            or not np.isin(bars, (1, 2, 3, 4)).all()
            or not np.all((np.asarray(tempi) >= 1) & (np.asarray(tempi) <= 65535))):
        raise ValueError("invalid output beat list")
    us = writer.encode_timestamps(steps, unit)
    return dict(bpm=float(bpm), unit=int(unit), count=len(us),
                first=int(us[0]) / 1e6 if len(us) else None,
                beats=[dict(bar=int(b), bpm=int(t), us=int(u))
                       for b, t, u in zip(bars, tempi, us)], **info)


def fit_normal(audio, rate, beats, pulse, unit):
    """Reconcile pulse and network, then align the grid using measured attacks."""
    rows, local_bpm = beat_list(beats, rate)
    times = rows[:, 0] / rate
    run = steady_run(times)
    steady = times[run]
    period = float(np.mean(np.diff(steady)))
    if not 0.25 <= period <= 1.1:
        raise ValueError("no plausible steady interval")
    if pulse and pulse.strength >= .25:
        # Compare metrical equivalents without changing the network's bar count.
        candidate = min((pulse.period * x for x in (.5, 1, 2)), key=lambda p: abs(p - period))
        if abs(candidate - period) < period * .03:
            period = candidate
    indices = np.rint((times - steady[0]) / period).astype(int)
    period, intercept = _line(indices[run], steady, period)
    if not .25 <= period <= 1.1:
        raise ValueError("unstable focus period")

    # Test both phases on the same beats. Require substantial evidence before
    # moving off the neural phase (a snare can dominate a single beat).
    def attacks(offset):
        aligned = [transient(audio, rate, intercept + i * period + offset) for i in indices]
        observed, weights = np.asarray(aligned).T
        return observed, weights

    observed, weights = attacks(0)
    alternate, alt_weights = attacks(.5 * period)
    half = bool(len(times) >= 8 and np.count_nonzero(alt_weights) >= len(times) * .6
                and np.median(alt_weights) > max(.0001, 1.6 * np.median(weights)))
    if half:
        observed, weights = alternate, alt_weights
        intercept += .5 * period
    good = weights > 0
    if good.sum() >= max(3, len(times) // 3):
        period, intercept = _refine_tempo(indices[good], observed[good], period, intercept)
        # Extend the baseline to reduce long-track drift. Never learn from DAT.
        lo = int(np.ceil(-intercept / period))
        hi = int(np.ceil((len(audio) / rate - intercept) / period))
        ix = np.unique(np.linspace(lo, hi - 1, min(512, max(0, hi - lo)), dtype=int))
        hits = [(i, transient(audio, rate, intercept + i * period)) for i in ix]
        matched = [(i, t) for i, (t, weight) in hits if weight > 0]
        if len(matched) >= max(8, len(ix) // 2):
            x, y = np.asarray(matched).T
            period, intercept = _refine_tempo(x, y, period, intercept)
        method = "transient"
    else:
        method = "steady-interval"
    phase = float(intercept % period)
    if period - phase <= .5 / unit:
        phase -= period
    first_bar = bar_vote(times + (period / 2 if half else 0), rows[:, 1],
                         period, phase, audio, rate)
    duration = len(audio) / rate
    grid = phase + period * np.arange(max(0, int(np.ceil((duration - phase) / period))))
    grid = grid[np.floor(grid * unit + .5) < duration * unit]
    bpm100 = int(6000 / period + .5)
    bars = (np.arange(len(grid)) + first_bar) % 4 + 1
    return make_grid(grid, bars, np.full(len(grid), bpm100), unit, bpm100 / 100,
                     refinement=method, half_beat=half, period_seconds=period,
                     median_local_bpm=local_bpm, matched_attacks=int(good.sum()))


def normal(audio, rate, detector, model="model8", unit=None, pulse=None):
    pulse = pulse or legacy_pulse(audio, rate)
    start, length = normal_window(len(audio), rate, pulse)
    beats = observe(audio[start:start + length], rate, detector, model, start)
    info = dict(mode="normal", analysis_rate=rate, window_start=start,
                window_samples=length, pulse_bpm=60 / pulse.period if pulse else None)
    if len(beats) < 2:
        info["fallback"] = "too few observations"
        return beats, None, info
    try:
        grid = fit_normal(audio, rate, beats, pulse, unit or rate)
    except ValueError as exc:
        info["fallback"] = str(exc)
        return beats, None, info
    return beats, grid, info
