"""Windowed variable-tempo estimation with conservative, audio-supported repairs."""
from __future__ import annotations

import numpy as np

import focus


def pieces(frames, rate):
    """Keep each inference under a minute and avoid a very short last piece."""
    minute = rate * 60
    start = 0
    while frames - start >= 2 * minute:
        yield start, minute
        start += minute
    tail = frames - start
    if tail > minute:
        first = tail // 2 if tail < 90 * rate else minute
        yield start, first
        start += first
    if start < frames:
        yield start, frames - start


def choose_mode(audio, rate):
    """Compare sustained pulse estimates across overlapping eight-second spans."""
    width = rate * 8
    periods = []
    for start in range(0, len(audio) - width + 1, width // 2):
        candidate = focus.legacy_pulse(audio[start:start + width], rate)
        if candidate and candidate.strength >= .20:
            periods.append(candidate.period)
    if len(periods) < 2:
        return "normal"
    # A single ambiguous transition in a long track should not trigger Dynamic.
    mid = float(np.median(periods))
    varied = np.abs(np.asarray(periods) - mid) > .025 * mid
    if (len(periods) <= 4 and varied.any()) or np.any(varied[1:] & varied[:-1]):
        return "dynamic"
    return "normal"


def join(left, right):
    """Collapse duplicate seam observations and align independent bar labels."""
    if not len(left) or not len(right):
        return right
    if len(left) == 1:
        return right[right[:, 0] - left[-1][0] > .12]
    step = left[-1][0] - left[-2][0]
    if not .25 <= step <= 1.1:
        return right[right[:, 0] - left[-1][0] > .12]
    right = right[right[:, 0] > left[-1][0] + .30 * step].copy()
    if len(right):
        gap = (right[0, 0] - left[-1][0]) / step
        if gap <= 3.25 and abs(gap - round(gap)) <= .25:
            rotation = int(left[-1][1] + round(gap) - right[0, 1])
            right[:, 1] = (right[:, 1] + rotation - 1) % 4 + 1
    return right


def repair(observations, audio, rate):
    """Repair one or two missing pulses only with adjacent tempo and attack evidence."""
    gaps = np.diff(observations[:, 0])
    result = []
    for i, row in enumerate(observations):
        result.append(tuple(row))
        if not 0 < i < len(gaps) - 1:
            continue
        before, gap, after = gaps[i - 1:i + 2]
        step = (before + after) / 2
        if not .25 <= step <= 1.1 or abs(before - after) > .15 * step:
            continue
        count = round(gap / step)
        if count not in (2, 3) or abs(gap / step - count) > .15:
            continue
        candidates = []
        for k in range(1, count):
            time, weight = focus.transient(audio, rate, row[0] + gap * k / count)
            if weight <= 0:
                break
            candidates.append((time, (row[1] - 1 + k) % 4 + 1))
        if len(candidates) == count - 1:
            result.extend(candidates)
    return np.array(result, dtype=float).reshape(-1, 2)


def local_tempos(times):
    """Use robust neighbouring intervals, excluding long rests."""
    gaps = np.diff(times)
    good = (.25 <= gaps) & (gaps <= 1.1)
    if not good.any():
        raise ValueError("no reliable local tempo")
    fallback = float(np.median(gaps[good]))
    tempi = np.empty(len(times), dtype=np.int64)
    for j in range(len(times)):
        # Exclude isolated bad intervals and suppress frame jitter with several beats.
        start, end = max(0, j - 2), min(j + 3, len(gaps))
        sample = gaps[start:end][good[start:end]]
        if len(sample):
            median = np.median(sample)
            cluster = sample[np.abs(sample - median) <= .12 * median]
            step = float(cluster.mean()) if len(cluster) else float(median)
        else:
            step = fallback
        tempi[j] = int(6000 / step + .5)
    return tempi


def dynamic(audio, rate, detector, model="model7", unit=None):
    rows = []
    windows = 0
    for start, size in pieces(len(audio), rate):
        window = focus.observe(audio[start:start + size], rate, detector, model, start)
        windows += 1
        rows.extend(join(rows, window).tolist())
    beats = np.asarray(rows, dtype=float).reshape(-1, 2)
    info = dict(mode="dynamic", analysis_rate=rate, windows=windows)
    if len(beats) < 2:
        info["fallback"] = "too few observations"
        return beats, None, info
    if len(beats) > 8 * len(audio) / rate + 4 or (np.diff(beats[:, 0]) <= 0).any():
        info["fallback"] = "implausible observation list"
        return beats, None, info
    refined = repair(beats, audio, rate)
    info["inserted"] = len(refined) - len(beats)
    times = refined[:, 0].copy()
    for i, t in enumerate(times):
        hit, strength = focus.transient(audio, rate, t)
        if strength > 0:
            times[i] = hit
    try:
        tempi = local_tempos(times)
        grid = focus.make_grid(times, refined[:, 1], tempi, unit or rate,
                               np.median(tempi) / 100, refinement="local-transients")
    except ValueError as err:
        info["fallback"] = str(err)
        return beats, None, info
    return beats, grid, info
