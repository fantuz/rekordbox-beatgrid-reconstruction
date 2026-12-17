"""Opt-in four-beat accent vote for generated grids with reliable beat times.

An accent can indicate the start of a four-beat cycle. It cannot establish a
musician's intended downbeat. Apply this to generated grids only.
"""

import numpy as np


def _attack(samples, rate, us):
    """Low-frequency onset contrast around a beat, measured in the PCM clock."""
    center = round(us * rate / 1_000_000)
    width = max(1, round(.002 * rate))
    # Average 2 ms blocks to reduce the contribution of high-frequency noise.
    # Allow a few ms of grid error before the nominal beat.
    start = center - 40 * width
    stop = center + 36 * width
    if start < 0 or stop > len(samples):
        return 0.
    low = samples[start:stop].reshape(-1, width).mean(axis=1, dtype=float)
    if not np.isfinite(low).all():
        return 0.
    before = np.std(low[:36])
    after = np.std(low[36:])
    if after < max(1e-5, 2 * before):
        return 0.
    return after - before


def _vote(samples, rate, rows):
    """Find one clearly accented slot recurring in several complete cycles."""
    cycles = len(rows) // 4
    if cycles < 3:
        return None
    # Do not smooth away intentional resets, including consecutive downbeats.
    if any(row["bar"] != (rows[0]["bar"] - 1 + i) % 4 + 1 for i, row in enumerate(rows)):
        return None
    votes = [0] * 4
    for start in range(0, cycles * 4, 4):
        levels = [_attack(samples, rate, row["us"]) for row in rows[start:start + 4]]
        weakest, _, runner_up, peak = sorted(levels)
        # Abstain on sparse pulses, tied 1/3 accents or little dynamic range.
        if weakest > .2 * peak and peak >= 1.2 * runner_up:
            votes[levels.index(peak)] += 1
    # Include abstentions in the denominator. A single loud hit cannot win.
    best = max(votes)
    if best < 3 or best < .75 * cycles:
        return None
    return votes.index(best)


def refine_bars(samples, sample_rate, grid):
    """Return the grid and vote summary without changing any time or tempo.

    A rest may hide beats or a tempo change. Vote independently on either side,
    keeping the original labels on any side without sustained evidence.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("expected mono PCM and a positive integer sample rate")
    rows = grid["beats"] if grid else []
    summary = dict(segments=0, supported_segments=0, changed_beats=0, reason="uncertain")
    if not rows:
        return grid, summary

    starts = [0]
    for i, row in enumerate(rows):
        if row["bpm"] <= 0 or row["bar"] not in (1, 2, 3, 4):
            raise ValueError("invalid beat tempo or bar")
        if i:
            gap = row["us"] - rows[i - 1]["us"]
            if gap <= 0:
                raise ValueError("unordered beat times")
            # Tempo labels are in hundredths of a BPM. Use the slower side
            # of a tempo step when deciding if a gap is longer than a beat.
            period_us = 6_000_000_000 / min(row["bpm"], rows[i - 1]["bpm"])
            if gap > 1.5 * period_us:
                starts.append(i)

    result = rows.copy()
    summary["segments"] = len(starts)
    for left, right in zip(starts, starts[1:] + [len(rows)]):
        slot = _vote(samples, sample_rate, rows[left:right])
        if slot is None:
            continue
        summary["supported_segments"] += 1
        for i in range(left, right):
            bar = (i - left - slot) % 4 + 1
            if rows[i]["bar"] != bar:
                result[i] = dict(rows[i], bar=bar)
                summary["changed_beats"] += 1
    if summary["changed_beats"]:
        summary["reason"] = "rotated"
        return dict(grid, beats=result), summary
    if summary["supported_segments"] == summary["segments"]:
        summary["reason"] = "confirmed"
    return grid, summary
