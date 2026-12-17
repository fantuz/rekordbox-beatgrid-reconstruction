"""Opt-in pulse comparison for drum-led tracks. No reference beats are used."""
from __future__ import annotations

import numpy as np

import focus
import writer


def _attacks(samples, rate, locations):
    """Measure the onset, bass, broadband edge and level near each hypothesis."""
    width = max(1, round(.0025 * rate))
    out = np.zeros((len(locations), 4))
    for row, seconds in zip(out, locations):
        if not 0 <= seconds < len(samples) / rate:
            continue
        hit, strength = focus.transient(samples, rate, seconds)
        i = round(hit * rate)
        if strength <= 0 or i + 16 * width > len(samples):
            continue
        block = samples[i:i + 16 * width]
        # Average over 2.5 ms to suppress treble, then remove DC. Subtract
        # the previous 40 ms so a sustained bass note cannot win a vote.
        low = np.std(block.reshape(16, width).mean(axis=1))
        if i >= 16 * width:
            low -= np.std(samples[i - 16 * width:i].reshape(16, width).mean(axis=1))
        row[:] = hit, max(0., low), np.std(np.diff(block[:8 * width])), np.std(block)
    return out


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def _continuous(gaps):
    return (np.min(gaps) >= .27 and np.max(gaps) <= 1.05
            and np.all(np.abs(np.diff(gaps)) <= .20 * gaps[:-1]))


def _contrast(beat, offbeat):
    """Require low-frequency impacts and quieter, bright subdivisions."""
    _, bass, _, level = beat.T
    _, other_bass, other_edge, other_level = offbeat.T
    return ((bass > .55 * level) & (bass > 1.5 * other_level)
            & (other_bass < .40 * other_level) & (other_edge > .5 * other_level))


def _evidence(beat, offbeat):
    """Count supported pulses, then require an independent backbeat."""
    time, bass, edge, _ = beat.T
    eligible = _contrast(beat, offbeat)
    accepted = np.zeros(len(beat), dtype=bool)
    # Two disjoint eight-pulse votes must agree. A regular syncopated bass
    # line without alternating broadband accents is metrically ambiguous.
    for start, stop in _runs(eligible):
        if stop - start < 16:
            continue
        for i in sorted({*range(start, stop - 15, 8), stop - 16}):
            gaps = np.diff(time[i:i + 16])
            if not _continuous(gaps):
                continue
            accents = np.median(edge[i:i + 16].reshape(2, 4, 2), axis=1)
            quiet, loud = accents.min(axis=1), accents.max(axis=1)
            if (len(set(accents.argmax(axis=1))) == 1
                    and np.all(loud > 2.5 * quiet)
                    and np.all(loud > .15 * np.median(bass[i:i + 16]))
                    and np.all(loud > np.median(offbeat[i:i + 16, 2]))):
                accepted[i:i + 16] = True
    return accepted, dict(pairs=len(beat), bass_hits=int(eligible.sum()),
                          confirmed=int(accepted.sum()))


def refine_pulses(samples, sample_rate, grid):
    """Return an independent experimental grid and JSON evidence. Never edit input.

    Phase candidates use midpoints of neighbouring pulses, including local
    tempo changes. Octave candidates use every other pulse or interleave
    additional attacks. Only confirmed runs can displace the original beats.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("expected mono PCM and a positive integer sample rate")
    info = dict(changed=False, review_bars=False, scores={}, segments=[])
    if not grid or not grid["beats"]:
        return grid, info
    unit = grid.get("unit", sample_rate)
    if unit not in writer.GRID_UNITS:
        raise ValueError("unsupported grid clock")
    rows = grid["beats"]
    if any(not 1 <= v["bpm"] <= 65535 or v["bar"] not in (1, 2, 3, 4) for v in rows):
        raise ValueError("invalid beat tempo or bar")
    times = np.array([v["us"] for v in rows]) / 1e6
    gaps = np.diff(times)
    if np.any(gaps <= 0) or not np.isfinite(times).all():
        raise ValueError("expected strictly increasing beat times")
    # Legacy fitting permits up to 30 ms of extrapolation at EOF.
    if times[0] < 0 or times[-1] > len(samples) / sample_rate + .03 + .5 / unit:
        raise ValueError("beat grid outside the audio")
    if len(rows) < 16:
        return grid, info
    mid = np.r_[times[0] - gaps[0] / 2, times[:-1] + gaps / 2, times[-1] + gaps[-1] / 2]
    # At the end of a rest the first observed interval may span several
    # beats. Use the incoming local tempo rather than searching the silence.
    after_gap = np.flatnonzero(gaps[:-1] > 1.25 * gaps[1:]) + 1
    mid[after_gap] = times[after_gap] - gaps[after_gap] / 2
    direct = _attacks(samples, sample_rate, times)
    between = _attacks(samples, sample_rate, mid)
    scores = info["scores"]
    original, scores["original"] = _evidence(direct, between[1:])
    shifted, scores["half_period"] = _evidence(between[:-1], direct)
    # Pair a kick with the following hat, testing both possible parities.
    slower = np.zeros(len(times), dtype=bool)
    for parity in (0, 1):
        indexes = np.arange(parity, len(times) - 1, 2)
        vote, scores[f"half_tempo_{parity}"] = _evidence(direct[indexes], direct[indexes + 1])
        slower[indexes] = vote

    # A faster interpretation needs actual attacks at the new quarter
    # positions too. Test it only when doubling the rate is plausible.
    faster = np.zeros(len(times), dtype=bool)
    if np.count_nonzero(gaps >= .54) >= 8:
        targets = np.column_stack((times[:-1] + gaps / 4, times[:-1] + .75 * gaps)).ravel()
        quarter = _attacks(samples, sample_rate, targets)
        double = np.stack((direct[:-1], between[1:-1]), axis=1).reshape(-1, 4)
        vote, scores["double_tempo"] = _evidence(double, quarter)
        faster[:-1] = vote.reshape(-1, 2).all(axis=1)
    else:
        scores["double_tempo"] = dict(pairs=0, bass_hits=0, confirmed=0)

    if not (shifted.any() or slower.any() or faster.any()):
        return grid, info
    halves = slower | np.r_[False, slower[:-1]]
    if np.any(original & (shifted | halves | faster)) or np.any(
            (shifted & halves) | (shifted & faster) | (halves & faster)):
        info["reason"] = "conflicting candidates"
        return grid, info
    # Replace only approved regions. In particular, silence retains its
    # original finite list and an isolated pickup cannot pick a new phase.
    parts = [[row] for row in rows]

    def emit(start, stop, hits, kind, duplicate=False):
        intervals = np.diff(hits)
        if not _continuous(intervals):
            return False
        # A phase change keeps the original local tempo labels. Octave
        # changes rescale the labels in place, avoiding jitter from taking
        # the reciprocal of a single quantized onset interval.
        source = rows[start:stop]
        if kind != "half_period" and any(a["bar"] % 4 + 1 != b["bar"]
                                         for a, b in zip(source, source[1:])):
            # Changing the count could remove an intentional downbeat reset.
            return False
        first_bar = rows[start]["bar"]
        bars = (first_bar - 1 + np.arange(len(hits))) % 4 + 1
        if kind == "half_period":
            bars[:len(source)] = [row["bar"] for row in source]
            if duplicate:
                # Move the deleted subdivision's slot to its successor.
                # Stop at a deliberate reset in the original sequence.
                for i, row in enumerate(source):
                    previous = rows[start + i - 1]["bar"]
                    if row["bar"] != previous % 4 + 1:
                        break
                    bars[i] = previous
            tempi = [row["bpm"] for row in source]
            if len(hits) > len(source):
                bars[-1] = bars[-2] % 4 + 1
                tempi.append(tempi[-1])
        elif kind == "half_tempo":
            tempi = [(int(row["bpm"]) + 1) // 2 for row in source[::2]]
        else:
            tempi = np.repeat([int(row["bpm"]) * 2 for row in source], 2)[:len(hits)]
        tempi = np.asarray(tempi)
        if np.any((tempi <= 0) | (tempi > 65535)):
            return False
        replacement = focus.make_grid(hits, bars, tempi, unit, np.median(tempi) / 100)
        parts[start] = replacement["beats"]
        for index in range(start + 1, stop):
            parts[index] = []
        info["segments"].append(dict(kind=kind, start=int(start), stop=int(stop),
                                     output=len(hits), min_bpm100=int(tempi.min()),
                                     max_bpm100=int(tempi.max())))
        return True

    def endpoint(attack, nearby):
        # An unpaired endpoint must resemble recent kicks. A faint bass
        # tail can have the right spectrum even when there is no attack.
        return attack[1] > max(.55 * attack[3], .2 * np.median(nearby[-8:, 1]))

    for start, stop in _runs(shifted):
        hits = between[start:stop, 0]
        # A transition can produce a duplicate subdivision between a
        # correctly tracked kick and the recovered one, half a period apart.
        step = float(np.median(np.diff(hits[:4])))
        duplicate = (start >= 3 and original[start - 3] and not halves[start - 1]
                     and _contrast(direct[start - 2], direct[start - 1])
                     and abs(hits[0] - times[start - 2] - step) < .05 * step
                     and abs(times[start - 1] - times[start - 2] - step / 2) < .05 * step)
        # The final kick may have no following subdivision before EOF.
        if (stop >= len(rows) - 1 and endpoint(between[stop], between[start:stop])
                and (stop == len(rows) or not endpoint(direct[stop], between[start:stop]))):
            hits = np.r_[hits, between[stop, 0]]
            stop = len(rows)
        if not emit(start, stop, hits, "half_period", duplicate):
            continue
        if duplicate:
            parts[start - 1] = []
            info["segments"][-1]["removed_subdivision"] = int(start - 1)
        elif start == 1 and stop == len(rows) and not direct[0, 3]:
            # An extrapolated leading beat may fall in silence before the
            # first attack. Never trim audible pickups, even a lone hi-hat.
            prefix = samples[:round((hits[0] - .04) * sample_rate)]
            subdivision_level = np.median(direct[1:17, 3])
            if (hits[0] > .04 and len(prefix) and hits[0] < step
                    and np.max(np.abs(prefix)) < .125 * subdivision_level):
                parts[0] = []
                info["segments"][-1]["removed_silent_pickup"] = 0
    for start, stop in _runs(halves):
        if stop == len(rows) - 1 and endpoint(direct[stop], direct[start:stop:2]):
            stop += 1
        emit(start, stop, direct[start:stop:2, 0], "half_tempo")
    for start, stop in _runs(faster):
        if stop == len(rows) - 1 and endpoint(direct[stop], direct[start:stop]):
            stop += 1
        hits = np.column_stack((direct[start:stop, 0], between[start + 1:stop + 1, 0]))
        sequence = hits.ravel()
        last = endpoint(between[stop], direct[start:stop])
        emit(start, stop, sequence if last else sequence[:-1], "double_tempo")
    result = [row for group in parts for row in group]
    if not info["segments"] or any(a["us"] >= b["us"] for a, b in zip(result, result[1:])):
        info["segments"] = []
        return grid, info
    # A locally steady replacement can still introduce half- or one-and-a-
    # half-beat jumps at its edges. Measure both joins after all edits,
    # including subdivision removals and sample-lattice quantization.
    offsets = np.cumsum([0] + [len(group) for group in parts])
    output_times = np.array([row["us"] for row in result]) / 1e6
    for segment in info["segments"]:
        first = offsets[segment["start"]]
        end = first + segment["output"]
        # After changing octave the first retained pulse can still land
        # on time. Check the next unmodified interval on either side too.
        margin = 1 if segment["kind"] == "half_period" else 2
        steps = np.diff(output_times[max(0, first - margin):end + margin])
        # Even a single extrapolated row can retain the old tempo label.
        tempo_jump = margin == 2 and any(
            abs(result[i]["bpm"] - result[i - 1]["bpm"]) > .2 * result[i - 1]["bpm"]
            for i in (first, end) if 0 < i < len(result))
        if tempo_jump or not _continuous(steps):
            info["segments"] = []
            info["reason"] = "unsupported pulse join"
            return grid, info
        segment["max_step_change_s"] = float(np.max(np.abs(np.diff(steps))))
    info["changed"] = True
    # Even a clean alternating snare cannot distinguish beats one and three.
    info["review_bars"] = True
    bpm = float(np.median([v["bpm"] for v in result])) / 100
    updated = dict(grid, beats=result, first=result[0]["us"] / 1e6, count=len(result),
                   bpm=bpm, refinement="pulse-candidates")
    for key in ("period_seconds", "matched_attacks", "half_beat", "median_local_bpm"):
        updated.pop(key, None)
    return updated, info
