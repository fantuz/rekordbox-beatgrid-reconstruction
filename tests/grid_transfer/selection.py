"""Exploratory selector for kick-led music. Does not access fixture labels."""
import numpy as np


def bass(audio, rate):
    """Positive change in 30–150 Hz energy, Hann windows spaced ~5 ms apart."""
    hop = round(rate * 0.005)
    size = round(rate * 0.04)
    x = np.pad(audio, (size // 2, size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    taper = np.hanning(size)
    f = np.fft.rfftfreq(size, 1 / rate)
    band = (f >= 30) & (f <= 150)
    env = []
    for i in range(0, len(frames), 512):
        bins = np.fft.rfft(frames[i:i + 512] * taper)
        env.extend(np.linalg.norm(bins[:, band], axis=1))
    flux = np.maximum(0, np.diff(env, prepend=0))
    return (flux, rate / hop)


def peaks(flux, fps):
    """Keep strong bass rises, suppressing ringing for 120 ms."""
    cut = max(1e-06, 0.2 * np.percentile(flux, 99))
    indices = np.flatnonzero((flux > cut) & (flux >= np.roll(flux, 1)) & (flux > np.roll(flux, -1)))
    chosen = []
    used = np.zeros(len(flux), bool)
    radius = round(0.12 * fps)
    for i in indices[np.argsort(-flux[indices])]:
        if not used[i]:
            chosen.append(i)
            used[max(0, i - radius):i + radius + 1] = True
    ix = np.array(sorted(chosen), dtype=int)
    return (ix / fps, flux[ix])


def support(peakdata, grid):
    """Amplitude-weighted precision and coverage of strong bass rises."""
    times, weights = peakdata
    if not grid or len(times) == 0:
        return 0.0
    t = np.asarray(grid)[:, 0] / 1000000.0
    i = np.searchsorted(t, times)
    near = np.minimum(abs(t[np.maximum(0, i - 1)] - times), abs(t[np.minimum(len(t) - 1, i)] - times))
    weights = np.minimum(1, weights / np.percentile(weights, 80))
    matched = weights[near <= 0.055].sum()
    return float(2 * matched / (len(t) + weights.sum()))


def select(peakdata, candidates, base, margin=0.08):
    scores = {k: support(peakdata, g) for k, g in candidates.items() if g}
    if base not in scores:
        raise ValueError('a nonempty baseline grid is required')
    # Keep the baseline when the support gain is small.
    best = max(scores, key=scores.get)
    if scores[best] < 0.4 or scores[best] - scores.get(base, 0) < margin:
        best = base
    return (best, scores)
