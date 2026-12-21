"""New synthetic programs to challenge the frozen three-candidate selector."""
import numpy as np


def fixtures():
    for name, rate, pcm, ref, _ in fixtures_with_hats():
        yield name, rate, pcm, ref


def fixtures_with_hats():
    """Also expose the actual hi-hat sample positions for the release comparison."""
    for i, (name, start, end) in enumerate([
        ('quiet hats', 133, 133), ('loud hats', 133, 133), ('offbeat bass', 133, 133),
        ('three missing', 113, 113), ('gradual', 108, 141), ('slow', 76, 76), ('fast', 168, 168)
    ]):
        r = 44100
        rng = np.random.default_rng(450 + i)
        x = rng.normal(0, 0.003, r * 32)
        t = np.arange(round(0.16 * r)) / r
        kick = np.sin(2 * np.pi * (56 * t + 1.4 * (1 - np.exp(-t / 0.015)))) * np.exp(-t / 0.047)
        bassnote = np.sin(2 * np.pi * 80 * t) * np.exp(-t / 0.09)

        def add(s, wave):
            j = round(s * r)
            if j < len(x):
                x[j:j + len(t)] += wave[:len(x) - j]
                return j
        ref = []
        hats = []
        s = 0.314
        beat = 0
        while s < 31.9:
            bpm = start + (end - start) * s / 32
            step = 60 / bpm
            if name != 'three missing' or beat not in (27, 28, 29):
                add(s, kick * (0.2 if name == 'offbeat bass' else 0.65))
                if beat % 4 == 0:
                    add(s, 0.25 * rng.normal(size=len(t)) * np.exp(-t / 0.01))
                hat = add(s + step * 0.52, (0.55 if name == 'loud hats' else 0.08)
                          * rng.normal(size=len(t)) * np.exp(-t / 0.008))
                if hat is not None:
                    hats.append((round(hat * 1e6 / r),))
                if name == 'offbeat bass':
                    add(s + step / 2, 0.78 * bassnote)
                ref.append((round(round(s * r) * 1000000.0 / r), beat % 4 + 1, round(bpm * 100)))
            s += step
            beat += 1
        yield name, r, np.clip(x, -1, 1).astype('<f4'), ref, hats
