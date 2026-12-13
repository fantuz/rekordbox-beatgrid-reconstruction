"""Audio-only focus regressions. No reference timing is supplied to the model."""
import unittest

import numpy as np

import detect
import focus


def pulses(rate, times, duration):
    audio = np.zeros(round(duration * rate), dtype=np.float32)
    t = np.arange(round(.16 * rate)) / rate
    kick = np.sin(2 * np.pi * (62 * t + 2 * (1 - np.exp(-45 * t)))) * np.exp(-29 * t)
    for k, sec in enumerate(times):
        i = round(sec * rate)
        audio[i:i + len(t)] += (.77 if k % 4 == 0 else .55) * kick
    return audio


class FocusTests(unittest.TestCase):
    def test_clocks_pickup_and_fractional_tempo(self):
        for rate in (44100, 48000):
            times = .25 + np.arange(32) * 60 / 127.4
            pcm = pulses(rate, times, 15.2)
            raw = np.column_stack((np.round(times - .01, 2), (np.arange(32) + 2) % 4 + 1))
            grid = focus.fit_normal(pcm, rate, raw, focus.legacy_pulse(pcm, rate), rate)
            self.assertEqual(grid["refinement"], "transient")
            self.assertEqual(grid["beats"][0]["bar"], 3)
            self.assertAlmostEqual(grid["bpm"], 127.4, delta=.01)
            np.testing.assert_allclose([b["us"] for b in grid["beats"]], times * 1e6,
                                       atol=2000, rtol=0)

    def test_model8_reduces_error_on_the_original_drum_program(self):
        rate = 44100
        times = .25 + np.arange(40) / 2
        audio = pulses(rate, times, 20)
        noise = np.random.default_rng(32)
        t = np.arange(round(.16 * rate)) / rate
        for sec in times[1::2]:
            i = round(sec * rate)
            audio[i:i + len(t)] += .17 * noise.normal(size=len(t)) * np.exp(-42 * t)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768
        beats, grid, info = focus.normal(pcm, rate, detect.detect)
        legacy = detect.constant_grid(beats, 20)
        self.assertEqual((len(beats), grid["count"], info["mode"]), (40, 40, "normal"))
        error = abs(grid["first"] - .25)
        print(f"Pulse baseline {legacy['first']:.6f} s, normal {grid['first']:.6f} s")
        self.assertLess(error, abs(legacy["first"] - .25))
        self.assertLess(error, .005)
        np.testing.assert_allclose([b["us"] for b in grid["beats"]], times * 1e6,
                                   atol=5000, rtol=0)

    def test_admission_and_window_clock(self):
        rate = 48000
        pulse = focus.Pulse(.5, 30., .8)
        self.assertEqual(focus.normal_window(120 * rate, rate, pulse), (28 * rate, 60 * rate))
        self.assertEqual(focus.normal_window(65 * rate, rate, pulse), (5 * rate, 60 * rate))
        self.assertEqual(focus.normal_window(30 * rate, rate, pulse), (0, 30 * rate))
        fake = lambda *_: [[.5, 2], [1., 3]]
        raw = focus.observe(np.ones(rate), rate, fake, "model8", 28 * rate)
        np.testing.assert_allclose(raw[:, 0], [28 + .5 * 44100 / rate, 28 + 44100 / rate])
        empty, grid, info = focus.normal(np.zeros(rate), rate, fake)
        self.assertEqual(len(empty), 0)
        self.assertIsNone(grid)
        self.assertIn("fallback", info)

    def test_half_beat_recovery(self):
        times = .30 + .5 * np.arange(16)
        beats = np.column_stack((times - .25, np.arange(16) % 4 + 1))
        pcm = pulses(44100, times, 8)
        grid = focus.fit_normal(pcm, 44100, beats, None, 44100)
        self.assertTrue(grid["half_beat"])
        self.assertAlmostEqual(grid["first"], .3, delta=.002)

    def test_local_tempos_run_and_ambiguous_input(self):
        rows, bpm = focus.beat_list([[.1, 3], [.6, 4], [1.1, 1]], 48000)
        self.assertEqual(rows.tolist(), [[4800, 3, 12000], [28800, 4, 12000], [52800, 1, 12000]])
        self.assertEqual(bpm, 120)
        self.assertEqual(focus.steady_run(np.r_[.1, 1 + np.arange(50) * .5]).start, 1)
        for bad in ([], [[1, 1]], [[0, 4], [0, 1]], [[0, 3], [.5, 5]]):
            with self.assertRaises(ValueError):
                focus.beat_list(bad, 44100)
        pcm = np.zeros(44100)
        grid = focus.fit_normal(pcm, 44100, [[.1, 3], [.6, 4]], None, 44100)
        self.assertEqual(grid["refinement"], "steady-interval")
        self.assertAlmostEqual(grid["first"], .1, delta=.001)
