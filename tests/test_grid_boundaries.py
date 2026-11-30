"""Regressions for phase wrapping and native beat-grid timestamp limits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import detect
import writer
from anlz import read_grid
from test_anlz import analysis_file, dat_grid, mirror


class BarPhaseTests(unittest.TestCase):
    def test_exact_period_intercept_preserves_the_beat_at_zero(self):
        # The first detection corresponds to beat 1 at 0.5 s. Extrapolation
        # across the preceding half-second should produce beat 4 at sample 0.
        for length in (4, 8, 16, 256):
            i = np.arange(length)
            times = 0.5 - detect.FOCUS_OFFSET + i * 0.5
            beats = np.column_stack((times, i % 4 + 1))
            with self.subTest(detections=length):
                grid = detect.constant_grid(beats, duration=length * 0.5)
                self.assertEqual(grid["count"], length + 1)
                self.assertEqual(grid["beats"][0], {"bar": 4, "bpm": 12000, "us": 0})
                self.assertEqual(grid["beats"][1], {"bar": 1, "bpm": 12000, "us": 500000})

    def test_one_sample_before_the_period_remains_the_first_beat(self):
        rate = 44100
        first_sample = rate // 2 - 1
        times = first_sample / rate - detect.FOCUS_OFFSET + np.arange(8) * 0.5
        beats = np.column_stack((times, np.arange(8) % 4 + 1))
        grid = detect.constant_grid(beats, duration=4)
        self.assertEqual(grid["beats"][0],
                         {"bar": 1, "bpm": 12000, "us": first_sample * 1_000_000 // rate})

    def test_subsample_wrap_preserves_later_half_sample_rounding(self):
        # 128 BPM spans 20671 + 7/8 samples. Starting 1/4 of a sample
        # before zero gives a beat at sample 0 and beat 4 at sample 62015.
        rate = 44100
        period = 60 / 128
        phase = period - 0.25 / rate
        times = phase - detect.FOCUS_OFFSET + np.arange(4) * period
        observations = np.column_stack((times, np.arange(4) % 4 + 1))
        grid = detect.constant_grid(observations, duration=2, bpm=128, phase=phase)
        samples = [(165375 * index + 2) // 8 for index in range(5)]
        self.assertEqual([b["us"] for b in grid["beats"]],
                         [sample * 1_000_000 // rate for sample in samples])

    def test_tied_bar_votes_follow_the_first_observation(self):
        # These labels imply phases 3, 2, 2 and 3 for the first grid point.
        beats = np.column_stack((0.125 + np.arange(4) * 0.5, [3, 3, 4, 2]))
        grid = detect.constant_grid(beats, duration=2, bpm=120)
        self.assertEqual([b["bar"] for b in grid["beats"]], [3, 4, 1, 2])


class NativeTimestampTests(unittest.TestCase):
    def test_long_grid_round_trips_both_clocks_and_wrapping_checksum(self):
        # Fifty minutes at 120 BPM crosses 2^32 in the mirror checksum while
        # every individual timestamp is well inside the DAT's u32 ms range.
        with tempfile.TemporaryDirectory() as tmp:
            dat = Path(tmp) / "ANLZ.DAT"
            ext = Path(tmp) / "ANLZ.EXT"
            for rate in (11025, 44100):
                with self.subTest(rate=rate):
                    samples = [rate * (2 * i + 1) // 4 + i % 3 for i in range(6000)]
                    expected_us = [sample * 1_000_000 // rate for sample in samples]
                    encoded = writer.encode_timestamps(np.array(samples, dtype=np.int64), rate)
                    ms, fractions = writer.split_microseconds(encoded)
                    entries = [(i % 4 + 1, 12000, int(time)) for i, time in enumerate(ms)]
                    self.assertGreater(sum(map(sum, entries)), 2**32)
                    dat.write_bytes(analysis_file(dat_grid(entries)))
                    ext.write_bytes(analysis_file(mirror(0x01000002, fractions, entries)))
                    result = read_grid(dat, ext)
                    self.assertEqual(result.resolution_us, 1)
                    np.testing.assert_array_equal(result.time_us, expected_us)
                    np.testing.assert_array_equal(result.bars, np.arange(6000) % 4 + 1)
                    np.testing.assert_array_equal(result.bpm100, np.full(6000, 12000))

    def test_interior_edit_cannot_borrow_microseconds_from_an_older_mirror(self):
        old = [(1, 12800, 100), (2, 12775, 569), (3, 12740, 1039)]
        edited = [old[0], (2, 12775, 570), old[-1]]
        with tempfile.TemporaryDirectory() as tmp:
            dat = Path(tmp) / "ANLZ.DAT"
            ext = Path(tmp) / "ANLZ.EXT"
            dat.write_bytes(analysis_file(dat_grid(edited)))
            ext.write_bytes(analysis_file(mirror(0x02000002, [0, 501, 999], old)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_grid(dat, ext)


if __name__ == "__main__":
    unittest.main()
