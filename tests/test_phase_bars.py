"""Use programmed accents as independent labels and hold finite beat times fixed."""
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import adaptive
import detect
import focus
import verify_exact
from phase_bars import refine_bars
from test_anlz import analysis_file, dat_grid, mirror
from test_focus import pulses


def fixed_grid(rate, times, bars):
    return focus.make_grid(times, bars, [12000] * len(times), rate, 120.)


class BarPhaseTests(unittest.TestCase):
    def test_opt_in_on_a_synthetic_audio_and_anlz_pair(self):
        # Inject a rotated detector output. Only the verifier sees DAT/EXT.
        rate = 44100
        times = .25 + np.arange(24) * .5
        pcm = pulses(rate, times, 12)
        labels = np.arange(len(times)) % 4 + 1
        rows = [(int(b), 12000, round(t * 1000)) for b, t in zip(labels, times)]
        observed = np.column_stack((times, (labels + 1) % 4 + 1))
        grid = fixed_grid(rate, times, observed[:, 1].astype(int))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(focus, "source_rate", return_value=rate), \
                patch.object(detect.timeline, "decode", side_effect=lambda *_: nullcontext((pcm, {}))), \
                patch.object(focus, "normal", return_value=(observed, grid, {})):
            folder = Path(tmp)
            (folder / "ANLZ.DAT").write_bytes(analysis_file(dat_grid(rows)))
            (folder / "ANLZ.EXT").write_bytes(analysis_file(mirror(0x01000002, [0] * len(rows), rows)))
            for enabled in (False, True):
                report = {}
                ok = verify_exact.compare("accent", folder, None, 60, mode="normal",
                                          report=report, bar_phase=enabled)
                self.assertEqual(ok, enabled)
                self.assertEqual(report["bar_mismatches"], 0 if enabled else 24)
                self.assertEqual(report["timing_mismatches"], 0)
                self.assertEqual("bar_phase" in report["analysis"], enabled)
                json.dumps(report, allow_nan=False)
            self.assertEqual(detect.analyze_file("test", mode="normal", bar_phase=True)["beats"],
                             observed.tolist())

    def check_phase(self, pcm, rate, grid, times, expected):
        original = deepcopy(grid)
        result, info = refine_bars(pcm, rate, grid)
        json.dumps(info, allow_nan=False)
        self.assertEqual(grid, original)
        self.assertEqual(len(result["beats"]), len(expected))
        self.assertEqual(info["supported_segments"], info["segments"])
        for i, (time, bar) in enumerate(zip(times, expected)):
            self.assertLessEqual(abs(result["beats"][i]["us"] - time * 1e6), 5000, i)
            self.assertEqual(result["beats"][i]["bar"], bar, i)
            original["beats"][i]["bar"] = int(bar)
        self.assertEqual(result, original)  # Includes every local tempo and timestamp.
        self.assertEqual(refine_bars(pcm, rate, result)[1]["changed_beats"], 0)
        return info

    def test_bundled_model_across_sample_clocks(self):
        times = .25 + np.arange(32) * 60 / 127.4
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                pcm = pulses(rate, times, 15.2)
                observed, grid, _ = focus.normal(pcm, rate, detect.detect)
                np.testing.assert_allclose(observed[:, 0], times, atol=.025, rtol=0)
                self.check_phase(pcm, rate, grid, times, np.arange(32) % 4 + 1)

    def test_bundled_model_on_both_sides_of_tempo_step_and_silence(self):
        rate = 44100
        times = np.r_[.25 + .5 * np.arange(64), 32.25 + .6 * np.arange(53)]
        for rest in (False, True):
            with self.subTest(rest=rest):
                indices = np.arange(len(times))
                if rest:
                    indices = np.delete(indices, np.s_[62:66])
                pcm = pulses(rate, times[indices], 64)
                self.assertEqual(adaptive.choose_mode(pcm, rate), "dynamic")
                observed, grid, _ = adaptive.dynamic(pcm, rate, detect.detect)
                np.testing.assert_allclose(observed[:, 0], times[indices], atol=.025, rtol=0)
                info = self.check_phase(pcm, rate, grid, times[indices], indices % 4 + 1)
                self.assertEqual(info["segments"], 2 if rest else 1)

    def test_pickup_and_three_muted_beats_keep_the_original_cycle(self):
        rate = 44100
        times = .25 + .5 * np.arange(64)
        pcm = pulses(rate, times, 32)
        # Preserve accents after a three-beat rest, as in the Studio scan.
        pcm[round(times[16] * rate):round(times[19] * rate)] = 0
        indices = np.delete(np.arange(64), np.s_[16:19])
        for cut in (0, round(.487 * rate)):
            with self.subTest(cut=cut):
                kept = indices[times[indices] >= cut / rate]
                visible = times[kept] - cut / rate
                grid = fixed_grid(rate, visible, np.arange(len(kept)) % 4 + 1)
                self.check_phase(pcm[cut:], rate, grid, visible, kept % 4 + 1)

    def test_early_pickup_and_accent_on_any_slot(self):
        rate = 48000
        times = .025 + .5 * np.arange(24)
        grid = fixed_grid(rate, times, np.arange(24) % 4 + 1)
        # The first attack lacks a full pre-onset window. Later cycles decide.
        pcm = pulses(rate, .025 + .5 * np.arange(28), 14)
        for skip in range(4):
            cut = skip * rate // 2
            self.check_phase(pcm[cut:], rate, grid, times, (np.arange(24) + skip) % 4 + 1)

    def test_short_tail_after_a_gap_keeps_its_own_labels(self):
        rate = 44100
        times = np.r_[.25 + .5 * np.arange(16), 9.25 + .5 * np.arange(5)]
        pcm = pulses(rate, times, 12)
        grid = fixed_grid(rate, times, (np.arange(len(times)) + 2) % 4 + 1)
        result, info = refine_bars(pcm, rate, grid)
        self.assertEqual((info["segments"], info["supported_segments"]), (2, 1))
        self.assertEqual(info["changed_beats"], 16)
        self.assertEqual(result["beats"][16:], grid["beats"][16:])

    def test_uncertain_accent_or_repeated_downbeat_preserves_the_list(self):
        rate = 44100
        times = .25 + .5 * np.arange(24)
        pcm = pulses(rate, times, 12)
        repeated = fixed_grid(rate, times, (np.arange(24) + 2) % 4 + 1)
        repeated["beats"][3]["bar"] = 1  # consecutive downbeats at indices 2 and 3
        grid = fixed_grid(rate, times, (np.arange(24) + 2) % 4 + 1)
        tied = pcm.copy()
        for sec in times[2::4]:
            at = round(sec * rate)
            tied[at:at + round(.16 * rate)] *= 1.4
        for audio, before in ((pcm, repeated), (tied, grid), (np.zeros_like(pcm), grid),
                              (pcm, fixed_grid(rate, times[:8], [3, 4, 1, 2] * 2))):
            original = deepcopy(before)
            result, info = refine_bars(audio, rate, before)
            self.assertEqual(result, original)
            self.assertEqual(info["reason"], "uncertain")
            self.assertEqual(info["changed_beats"], 0)
