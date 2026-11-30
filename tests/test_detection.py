import unittest
from unittest.mock import patch

import numpy as np

import detect
import hmm
from features import HOP


class GridTests(unittest.TestCase):
    def test_fractional_tempo_and_pickup(self):
        indices = np.arange(24)
        times = 0.075 + indices * 60 / 127.4
        for first_bar in (1, 2, 3, 4):
            detections = np.column_stack((times, (indices + first_bar - 1) % 4 + 1))
            grid = detect.constant_grid(detections, 12)
            self.assertEqual(grid["bpm"], 127.4)
            self.assertEqual({b["bpm"] for b in grid["beats"]}, {12740})
            self.assertEqual([b["bar"] for b in grid["beats"][:24]], detections[:, 1].tolist())
            np.testing.assert_allclose([b["us"] / 1e6 for b in grid["beats"][:24]],
                                       times + detect.FOCUS_OFFSET, atol=1 / 44100, rtol=0)

    def test_late_detections_vote_on_extrapolated_bars(self):
        i = np.arange(16)
        # The first detection corresponds to generated beat index 3, and is
        # the only observation whose bar label contradicts the others.
        labels = (i + 2) % 4 + 1
        labels[0] = 1
        beats = np.column_stack((1.75 + i * 0.5, labels))
        grid = detect.constant_grid(beats, 10)
        self.assertEqual([b["bar"] for b in grid["beats"][:5]], [4, 1, 2, 3, 4])
        overridden = detect.constant_grid(beats, 10, bpm=120, phase=0.3011)
        self.assertEqual(grid["beats"], overridden["beats"])

    def test_stated_tempo_keeps_period_before_centibpm_quantization(self):
        bpm = 125.123
        times = 0.1 + np.arange(200) * 60 / bpm
        detections = np.column_stack((times, np.arange(200) % 4 + 1))
        grid = detect.constant_grid(detections, 100, bpm=bpm)
        self.assertEqual(grid["bpm"], 125.12)
        self.assertAlmostEqual(grid["beats"][199]["us"] / 1e6,
                               times[-1] + detect.FOCUS_OFFSET, delta=1 / 44100)

    def test_insufficient_or_invalid_detections(self):
        for beats in ([], [[0.1, 4]], [[0.1, 1], [0.1, 2]],
                      [[0, 5], [0.5, 1]], [[0, 3], [float("nan"), 4]]):
            with self.subTest(beats=beats), self.assertRaises(ValueError):
                detect.constant_grid(beats, 1)
        empty = detect.constant_grid(np.array([[0.25, 2]]), 0, bpm=120)
        self.assertEqual((empty["count"], empty["first"]), (0, None))


class ActivationTests(unittest.TestCase):
    def test_default_and_unchunked_paths_pass_only_two_network_columns(self):
        signal = np.zeros(10000, dtype=np.float32)
        raw = detect.activations(detect.features(signal, detect.load_filterbanks()), "model8")
        self.assertEqual(raw.shape[1], 3)
        for chunk in (60, 0):
            got = detect.detect_activations(signal, chunk_seconds=chunk)
            np.testing.assert_array_equal(got, raw[:, 1:3])

    def test_short_chunks_and_tail_share_the_whole_track_frame_clock(self):
        signal = np.arange(7 * HOP + 123)
        def frames(piece, _banks):
            return piece[0] + np.arange((len(piece) + HOP - 1) // HOP + 1) * HOP
        def columns(samples, _model):
            return np.column_stack((np.zeros(len(samples)), samples, samples + 1))
        with patch.object(detect, "features", frames), patch.object(detect, "activations", columns):
            whole = detect.detect_activations(signal, chunk_seconds=0)
            for chunk, overlap in [(0.03, None), (0.032, 0), (0.033, 0.032)]:
                with self.subTest(chunk=chunk, overlap=overlap):
                    got = detect.detect_activations(signal, chunk_seconds=chunk, overlap_seconds=overlap)
                    np.testing.assert_array_equal(got, whole)
            for overlap in (0.03, 0.1, -1):
                with self.assertRaises(ValueError):
                    detect.detect_activations(signal, chunk_seconds=0.03, overlap_seconds=overlap)

    def test_decoder_input_and_first_frame_threshold(self):
        with self.assertRaisesRegex(ValueError, "two activation columns"):
            hmm.downbeat_tracking(np.zeros((10, 3)))
        a = np.array([[0.9, 0.02], [0, 0]], dtype=np.float32)
        cropped, first = hmm.threshold_activations(a, 0.05)
        np.testing.assert_array_equal(cropped, a[:1])
        self.assertEqual(first, 0)


if __name__ == "__main__":
    unittest.main()
