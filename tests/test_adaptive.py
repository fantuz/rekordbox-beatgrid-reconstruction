"""Synthetic finite lists, window boundaries, MP3 headers and real decoder tests."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

import adaptive
import detect
import features
import timeline
from test_focus import pulses


class AdaptiveTests(unittest.TestCase):
    def test_coverage(self):
        for rate in (44100, 48000):
            for seconds in (0, 1, 59, 60, 61, 89, 90, 120, 150, 180, 200):
                end = 0
                for start, n in adaptive.pieces(seconds * rate, rate):
                    self.assertEqual(start, end)
                    self.assertTrue(0 < n <= rate * 60)
                    end = start + n
                self.assertEqual(end, seconds * rate)
        self.assertEqual(list(adaptive.pieces(200, 1)), [(0, 60), (60, 60), (120, 40), (160, 40)])

    def test_seam_join_duplicate_and_rotation(self):
        left = [[59.48, 3], [59.98, 4]]
        right = np.array([[60.02, 3], [60.48, 4], [60.98, 1]])
        np.testing.assert_allclose(adaptive.join(left, right), [[60.48, 1], [60.98, 2]])

    def test_gap_needs_audio_support(self):
        times = np.array([.25, .75, 1.75, 2.25, 4.75, 5.25])
        obs = np.column_stack((times, [1, 2, 4, 1, 3, 4]))
        pcm = pulses(44100, times, 6.)
        np.testing.assert_array_equal(adaptive.repair(obs, pcm, 44100), obs)
        pcm += pulses(44100, [1.25], 6.)
        repaired = adaptive.repair(obs, pcm, 44100)
        self.assertEqual(len(repaired), 7)
        self.assertEqual(repaired[2, 1], 3)
        self.assertAlmostEqual(repaired[2, 0], 1.25, delta=.002)
        np.testing.assert_array_equal(repaired[-2:], obs[-2:])

    def test_step_and_ramp_have_local_tempo_and_no_extra_tail(self):
        for periods in (np.linspace(.5, .7, 40), np.r_[np.full(20, .5), np.full(20, .7)]):
            times = .25 + np.cumsum(np.r_[0, periods])
            pcm = pulses(44100, times, 30)
            def oracle(audio, model, chunks):
                self.assertEqual((model, chunks), ("model7", 0))
                return np.column_stack((times, np.arange(len(times)) % 4 + 1))
            obs, grid, info = adaptive.dynamic(pcm, 44100, oracle)
            self.assertEqual(info["mode"], "dynamic")
            self.assertEqual(grid["count"], len(obs))
            self.assertGreater(grid["beats"][0]["bpm"] - grid["beats"][-1]["bpm"], 2800)
            np.testing.assert_allclose([b["us"] for b in grid["beats"]], times * 1e6, atol=2000, rtol=0)

    def test_auto_inspects_multiple_spans(self):
        rate = 44100
        self.assertEqual(adaptive.choose_mode(pulses(rate, np.arange(.25, 24, .5), 24), rate), "normal")
        times = np.r_[np.arange(.25, 12, .5), np.arange(12.25, 23.8, .7)]
        self.assertEqual(adaptive.choose_mode(pulses(rate, times, 24), rate), "dynamic")

    def test_two_native_windows_with_the_bundled_network(self):
        # At 64 seconds the two model windows join at exactly 32 seconds.
        # Exercise the model, the DBN and the join on a real tempo step.
        rate = 44100
        expected = np.r_[.25 + .5 * np.arange(64), 32.25 + .6 * np.arange(53)]
        pcm = pulses(rate, expected, 64)
        self.assertEqual(adaptive.choose_mode(pcm, rate), "dynamic")
        _, grid, info = adaptive.dynamic(pcm, rate, detect.detect)
        self.assertEqual(info["windows"], 2)
        actual = np.asarray([b["us"] for b in grid["beats"]]) / 1e6
        error = np.abs(expected[:, None] - actual).min(axis=1)
        matched = int((error <= .005).sum())
        print(f"Two-window 120 to 100 BPM program: {matched}/{len(expected)} "
              f"attacks within 5 ms, {len(actual)} output beats")
        self.assertGreaterEqual(matched, .95 * len(expected))
        self.assertTrue((np.diff(actual) > .25).all())
        self.assertLess(abs(len(actual) - len(expected)), 4)
        self.assertLess(max(error[62:66]), .01)
        tempos = np.array([b["bpm"] for b in grid["beats"]])
        self.assertAlmostEqual(np.median(tempos[actual < 30]), 12000, delta=10)
        self.assertAlmostEqual(np.median(tempos[actual > 34]), 10000, delta=10)

    def test_batched_fourier_preserves_last_partial_frame(self):
        x = np.random.default_rng(4).normal(size=441 * 133 + 3).astype(np.float32)
        got = features.stft_magnitude(x, 1024)
        padded = np.pad(x, (512, 512 + 441))
        hann = .5 - .5 * np.cos(2 * np.pi * np.arange(1024) / 1024)
        self.assertEqual(got.shape, (135, 512))
        for i in (0, 127, 128, 134):
            expected = np.abs(np.fft.rfft(padded[441*i:441*i + 1024] * hann)[:512])
            np.testing.assert_allclose(got[i], expected, rtol=1e-6, atol=1e-6)


def frame(tag=b"Info", channel=0):
    buf = bytearray(144 * 128000 // 44100)
    buf[:4] = bytes([255, 251, 144, channel << 6])
    buf[36:44] = tag + bytes([0, 0, 0, 1])
    return bytes(buf)


class TimelineTests(unittest.TestCase):
    def test_metadata_must_match_two_more_frames(self):
        audio = frame(b"data")
        for tag in (b"Info", b"Xing", b"VBRI"):
            self.assertEqual(timeline.leading_frame(frame(tag) + audio * 2), (1152, 44100))
        self.assertEqual(timeline.leading_frame(frame(channel=1) + audio * 3), (0, 44100))
        self.assertIsNone(timeline.leading_frame(frame() + audio))
        self.assertEqual(timeline.leading_frame(audio * 3), (0, 44100))

    def test_skip_and_lead_are_converted_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            track = Path(tmp) / "test.mp3"
            track.write_bytes(b"ID3\x04" + bytes(5) + b"\x07" + bytes(7) + frame() * 3)
            data = {"streams": [{"codec_name": "mp3", "sample_rate": "44100"}],
                    "packets": [{"side_data_list": [{"skip_samples": 1105}]}]}
            with patch.object(subprocess, "check_output", return_value=json.dumps(data)):
                self.assertEqual(timeline.origin(track, 44100, "decoder")["padding_samples"], 0)
                self.assertEqual(timeline.origin(track, 44100, "rekordbox")["padding_samples"], 2257)
                self.assertEqual(timeline.origin(track, 48000, "rekordbox")["padding_samples"],
                                 round(2257 * 48000 / 44100))
                track.write_bytes(b"unknown")
                self.assertEqual(timeline.origin(track, 44100, "rekordbox")["timing_source"],
                                 "unrecognized-mp3")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_dynamic_and_auto_file_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            pcm = pulses(48000, .25 + np.arange(20) * .5, 10)
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 48000, 0, "NONE", ""))
                stream.writeframes((pcm * 30000).astype("<i2").tobytes())
            for mode, selected, fold in (("dynamic", "dynamic", "model7"), ("auto", "normal", "model8")):
                result = detect.analyze_file(path, mode=mode, seconds=8, timebase="rekordbox")
                self.assertEqual((result["duration"], result["model"]), (8, fold))
                self.assertEqual(result["analysis"]["mode"], selected)
                self.assertEqual(result["analysis"]["timing_source"], "non-mp3")
                self.assertEqual(result["grid"]["unit"], 48000)
                self.assertGreater(result["grid"]["count"], 10)
                json.dumps(result)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_real_mp3_origin_and_bounded_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clock.mp3"
            encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
            if b"libmp3lame" not in encoders:
                self.skipTest("encoder unavailable")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=2", "-c:a", "libmp3lame", str(path)], check=True)
            with timeline.decode(path, 44100, .5, "decoder") as (original, _):
                baseline = original.copy()
            with timeline.decode(path, 44100, .5, "rekordbox") as (pcm, info):
                n = info["padding_samples"]
                self.assertGreater(info["skipped_samples"], 0)
                self.assertEqual(len(pcm), 22050)
                self.assertFalse(pcm[:n].any())
                np.testing.assert_allclose(pcm[n:], baseline[:-n], atol=1e-6)
