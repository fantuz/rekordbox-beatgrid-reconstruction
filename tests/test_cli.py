"""Exercise the documented file-to-JSON command from outside the checkout."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np


DETECT = Path(__file__).resolve().parents[1] / "detect.py"


@unittest.skipUnless(shutil.which("ffmpeg"), "the audio CLI requires ffmpeg")
class DetectCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def analyze(self, audio_name, *options):
        run = subprocess.run(
            [sys.executable, str(DETECT), audio_name, "--grid", "--json", "beats.json", *options],
            cwd=self.folder, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        summary, end = json.JSONDecoder().raw_decode(run.stdout)
        self.assertEqual(run.stdout[end:].strip(), "wrote beats.json")
        result = json.loads((self.folder / "beats.json").read_text(encoding="utf-8"))
        for field in ("model", "duration", "count", "first", "last", "beats_per_bar"):
            self.assertEqual(summary[field], result[field], field)
        if "grid" in result:
            self.assertEqual(summary["grid"], {k: v for k, v in result["grid"].items() if k != "beats"})
        return result

    def test_resampled_stereo_audio_chunks_and_json_grid(self):
        # The CLI must decode stereo 48 kHz PCM to the model's mono 44.1 kHz clock.
        rate = 48000
        t = np.arange(12 * rate) / rate
        beat = np.floor((t - 0.25) * 2).astype(int)
        age = np.remainder(t - 0.25, 0.5)
        kick = np.sin(2 * np.pi * (62 * age + 2 * (1 - np.exp(-45 * age)))) * np.exp(-29 * age)
        snare = np.random.default_rng(32).normal(size=len(t)) * np.exp(-42 * age)
        mix = np.where((beat >= 0) & (age < 0.16),
                       np.where(beat % 4 == 0, 0.77, 0.55) * kick + (beat % 2) * 0.17 * snare, 0)
        stereo = np.column_stack((mix, 0.65 * mix))
        source = self.folder / "Étude 120.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((2, 2, rate, 0, "NONE", ""))
            wav.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())

        result = self.analyze(source.name, "--model", "model7", "--seconds", "8", "--chunk-seconds", "2")
        self.assertEqual((result["model"], result["duration"], result["beats_per_bar"]), ("model7", 8, 4))
        self.assertEqual(result["count"], 16)
        times, bars = np.asarray(result["beats"]).T
        np.testing.assert_allclose(times, 0.25 + np.arange(16) / 2, atol=0.02, rtol=0)
        self.assertEqual((result["first"], result["last"]), (times[0], times[-1]))
        self.assertIn(bars[0], (1, 2, 3, 4))
        np.testing.assert_array_equal(bars, (bars[0] - 1 + np.arange(16)) % 4 + 1)

        grid = result["grid"]
        self.assertAlmostEqual(grid["bpm"], 120, delta=0.1)
        self.assertEqual(grid["count"], 16)
        self.assertEqual([b["bar"] for b in grid["beats"]], bars.tolist())
        self.assertEqual({b["bpm"] for b in grid["beats"]}, {round(100 * grid["bpm"])})
        microseconds = [b["us"] for b in grid["beats"]]
        self.assertTrue(all(isinstance(value, int) for value in microseconds))
        self.assertAlmostEqual(grid["first"], microseconds[0] / 1_000_000)
        np.testing.assert_allclose(np.diff(microseconds), 500000, atol=1000, rtol=0)

        trial = self.analyze(source.name, "--model", "model7", "--seconds", "8",
                             "--chunk-seconds", "2", "--refine-bars", "--refine-pulses")
        self.assertNotIn("pulse_phase", result["analysis"])
        self.assertFalse(trial["analysis"]["pulse_phase"]["changed"])
        self.assertNotIn("bar_phase", result["analysis"])
        self.assertIn("bar_phase", trial["analysis"])
        self.assertEqual(trial["beats"], result["beats"])
        self.assertEqual([(row["us"], row["bpm"]) for row in trial["grid"]["beats"]],
                         [(row["us"], row["bpm"]) for row in grid["beats"]])

    def test_silence_reports_empty_beats(self):
        source = self.folder / "silence.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(bytes(2 * 44100))
        result = self.analyze(source.name)
        self.assertEqual((result["count"], result["first"], result["last"], result["beats"]), (0, None, None, []))
        self.assertNotIn("grid", result)


if __name__ == "__main__":
    unittest.main()
