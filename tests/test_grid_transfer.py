import csv
import json
import tempfile
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from grid_transfer import paired, pulse_effects
from grid_transfer.selection import bass, peaks, select


class TestSelection(unittest.TestCase):
    def test_silence_and_tie_keep_python(self):
        grid = [(250000, 1, 12000), (750000, 2, 12000)]
        candidates = {"classic": grid, "python": grid}
        silence = peaks(*bass(np.zeros(44100), 44100))
        self.assertEqual(select(silence, candidates, "python")[0], "python")
        evidence = (np.array([.25, .75]), np.ones(2))
        self.assertEqual(select(evidence, candidates, "python")[0], "python")

    def test_missing_baseline_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            select((np.array([]), np.array([])), {"python": []}, "python")

    def test_distinguish_pulse_and_half_beat(self):
        times = np.arange(20) * .5
        grid = [(int(t * 1e6), 1, 12000) for t in times]
        alt = [(t + 250000, b, v) for t, b, v in grid]
        best, scores = select((times, np.ones(len(times))),
                              {"classic": grid, "python": alt}, "python")
        self.assertEqual(best, "classic")
        self.assertEqual(scores, {"classic": 1., "python": 0.})


class TestEffects(unittest.TestCase):
    def test_new_pulse_reports_separate_hat_matches_from_bar_accuracy(self):
        case = dict(reference=[[250000, 1, 12000], [750000, 2, 12000]],
                    hat_times_us=[500000, 1000000])
        before = pulse_effects.score(case, [[500000, 1, 12000], [1000000, 2, 12000]])
        trial = pulse_effects.score(case, [[250004, 3, 12000], [750002, 4, 12000]])
        self.assertEqual((before.hits5, before.hats50, before.bars), (0, 2, {}))
        self.assertEqual((trial.hits5, trial.hats50, trial.bars), (2, 0, {0: False, 1: False}))
        with self.assertRaises(ValueError):
            pulse_effects.score(case, [[750000, 3, 12000], [250000, 4, 12000]])

    def test_half_and_double_pulse(self):
        perfect = paired.Score(100, 100, 100, 100, 100, 0)
        half = paired.Score(100, 50, 50, 50, 100, 0)
        double = paired.Score(100, 200, 100, 100, 100, 100)
        self.assertEqual(perfect.f1(5), 1)
        self.assertEqual(half.f1(5), Fraction(2, 3))
        self.assertEqual(double.f1(50), half.f1(50))

    def test_invalid_scores(self):
        for bad in [(4, 4, 4, 3, 4, 0), (4, 4, 4, 4, 4, 1), (2, 0, 0, 0, 2, 0)]:
            with self.assertRaises(ValueError):
                paired.Score(*bad)

    def test_sign_flip_ties_and_direction(self):
        self.assertEqual(paired.exact_p([0, 0]), 1)
        self.assertEqual(paired.exact_p([1, -1, 0]), 1)
        self.assertEqual(paired.exact_p([1, 3, 2, 8, 0, 0]), Fraction(1, 8))
        self.assertEqual(paired.exact_p([-1, -3, -2, -8]), Fraction(1, 8))
        self.assertEqual(paired.exact_p([1, 1, -1, 3]), Fraction(1, 2))

    def test_resample_constant(self):
        self.assertEqual(paired.resample([0.5, 0.5]), (50, 50))

    def test_holm_preserves_order(self):
        self.assertEqual(paired.holm([0.5, 0.125, 0.25, 1]), [1, 0.5, 0.75, 1])


class TestInput(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.score = dict(reference=4, output=4, hits5=3, hits50=4, hats=3, hats50=0)
        self.cases = {f"rb{i}-test": {"results": {
            key.replace("-model", "-dynamic"): {"score": self.score}
            for key in paired.ENGINES}} for i in range(10)}

    def test_formats_agree(self):
        csv_file = self.root / "a.csv"
        json_file = self.root / "a.json"
        zip_file = self.root / "b.zip"
        log_file = self.root / "a.log"
        json_file.write_text(json.dumps(dict(list(self.cases.items())[:5])))
        with zipfile.ZipFile(zip_file, "w") as archive:
            archive.writestr("grid-comparison.json", json.dumps(dict(list(self.cases.items())[5:])))
        with csv_file.open("w", newline="") as stream, log_file.open("w") as log:
            writer = csv.DictWriter(stream, fieldnames=["track", "mode", "direction", *self.score])
            writer.writeheader()
            for name, case in self.cases.items():
                for mode in case["results"]:
                    writer.writerow(dict(track=name, mode=mode, direction="kicks", **self.score))
                    writer.writerow(dict(track=name, mode=mode, direction="rb_to_py"))
                    log.write(f"2026-12-13T20:30:10Z {name} {mode} ['ported=true'] 455.05 {self.score}\n")
        baseline = paired.load([csv_file])
        self.assertEqual(paired.load([log_file]), baseline)
        self.assertEqual(paired.load([json_file, zip_file]), baseline)
        self.assertEqual(len(baseline), 10)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired.load([csv_file, csv_file])
        with self.assertRaisesRegex(ValueError, "ten native"):
            paired.load([zip_file])

    def test_abort_on_timeout(self):
        self.cases["rb2-test"]["results"]["rb-dynamic"] = {"status": "timeout"}
        file = self.root / "timeout.json"
        file.write_text(json.dumps(self.cases))
        with self.assertRaisesRegex(ValueError, "Missing scores"):
            paired.load([file])

    def test_report_distinguishes_timing_and_recovery(self):
        self.cases["rb2-test"]["results"]["rb-refined"] = {"score": dict(self.score, hits5=4)}
        file = self.root / "sample.json"
        file.write_text(json.dumps(self.cases))
        report = paired.report(paired.load([file]))
        self.assertIn("Refined vs Standard | +2.50", report)
        self.assertIn("by +1 at 5 ms and +0 at 50 ms", report)


if __name__ == "__main__":
    unittest.main()

