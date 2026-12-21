"""Check the timing gate's inputs and coverage rules without compiling Rust."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

import check_midpoints as gate


PCM = np.array([0.125, -0.25], dtype="<f4")
REF = [(250_000, 1, 12_000), (750_000, 2, 12_000)]
BEATS = [[t, i + 1, 12_000] for i, t in enumerate((0, 500_000, 1_000_000))]


def report(full=False):
    return dict(project="recordbox", mode="auto", status="identical", full=full,
                cases={f"rb{i}-sample": dict(rate=44_100, current=dict(beats=BEATS),
                                             pcm_sha256=hashlib.sha256(PCM.tobytes()).hexdigest())
                       for i in ([1, 2] if full else [1])})


def signals(recordbox, work, indices):
    for i in indices:
        yield f"rb{i}-sample", 44_100, PCM, REF, "dynamic", []


class Midpoints(unittest.TestCase):
    def run_check(self, data, *, release=True, accepted=True):
        events = [dict(accepted=accepted, before_us=0, after_us=0) for _ in REF]
        with (patch.object(gate, "compile_attack", return_value=("probe", {})),
              patch.object(gate, "native_signals", side_effect=signals) as synth,
              patch.object(gate, "timing_probe", return_value=events) as probe):
            gate.check(None, data, None, release=release)
            indices = synth.call_args.args[2]
            self.assertEqual(probe.call_count, len(indices))
            self.assertEqual(probe.call_args.args[1], [250_000, 750_000])
            return indices

    def test_release_controls_use_current_auto(self):
        self.assertEqual(self.run_check(report()), [1])
        self.assertEqual(self.run_check(report(full=True)), [1, 2])

    def test_recovery_exercises_historical_midpoints_with_current_estimator(self):
        data = dict(report(full=True), require_kick_recovery=True, status="kick-recovery")
        for case in data["cases"].values():
            case["baseline"] = case["current"]
            case["current"] = dict(beats=REF)
        self.assertEqual(self.run_check(data), [1, 2])
        for override in (dict(status="identical"), dict(full=False), dict(require_kick_recovery=False)):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "Recordbox Auto"):
                self.run_check({**data, **override})

    def test_onset_gate_still_checks_historical_kick_midpoints(self):
        data = dict(report(full=True), require_kick_recovery=True, require_onset_recovery=True,
                    status="kick-and-onset-recovery")
        for case in data["cases"].values():
            case["baseline"] = case["current"]
            case["current"] = dict(beats=REF)
        self.assertEqual(self.run_check(data), [1, 2])
        for override in (dict(status="kick-recovery"), dict(full=False), dict(require_kick_recovery=False),
                         dict(require_onset_recovery=False)):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "Recordbox Auto"):
                self.run_check({**data, **override})

    def test_dynamic_retains_its_own_controls(self):
        data = {"rb8-sample": dict(rate=44_100, reference=list(map(list, REF)),
                                   results={"rb-dynamic": dict(beats=BEATS)})}
        self.assertEqual(self.run_check(data, release=False), [8])

    def test_wrong_report_or_changed_audio_fails(self):
        for override in (dict(project="beatgrid"), dict(status="incomplete"), dict(mode="normal")):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "Recordbox Auto"):
                self.run_check({**report(), **override})
        data = report()
        data["cases"]["rb1-sample"]["pcm_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "generator drift"):
            self.run_check(data)

    def test_declines_cannot_pass_by_attaining_good_raw_timing(self):
        with self.assertRaisesRegex(ValueError, "lost timing coverage"):
            self.run_check(report(), accepted=False)


if __name__ == "__main__":
    unittest.main()
