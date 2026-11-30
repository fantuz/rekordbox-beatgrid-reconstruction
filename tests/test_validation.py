import contextlib
import io
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

import validate


class ReferenceValidationTests(unittest.TestCase):
    def cli(self, *args):
        audio = np.zeros(100, dtype=np.float32)
        with patch.object(sys, "argv", ["validate.py", "synthetic.wav", *args]), \
             patch.object(validate, "load_audio", return_value=audio), \
             contextlib.redirect_stdout(io.StringIO()):
            validate.main()

    def test_explicit_dependency_unavailable_exits_unsuccessfully(self):
        with patch.dict(sys.modules, {"tensorflow": None, "madmom": None}), \
             patch.object(validate, "detect_activations", return_value=np.zeros((2, 3))):
            self.cli()
            for args in (("--tf", "model8"), ("--madmom",)):
                with self.subTest(args=args), self.assertRaises(SystemExit) as failure:
                    self.cli(*args)
                self.assertEqual(failure.exception.code, 1)

    def test_requested_checks_all_run_and_one_failure_counts(self):
        with patch.object(validate, "check_tf", return_value=False) as tf_check, \
             patch.object(validate, "check_madmom", return_value=True) as madmom_check, \
             patch.object(validate, "detect_activations"), \
             self.assertRaises(SystemExit) as failure:
            self.cli("--tf", "model8", "--tf-atol", "0", "--madmom")
        self.assertEqual(failure.exception.code, 1)
        self.assertEqual(tf_check.call_args.args[2], 0)
        madmom_check.assert_called_once()

    def test_savedmodel_checks_all_three_stages(self):
        features = np.zeros((3, 314), dtype=np.float32)
        output = np.zeros((3, 3), dtype=np.float32)
        # The isolated network stage and the end-to-end stage run independently.
        for feature_delta, network_delta, end_delta, expected in [
            (0, 0, 0, True),
            (5.186e-6, 5.186e-6, 5.186e-6, True),
            (1.1e-5, 0, 0, False),
            (0, 1.1e-5, 0, False),
            (0, 0, 1.1e-5, False),
        ]:
            with self.subTest(deltas=(feature_delta, network_delta, end_delta)):
                ok = self.savedmodel_check(features + feature_delta, output[:, 1:],
                                           features, [output + network_delta, output + end_delta])
                self.assertEqual(ok, expected)

    def savedmodel_check(self, reference_features, reference_output, features, network_outputs):
        tf = Mock()
        outputs = {"output_1": Mock(), "output_2": Mock()}
        outputs["output_1"].numpy.return_value = reference_features
        outputs["output_2"].numpy.return_value = reference_output
        tf.saved_model.load.return_value.signatures = {"serving_default": Mock(return_value=outputs)}
        with patch.dict(sys.modules, {"tensorflow": tf}), \
             patch.object(validate, "load_filterbanks"), \
             patch.object(validate, "features", return_value=features), \
             patch.object(validate, "activations", side_effect=network_outputs), \
             contextlib.redirect_stdout(io.StringIO()):
            return validate.check_tf(np.zeros(4), "model8")

    def test_single_audio_batch_is_allowed_broadcasting_is_rejected(self):
        features = np.zeros((4, 314), dtype=np.float32)
        output = np.zeros((4, 3), dtype=np.float32)
        self.assertTrue(self.savedmodel_check(features[None], output[None, :, 1:],
                                              features, [output, output]))
        for bad_features in (features[:1], np.stack([features, features]), features[:, :1]):
            with self.subTest(shape=bad_features.shape):
                self.assertFalse(self.savedmodel_check(bad_features, output[:, 1:],
                                                       features, []))

    def test_nonfinite_empty_and_incompatible_outputs_give_no_match(self):
        for left, right in [(np.zeros((2, 1)), np.zeros((2, 2))),
                            ([], []), ([np.nan], [np.nan]), ([np.inf], [np.inf])]:
            with self.subTest(left=left), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate.report("comparison", left, right), float("inf"))

    def test_madmom_requires_matching_beat_positions_and_bar_numbers(self):
        inputs = np.array([[0.01, 0.09, 0.9], [0.09, 0.9, 0.01]])
        beats = np.array([[0.0, 1.0], [0.5, 2.0]])
        downbeats = Mock()
        downbeats.DBNDownBeatTrackingProcessor.return_value.return_value = beats
        for actual, ok in ((beats, True), (beats + [0.001, 0], False),
                           (beats + [0, 1], False), (beats[:1], False)):
            with self.subTest(actual=actual), \
                 patch.dict(sys.modules, {"madmom.features.downbeats": downbeats}), \
                 patch.object(validate.hmm, "downbeat_tracking", return_value=actual), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate.check_madmom(inputs), ok)
        received = downbeats.DBNDownBeatTrackingProcessor.return_value.call_args.args[0]
        np.testing.assert_array_equal(received, inputs[:, 1:3])


if __name__ == "__main__":
    unittest.main()
