import hashlib
import unittest

from grid_transfer.mixed_music import evaluate, score


class MixedMusicTests(unittest.TestCase):
    def setUp(self):
        self.labels = b"99\n100\n600\n1100\n"
        self.clip = dict(labels_sha256=hashlib.sha256(self.labels).hexdigest(),
                         offset_ms=100, duration_ms=1000, beats=2, split="test", pcm_sha256="x")
        self.grids = dict(recordbox=dict(pcm_sha256="x", times_us=[0, 550000]),
                          studio=dict(pcm_sha256="x", times_us=[0, 15000, 500000]))

    def run_case(self):
        return evaluate(self.clip, self.labels, self.grids)

    def test_half_open_clip_and_alignment(self):
        data = self.run_case()
        self.assertEqual(2, data["reference"])
        self.assertEqual([1, 2, 2, 2, 2, 2],
                         [s["recordbox"]["hits"] for s in data["accuracy"]])
        self.assertEqual(1, data["accuracy"][1]["studio"]["extra"])
        self.assertEqual(1, data["agreement"][0]["of_recordbox"])
        self.assertEqual(2/3, data["agreement"][0]["of_studio"])

    def test_empty_is_all_misses(self):
        self.grids["studio"]["times_us"] = []
        result = self.run_case()
        self.assertIsNone(result["agreement"][0]["of_studio"])
        self.assertEqual(2, result["accuracy"][1]["studio"]["missed"])
        self.assertEqual(0, result["accuracy"][1]["studio"]["f1"])
        self.assertEqual(1, score([0, 3], [2], 5)["hits"])

    def test_refuse_mismatches(self):
        self.grids["studio"]["pcm_sha256"] = "y"
        with self.assertRaises(ValueError):
            self.run_case()
        self.grids["studio"]["pcm_sha256"] = "x"
        self.labels += b"1200\n"
        with self.assertRaises(ValueError):
            self.run_case()

    def test_require_complete_ordered_inputs(self):
        for bad in [[1, 1], [2, 1], [True], [1.0]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.grids["studio"]["times_us"] = bad
                self.run_case()
        del self.grids["studio"]
        with self.assertRaises(ValueError):
            self.run_case()
