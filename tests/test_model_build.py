import contextlib
import hashlib
import io
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import fetch_models as build


class ModelBuildTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.cache = self.out / "downbeats_blstm_7.pkl"
        self.weights = self.out / "model7_weights.npz"
        self.payload = pickle.dumps(7, protocol=2)
        digest = hashlib.sha256(self.payload).hexdigest()
        self.enterContext(patch.dict(build.FOLD_SHA256, {7: digest}))
        self.enterContext(patch.object(build, "MODEL_SIZE", len(self.payload)))
        self.enterContext(patch.object(sys, "argv", ["fetch_models.py", "--folds", "7",
                                                      "--out", str(self.out)]))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_verified_download_and_offline_rebuild(self):
        with patch.object(build, "convert", side_effect=lambda value: {"fold": np.array(value)}):
            with patch.object(build.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)) as fetch:
                build.main()
                fetch.assert_called_once_with(f"{build.BASE}/downbeats_blstm_7.pkl", timeout=30)
            self.assertEqual(self.cache.read_bytes(), self.payload)
            with patch.object(build.urllib.request, "urlopen", side_effect=AssertionError):
                build.main()
        with np.load(self.weights, allow_pickle=False) as saved:
            self.assertEqual(saved["fold"].item(), 7)

    def test_mismatched_download_or_cache_is_rejected_before_decoding(self):
        wrong = pickle.dumps(8, protocol=2)
        self.assertEqual(len(wrong), len(self.payload))
        with patch.object(build, "_Unpickler", side_effect=AssertionError):
            with patch.object(build.urllib.request, "urlopen", return_value=io.BytesIO(wrong)):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    build.main()
            self.assertEqual(list(self.out.iterdir()), [])
            self.cache.write_bytes(wrong)
            self.weights.write_bytes(b"previous")
            with patch.object(build.urllib.request, "urlopen", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    build.main()
            self.assertEqual(self.weights.read_bytes(), b"previous")

    def test_failed_conversion_write_preserves_previous_archive(self):
        self.cache.write_bytes(self.payload)
        self.weights.write_bytes(b"previous")
        def interrupted(stream, **kwargs):
            stream.write(b"partial")
            raise OSError("interrupted")
        with patch.object(build, "convert", return_value={}):
            with patch.object(np, "savez_compressed", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    build.main()
        self.assertEqual(self.weights.read_bytes(), b"previous")
        self.assertEqual(set(self.out.iterdir()), {self.cache, self.weights})

    @unittest.skipUnless(os.name == "posix", "Unix file permission bits")
    def test_refresh_keeps_shared_archive_permissions(self):
        self.weights.write_bytes(b"previous")
        self.weights.chmod(0o640)
        self.cache.write_bytes(self.payload)
        with patch.object(build, "convert", return_value={"fold": np.array(7)}):
            build.main()
        self.assertEqual(self.weights.stat().st_mode & 0o777, 0o640)


class BundledModelTests(unittest.TestCase):
    def test_bundled_tensors_match_pinned_upstream_conversion(self):
        # Hash names, shapes and little-endian float32 values in name order so
        # NumPy and ZIP container metadata do not affect reproducibility.
        expected = {
            7: "927c670d553caa8f6f1070c0ce4b05e75d3de4282b56f1d4152973fad5d4e735",
            8: "633ffdda042bda0bd2c4f02de63b9a9528ead7a4f134ec8b853a1c7d7b7c33f7",
        }
        models = Path(build.__file__).parent / "models"
        for fold, digest in expected.items():
            with self.subTest(fold=fold), np.load(models / f"model{fold}_weights.npz",
                                                  allow_pickle=False) as tensors:
                h = hashlib.sha256()
                self.assertEqual(len(tensors.files), 38)
                for name in sorted(tensors.files):
                    value = tensors[name]
                    self.assertEqual(value.dtype, np.dtype("<f4"))
                    h.update(name.encode() + b"\0")
                    h.update(str(value.shape).encode("ascii") + b"\0")
                    h.update(value.tobytes())
                self.assertEqual(h.hexdigest(), digest)
