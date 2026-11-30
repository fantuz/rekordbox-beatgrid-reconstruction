"""Prove that the local detector matches rekordbox / madmom.

Three independent checks:

1. Features: our numpy feature chain vs the 314-dim `output_1` of
   rekordbox's own TensorFlow SavedModel.
2. Network: our numpy BLSTM vs the `output_2` of the SavedModel (using the
   same features, so this isolates the network).
3. Decoder: our HMM vs madmom's DBNDownBeatTrackingProcessor on the same
   activations.

Run with a Python that has tensorflow and/or madmom installed, e.g.:

  /tmp/mmvenv/bin/python validate.py track.mp3 --seconds 60 \
      --tf "/Applications/rekordbox 7/rekordbox.app/Contents/Resources/models/detect_beat/model8"

Requested reference checks must pass for the command to exit successfully.
TensorFlow comparisons use a maximum absolute error of 1e-5 by default.
The README reports up to 5.186e-6 on the original float32 reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import hmm  # noqa: E402
from anlz import read_grid  # noqa: E402
from detect import detect  # noqa: E402
from features import load_audio, features, load_filterbanks  # noqa: E402
from network import activations  # noqa: E402


DEFAULT_TF_ATOL = 1e-5


def report(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        print(f"{name}: shape mismatch {a.shape} vs {b.shape}")
        return float("inf")
    if not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        print(f"{name}: empty or nonfinite comparison data")
        return float("inf")
    diff = np.subtract(a, b, dtype=np.float64)
    np.abs(diff, out=diff)
    maximum = diff.max()
    print(f"{name}: shape={diff.shape} max={maximum:.3e} mean={diff.mean():.3e}")
    return maximum


def _frames(tensor):
    """Accept [frames, columns] or one batch of the same matrix."""
    matrix = tensor.numpy()
    return matrix[0] if matrix.ndim == 3 and matrix.shape[0] == 1 else matrix


def check_tf(audio, model_path, atol=DEFAULT_TF_ATOL):
    try:
        import tensorflow as tf
    except ImportError:
        print("--tf requires TensorFlow")
        return False
    model = tf.saved_model.load(model_path)
    out = model.signatures["serving_default"](
        fltp=tf.constant(audio[None, :], dtype=tf.float32)
    )
    tf_features = _frames(out["output_1"])
    tf_activations = _frames(out["output_2"])

    our_features = features(audio, load_filterbanks())
    feature_error = report("features vs rekordbox SavedModel", our_features, tf_features)
    if not np.isfinite(feature_error):
        return False

    # Use the SavedModel's features for the network check, so the two checks
    # are independent.
    model_name = Path(model_path).name
    our_activations = activations(tf_features, model_name)[:, 1:3]
    network_error = report("network vs rekordbox SavedModel", our_activations, tf_activations)

    our_end_to_end = activations(our_features, model_name)[:, 1:3]
    end_to_end_error = report("full feature+network vs SavedModel", our_end_to_end, tf_activations)
    worst = max(feature_error, network_error, end_to_end_error)
    ok = np.isfinite(worst) and worst <= atol
    print(f"SavedModel comparison: max absolute error limit {atol:.3e}, passed={ok}")
    return ok


def check_madmom(activations_array):
    try:
        from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    except ImportError:
        print("--madmom requires madmom")
        return False
    processor = DBNDownBeatTrackingProcessor(
        beats_per_bar=[4], fps=100, min_bpm=70, max_bpm=180, num_tempi=60,
        transition_lambda=100, observation_lambda=16, threshold=0.05,
        correct=True,
    )
    reference = processor(activations_array[:, 1:3])
    ours = hmm.downbeat_tracking(activations_array[:, 1:3])
    print(f"madmom beats: {reference.shape}, our beats: {ours.shape}")
    if ours.shape != reference.shape:
        print("HMM check: SHAPE MISMATCH")
        return False
    error = report("HMM check", ours, reference)
    equal = error == 0
    print(f"HMM check: exact={equal}")
    return equal


def parse_pqtz(path):
    grid = read_grid(Path(path))
    return np.column_stack((grid.time_us / 1_000_000, grid.bars, grid.bpm100 / 100))


def check_pqtz(audio, dat_path, model="model8"):
    reference = parse_pqtz(dat_path)
    beats = detect(audio, model)
    for label, values in (("rekordbox PQTZ", reference), ("our beats", beats)):
        first = f", first {values[0, 0]:.3f}s" if len(values) else ""
        print(f"{label}: {len(values)} beats{first}")
    print("A manually edited grid can differ from the automatic detector.")


def detect_activations(audio, model="model8"):
    return activations(features(audio, load_filterbanks()), model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--model", default="model8", choices=("model7", "model8"))
    parser.add_argument("--tf", help="path to rekordbox's detect_beat/modelN directory")
    parser.add_argument("--tf-atol", type=float, default=DEFAULT_TF_ATOL,
                        help="maximum absolute error for TensorFlow comparisons (default: 1e-5)")
    parser.add_argument("--madmom", action="store_true")
    parser.add_argument("--pqtz", help="ANLZ.DAT with a rekordbox PQTZ grid")
    args = parser.parse_args()
    if not np.isfinite(args.tf_atol) or args.tf_atol < 0:
        parser.error("--tf-atol must be finite and nonnegative")

    audio = load_audio(args.audio)
    if args.seconds:
        audio = audio[: int(args.seconds * 44100)]
    print(f"audio: {len(audio)/44100:.1f}s")

    results = []
    if args.tf:
        results.append(check_tf(audio, args.tf, args.tf_atol))
    if args.madmom:
        act = detect_activations(audio, args.model)
        results.append(check_madmom(act))
    if args.pqtz:
        check_pqtz(audio, args.pqtz, args.model)
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
