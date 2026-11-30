"""Download madmom's public downbeat models and convert them to the npz layout
used by network.py.

The models are CC BY-NC-SA 4.0 (CPJKU/madmom_models), not BSD. They are stored
separately from the MIT-licensed code; see models/README.md.

Usage:
  python fetch_models.py [--folds 7 8] [--out models]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pickle
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
try:
    from numpy._core.multiarray import _reconstruct
except ImportError:  # NumPy 1.x
    from numpy.core.multiarray import _reconstruct

REVISION = "7e3dc1b0cad499792767074d03c38b194b9b0a79"
BASE = f"https://raw.githubusercontent.com/CPJKU/madmom_models/{REVISION}/downbeats/2016"
MODEL_SIZE = 409619  # bytes in each pinned BLSTM fold
FOLD_SHA256 = {
    1: "b02c4b8aa963069449422fd5cc55bd4077105fe268b0d83036b7d68b5520f38d",
    2: "6fa9d138ed84bed14ab5ef6f81f3a7e1a125ff8c571a255f6ce91ccf93390eee",
    3: "adf6a3e3bf345a9172e8252a511dae28622afe26ee653354c0d4c9e37de8f89a",
    4: "a4f9a09b1588ca74b0157251364650d3fe81e383019b5986941415e08b37fcde",
    5: "e40aea9b8221babaf14a9211a48dccc3ebcecdf8bcd6d62d60f0949445de9bb6",
    6: "89b6854c5d6b2381687731aedc9bce6c84894021d1c2eeb60d161cefe997d68c",
    7: "371a319a66d32bee6ab8d4a15f6ae9e4ee22ff97b4276736bab93d9a994c06c1",
    8: "a0d20e1922872a3e5b74df451d8b5701de6ca88d9f5739f313fb2991d7a84c77",
}
LAYERS = (21, 22, 23)


class _Stub:
    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self.__dict__["_state"] = state


_CLASSES = {}


def _find_class(module, name):
    if module == "numpy.core.multiarray" and name == "_reconstruct":
        return _reconstruct
    if module == "numpy" and name == "ndarray":
        return np.ndarray
    if module == "numpy" and name == "dtype":
        return np.dtype
    key = (module, name)
    if key not in _CLASSES:
        _CLASSES[key] = type(name, (_Stub,), {})
    return _CLASSES[key]


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _find_class(module, name)


def _verified_model(data: bytes, fold: int | None):
    digest = hashlib.sha256(data).hexdigest()
    expected = FOLD_SHA256.values() if fold is None else (FOLD_SHA256[fold],)
    if len(data) != MODEL_SIZE or digest not in expected:
        raise ValueError(f"downbeat model SHA-256 mismatch (got {digest})")
    return _Unpickler(io.BytesIO(data), encoding="latin1").load()


def load_madmom_model(path: Path, fold: int | None = None):
    with path.open("rb") as fh:
        return _verified_model(fh.read(MODEL_SIZE + 1), fold)


@contextmanager
def _atomic_output(path: Path):
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        with temp_path.open("wb") as tmp:
            yield tmp
        try:
            temp_path.chmod(path.stat().st_mode & 0o777)
        except FileNotFoundError:
            pass  # A new archive already has the caller's normal creation mode.
        temp_path.replace(path)


def convert(net) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    bidis = [l for l in net.layers if type(l).__name__ == "BidirectionalLayer"]
    feeds = [l for l in net.layers if type(l).__name__ == "FeedForwardLayer"]
    if len(bidis) != 3 or len(feeds) != 1:
        raise SystemExit(f"unexpected model layout: {[type(l).__name__ for l in net.layers]}")
    for layer_index, layer in zip(LAYERS, bidis):
        for direction in ("forward", "backward"):
            lstm = getattr(layer, "fwd_layer" if direction == "forward" else "bwd_layer")
            gates = [lstm.input_gate, lstm.forget_gate, lstm.cell, lstm.output_gate]
            base = (
                f"bidirectional_{layer_index}/{direction}_rnn_{layer_index}"
                f"/peephole_lstm_cell_{layer_index}"
            )
            out[f"{base}/kernel"] = np.concatenate(
                [g.weights for g in gates], axis=1
            ).astype(np.float32)
            out[f"{base}/recurrent_kernel"] = np.concatenate(
                [g.recurrent_weights for g in gates], axis=1
            ).astype(np.float32)
            out[f"{base}/bias"] = np.concatenate(
                [g.bias for g in gates]
            ).astype(np.float32)
            for name, gate in (
                ("input", lstm.input_gate),
                ("forget", lstm.forget_gate),
                ("output", lstm.output_gate),
            ):
                out[f"{base}/{name}_gate_peephole_weights"] = np.asarray(
                    gate.peephole_weights, dtype=np.float32
                )
    out["dense_7/kernel"] = np.asarray(feeds[0].weights, dtype=np.float32)
    out["dense_7/bias"] = np.asarray(feeds[0].bias, dtype=np.float32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, choices=FOLD_SHA256, nargs="+", default=[7, 8])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "models")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        url = f"{BASE}/downbeats_blstm_{fold}.pkl"
        target = args.out / f"downbeats_blstm_{fold}.pkl"
        if target.exists():
            net = load_madmom_model(target, fold)
        else:
            print(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(MODEL_SIZE + 1)
            net = _verified_model(data, fold)
            with _atomic_output(target) as fh:
                fh.write(data)
        weights = convert(net)
        out = args.out / f"model{fold}_weights.npz"
        with _atomic_output(out) as fh:
            np.savez_compressed(fh, **weights)
        print(f"wrote {out} ({len(weights)} tensors)")


if __name__ == "__main__":
    main()
