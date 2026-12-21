"""Evaluate paired Recordbox and Studio markers against expert Salsa beat labels."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


MANIFEST = Path(__file__).with_name("salsa.json")
ENGINES = ("recordbox", "studio")


def ordered(values):
    if (not isinstance(values, list)
            or any(type(t) is not int for t in values)
            or any(b <= a for a, b in zip(values, values[1:]))):
        raise ValueError("Expected strictly increasing integer timestamps")
    return values


def hits(left, right, tolerance):
    """Each marker may take part in only one ordered match."""
    i = j = count = 0
    while i < len(left) and j < len(right):
        delta = left[i] - right[j]
        if abs(delta) <= tolerance:
            count += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return count


def score(reference, markers, tolerance):
    matched = hits(reference, markers, tolerance)
    total = len(reference) + len(markers)
    return dict(hits=matched, missed=len(reference) - matched, extra=len(markers) - matched,
                f1=2 * matched / total if total else None)


def evaluate(clip, labels, measurements):
    if hashlib.sha256(labels).hexdigest() != clip["labels_sha256"]:
        raise ValueError("Unexpected label file")
    if set(measurements) != set(ENGINES):
        raise ValueError("Need both engines for this fragment")
    grids = {}
    for engine, result in measurements.items():
        if result["pcm_sha256"] != clip["pcm_sha256"]:
            raise ValueError(f"{engine} used a different input")
        grids[engine] = ordered(result["times_us"])

    # Keep all predictions, including pickups and markers beyond the last beat.
    # Fix the clip's membership before testing sensitivity to alignment.
    full = ordered([int(t) for t in labels.splitlines()])
    ref = [(t - clip["offset_ms"]) * 1000 for t in full
           if 0 <= t - clip["offset_ms"] < clip["duration_ms"]]
    if len(ref) != clip["beats"] or not ref:
        raise ValueError("Unexpected annotation count")
    result = dict(split=clip["split"], reference=len(ref),
                  markers={k: len(v) for k, v in grids.items()}, accuracy=[], agreement=[])
    a, b = (grids[key] for key in ENGINES)
    for ms in (50, 70):
        matched = hits(a, b, ms * 1000)
        result["agreement"].append(dict(tolerance_ms=ms, pairs=matched,
                                        of_recordbox=matched / len(a) if a else None,
                                        of_studio=matched / len(b) if b else None))
        for shift in (-20, 0, 20):
            moved = [t + shift * 1000 for t in ref]
            result["accuracy"].append(dict(
                tolerance_ms=ms, label_shift_ms=shift,
                **{key: score(moved, grid, ms * 1000) for key, grid in grids.items()}))
    return result


def compare(labels_zip, markers):
    cases = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if set(markers) != set(cases):
        raise ValueError("Expected all six fragments, keyed by ID")
    with ZipFile(labels_zip) as labels:
        return {key: evaluate(clip, labels.read(f"{key}.txt"), markers[key])
                for key, clip in cases.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_zip", type=Path)
    parser.add_argument("markers", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.labels_zip, json.loads(args.markers.read_bytes())), indent=2))
