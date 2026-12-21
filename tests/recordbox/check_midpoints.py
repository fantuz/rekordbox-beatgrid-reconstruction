"""Replay Recordbox's B timing function on known Dynamic and Auto timing controls."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from groove_compare import compile_attack, timing_probe, compare_errors
from programs import native_signals


def check(recordbox, data, work, *, release=False):
    if release:
        recovered = data.get("require_kick_recovery", False)
        onsets = data.get("require_onset_recovery", False)
        expected = "kick-recovery" if recovered else "identical"
        if onsets:
            expected = "kick-and-onset-recovery"
        if (data.get("project") != "recordbox" or data.get("mode") != "auto"
                or data.get("status") != expected or (onsets and not recovered)
                or (recovered and not data.get("full"))):
            raise ValueError("Expected a passing Recordbox Auto release report")
        # Repaired Auto markers already sit on kicks. Exercise the current
        # B estimator on the historical offbeats, keeping the same targets.
        side = "baseline" if recovered else "current"
        indices = [1, 2] if data["full"] else [1]
        cases = data["cases"]
    else:
        cases = data
        indices = [i for i in (1, 2, 8) if any(k.startswith(f"rb{i}-") for k in cases)]
        if not indices:
            raise ValueError("No Dynamic timing controls in this suite")
    probe, _ = compile_attack(recordbox, work)
    for name, rate, pcm, ref, _, _ in native_signals(recordbox, work, indices):
        case = cases[name]
        if release:
            digest = hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest()
            matches = case["pcm_sha256"] == digest
            rows = case[side]["beats"]
        else:
            matches = case["reference"] == list(map(list, ref))
            rows = case["results"]["rb-dynamic"]["beats"]
        if case["rate"] != rate or not matches:
            raise ValueError(f"{name} generator drift")
        markers = [b[0] for b in rows]
        mid = [(a + b) / 2 for a, b in zip(markers, markers[1:])]
        events = timing_probe(probe, mid, [r[0] for r in ref], rate, pcm)
        summary = compare_errors(events)
        print(name, len(mid), "candidate midpoints", summary, flush=True)
        # This tests localization only, without selecting B or editing the grid.
        # The final marker has no midpoint and endpoints can differ by one.
        if (len(mid) < len(ref) - 2 or len(events) != len(mid)
                or summary["accepted"] < .98 * len(mid)
                or summary["after"]["hits5"] < .98 * len(mid)
                or summary["after"]["hits50"] != len(mid)
                or summary["after"]["hits5"] < summary["before"]["hits5"]):
            raise ValueError(f"{name} lost timing coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordbox", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--release", action="store_true",
                        help="check B localization on the offbeat Auto controls in release-gate.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check(args.recordbox.resolve(), json.loads(args.comparison.read_text()), Path(folder),
              release=args.release)
