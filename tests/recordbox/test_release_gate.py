"""Exercise the release gate without building probes or running a network."""
from pathlib import Path
import struct
import tempfile
import unittest

from compare import score_program
from release_gate import KICK_RECOVERY, ONSET_RECOVERY, check_grids, measure_pair, python_auto


GRID = [(150_000, 1, 12_000), (650_000, 2, 12_000)]


class ReleaseGate(unittest.TestCase):
    def test_all_three_fields_and_missing_markers_are_checked(self):
        for changed in [[(150_001, 1, 12_000), GRID[1]],
                        [(150_000, 3, 12_000), GRID[1]],
                        [(150_000, 1, 12_001), GRID[1]], GRID[:1]]:
            with self.subTest(current=changed):
                def run(side):
                    return (GRID if side == "baseline" else changed), [], 10

                result = measure_pair(run, 1, 0)
                self.assertFalse(result["identical"])
                self.assertEqual(result["first_difference"]["index"], int(len(changed) == 1))

    def test_order_alternates_and_timings_do_not_gate(self):
        order = []

        def run(side):
            order.append(side)
            return GRID, [side], 100 if side == "baseline" else 500_000

        result = measure_pair(run, 2, 1)
        self.assertEqual(order, ["current", "baseline", "baseline", "current"])
        self.assertTrue(result["identical"])
        self.assertEqual(result["current"]["median_ms"], 500)

    def test_empty_unordered_or_unstable_grids_fail(self):
        for invalid in [[], GRID[::-1], GRID[:1]]:
            with self.subTest(second=invalid), self.assertRaises(ValueError):
                sequence = iter((GRID, GRID, invalid, GRID))
                measure_pair(lambda _: (next(sequence), [], 1), 2, 0)

    def test_python_detector_is_loaded_from_the_selected_tree(self):
        # Test the process boundary with two different detector modules.
        stub = """
from types import SimpleNamespace
focus = SimpleNamespace()
timeline = SimpleNamespace()

def analyze_file(path, mode):
    assert mode == 'auto'
    with timeline.decode(path, focus.source_rate(path)) as (samples, _):
        assert list(samples) == [0.125, -0.25]
    return dict(grid=dict(beats=[dict(us=MARKER, bar=1, bpm=12000)]),
                analysis=dict(mode=mode))
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "fixture.f32"
            audio.write_bytes(struct.pack("<ff", .125, -.25))
            for marker in (123, 456):
                tree = root / str(marker)
                tree.mkdir()
                (tree / "detect.py").write_text(stub.replace("MARKER", str(marker)))
                beats, route, _ = python_auto(tree, audio, 44100)
                self.assertEqual(beats, [(marker, 1, 12000)])
                self.assertEqual(route, ["auto", ""])

    def test_repeat_cannot_switch_fallback_paths(self):
        routes = iter(([], [], ["fallback"], []))
        with self.assertRaises(ValueError):
            measure_pair(lambda _: (GRID, next(routes), 10), 2, 0)


class KickRecovery(unittest.TestCase):
    def grids(self, *, old_time=None, first=None, size_delta=0):
        # Each control starts with one extrapolated marker before the hats.
        cases = {"steady": dict(identical=True)}
        for name, (kicks, hats) in KICK_RECOVERY.items():
            ref = [(250_000 + 500_000 * i, i % 4 + 1, 12_000) for i in range(kicks)]
            hat_times = [(500_000 * (i + 1),) for i in range(hats)]
            old = [(500_000 * i, i % 4 + 1, 12_000) for i in range(hats + 1)]
            new = [(t + 5000, bar, bpm) for t, bar, bpm in ref]
            if name == "rb1-120-126":
                if old_time is not None:
                    old[1] = (old_time, 2, 12_000)
                if first is not None:
                    new[0] = first
                if size_delta < 0:
                    new.pop()
                elif size_delta > 0:
                    new.append((new[-1][0] + 500_000, 1, 12_000))
            pair = measure_pair(lambda side: (old if side == "baseline" else new,
                                              ["model_applied"], 10), 1, 0)
            for side in ("baseline", "current"):
                pair[side]["score"] = score_program(ref, pair[side]["beats"], hat_times)
            cases[name] = pair
        return cases

    def test_opt_in_is_exclusive_and_requires_every_recovery(self):
        cases = self.grids()
        self.assertEqual(check_grids(cases, True), "kick-recovery")
        with self.assertRaisesRegex(ValueError, "Unexpected changes"):
            check_grids(cases, False)
        cases["steady"]["identical"] = False
        with self.assertRaisesRegex(ValueError, "steady"):
            check_grids(cases, True)
        cases["steady"]["identical"] = True
        cases["gradual"]["identical"] = True
        with self.assertRaisesRegex(ValueError, "gradual"):
            check_grids(cases, True)
        self.assertEqual(check_grids({"steady": cases["steady"]}, False), "identical")

    def test_rejects_almost_correct_repairs(self):
        for change in (dict(size_delta=-1), dict(size_delta=1),
                       dict(first=(255_001, 1, 12_000)), dict(first=(500_000, 1, 12_000)),
                       dict(first=(255_000, 3, 12_000)), dict(first=(255_000, 1, 12_001))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "rb1-120-126"):
                check_grids(self.grids(**change), True)

    def test_rejects_different_baseline_or_fallback(self):
        for time in (250_000, 550_001):
            cases = self.grids(old_time=time)
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "historical"):
                check_grids(cases, True)
        cases = self.grids()
        cases["loud-hats"]["current"]["route"] = ["fallback"]
        with self.assertRaisesRegex(ValueError, "model path"):
            check_grids(cases, True)

    def onset_grids(self):
        cases = self.grids()
        for name, (count, _, _, _) in ONSET_RECOVERY.items():
            ref = [(250_000 + i * 500_000, i % 4 + 1, 12_000) for i in range(count)]
            old = [(t - 10_000, bar, bpm) for t, bar, bpm in ref]
            new = [(t + 5000, bar, bpm) for t, bar, bpm in ref]
            if name == "step":
                # A late hit in the middle must remain untouched.
                old[64] = new[64] = (ref[64][0] + 40_000, 1, 12_000)
            if name == "rest":
                # Two misses, eight extras and one isolated early marker.
                gap = [(ref[i][0] + offset, 1, 12_000) for i in (62, 64)
                       for offset in (-200_000, -100_000, 100_000, 200_000)]
                gap.insert(4, old[63])
                old[62:65] = new[62:65] = gap
            pair = measure_pair(lambda side: (old if side == "baseline" else new,
                                              ["model_applied"], 10), 1, 0)
            cases[name] = dict(pair, reference=ref)
        return cases

    def test_onsets_require_both_options_and_every_kick_repair(self):
        cases = self.onset_grids()
        self.assertEqual(check_grids(cases, True, True), "kick-and-onset-recovery")
        for flags in [(False, False), (False, True), (True, False)]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                check_grids(cases, *flags)
        for name in ("steady", "gradual"):
            cases[name]["identical"] = True
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                check_grids(cases, True, True)
            cases[name]["identical"] = False
        cases["offbeat-bass"] = dict(identical=False)
        with self.assertRaisesRegex(ValueError, "offbeat-bass"):
            check_grids(cases, True, True)

    def test_onsets_check_every_timestamp_and_preserve_metadata(self):
        cases = self.onset_grids()
        for name, index in [("steady", 0), ("step", 64), ("rest", 62), ("rest", 66)]:
            rows = cases[name]["current"]["beats"]
            t, bar, bpm = rows[index]
            for change in [(t+1, bar, bpm), (t, bar+1, bpm), (t, bar, bpm+1)]:
                rows[index] = change
                with self.subTest(name=name, index=index, change=change), self.assertRaisesRegex(ValueError, name):
                    check_grids(cases, True, True)
                rows[index] = (t, bar, bpm)

    def test_onsets_reject_changed_baseline_count_or_route(self):
        cases = self.onset_grids()
        cases["fractional-44100"]["baseline"]["beats"][0] = (250_000, 1, 12_000)
        with self.assertRaisesRegex(ValueError, "historical"):
            check_grids(cases, True, True)
        cases = self.onset_grids()
        cases["fractional-48000"]["current"]["beats"].pop()
        with self.assertRaisesRegex(ValueError, "count"):
            check_grids(cases, True, True)
        cases = self.onset_grids()
        cases["step"]["current"]["route"] = ["fallback"]
        with self.assertRaisesRegex(ValueError, "model path"):
            check_grids(cases, True, True)


if __name__ == "__main__":
    unittest.main()
