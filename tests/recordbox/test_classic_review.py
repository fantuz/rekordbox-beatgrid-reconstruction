"""Offline unit tests for Classic as a second opinion on pulse timing."""
from copy import deepcopy
import unittest

from classic_review import review_case, review_grid, verdicts


def markers(period=500_000, offset=0, n=19):
    return [offset + i * period for i in range(n)]


def rows(points):
    return [[t, i % 4 + 1, 12000] for i, t in enumerate(points)]


class ClassicReview(unittest.TestCase):
    def test_phase_support_and_existing_candidate_are_separate(self):
        a = rows(markers())
        b = rows(markers(offset=250_000))
        case = dict(results={"rb-classic-dynamic": {"beats": b},
                             "rb-auto": {"beats": a}, "py-dynamic": {"beats": a}},
                    pulse_candidates={"py-dynamic": {"beats": b}}, reference=b)
        original = deepcopy(case)
        report = review_case(case)
        self.assertEqual(case, original)
        self.assertEqual(set(report["results"]), {"rb-auto", "py-dynamic"})
        for stats in report["results"].values():
            self.assertEqual(stats["B"], 18)
            self.assertEqual(stats["longest_B"], 18)
            self.assertEqual(stats["reference"]["B_hit"], 18)
        self.assertEqual(report["pulse_candidates"]["py-dynamic"]["A"], 18)

    def test_both_octave_directions_and_other_tempo_disputes_abstain(self):
        a = markers()
        for period, reason in [(250_000, "octave"), (1_000_000, "octave"), (750_000, "tempo")]:
            with self.subTest(period=period):
                states = list(verdicts(a, markers(period, n=41)))
                self.assertEqual(states, [reason] * 18)

    def test_reference_must_never_steer_a_vote(self):
        a, b = markers(), markers(offset=250_000)
        bare = review_grid(rows(a), b)
        for ref, why in [(a, "B_other"), ([], "B_neither"), (b, "B_hit")]:
            report = review_grid(rows(a), b, ref)
            self.assertEqual(report.pop("reference")[why], 18)
            self.assertEqual(report, bare)

    def test_gaps_bad_input_and_missing_results(self):
        a = markers()
        self.assertEqual(review_grid(rows(a[:5] + a[9:]), a)["gap"], 1)
        self.assertEqual(review_grid(rows(a), a[:2])["uncovered"], 18)
        self.assertEqual(review_grid(None, a)["status"], "missing_grid")
        self.assertEqual(review_case({"results": {"rb-classic": {"beats": None}}})["status"],
                         "missing_classic")
        with self.assertRaises(ValueError):
            review_case({"results": {}})
        with self.assertRaises(ValueError):
            review_grid(rows([0, 500_000, 500_000]), a)

    def test_ambiguous_support_and_local_clock(self):
        a = markers()
        self.assertEqual(review_grid(rows(a), markers(offset=125_000))["neither"], 18)
        both = sorted(a + [3_250_000])
        result = review_grid(rows(a), both)
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["A"], 17)
        self.assertEqual(result["longest_A"], 11)
        ramp = [0]
        for i in range(22):
            ramp.append(ramp[-1] + 450_000 + i * 10_000)
        mids = [(a + b) // 2 for a, b in zip(ramp, ramp[1:])]
        self.assertEqual(review_grid(rows(ramp), mids)["B"], 22)

    def test_tolerance_is_inclusive_and_midpoints_are_not_rounded(self):
        a = markers(period=500_001)
        b = markers(period=500_001, offset=300_001)
        self.assertEqual(review_grid(rows(a), b)["neither"], 18)
        self.assertEqual(review_grid(rows(a), [t + 50_000 for t in a])["A"], 18)


if __name__ == "__main__":
    unittest.main()
