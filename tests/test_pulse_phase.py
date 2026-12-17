"""Audio-only controls for the optional local pulse pass."""
import copy
from contextlib import nullcontext
import json
import unittest
from unittest.mock import patch

import numpy as np

import detect
import focus
from pulse_phase import refine_pulses


def drums(rate, periods, *, bass=.72, snare=True, keep=lambda i: True):
    """Kick and backbeat, with hats half way to the following kick."""
    rng = np.random.default_rng(811)
    kicks = .37 + np.r_[0., np.cumsum(periods[:-1])]
    hats = kicks + periods / 2
    audio = rng.normal(0., .0004, round((hats[-1] + .15) * rate)).astype(np.float32)
    t = np.arange(round(.10 * rate)) / rate
    tone = bass * np.sin(2 * np.pi * (90 - 270 * t) * t) * np.exp(-14 * t)
    for i, (kick, hat) in enumerate(zip(kicks, hats)):
        a, b = round(kick * rate), round(hat * rate)
        if keep(i):
            audio[a:a + len(t)] += tone
            if snare and i % 2:
                audio[a:a + len(t)] += rng.normal(0., .17, len(t)) * np.exp(-28 * t)
        audio[b:b + len(t)] += rng.normal(0., .08, len(t)) * np.exp(-130 * t)
    return audio, kicks, hats


def grid(times, bpm, unit=44100):
    # Start on beat three. The pulse comparison must not assume a downbeat.
    tempi = np.broadcast_to(np.rint(100 * np.asarray(bpm)), (len(times),))
    return focus.make_grid(times, (np.arange(len(times)) + 2) % 4 + 1, tempi, unit,
                           np.median(tempi) / 100)


class PulsePhaseTests(unittest.TestCase):
    def test_opt_in_changes_only_the_fitted_grid_and_runs_before_bar_voting(self):
        audio, kicks, hats = drums(44100, np.full(40, .5))
        original = grid(hats, 120)
        observed = np.column_stack((hats, np.arange(len(hats)) % 4 + 1))
        with patch.object(focus, "source_rate", return_value=44100), \
                patch.object(detect.timeline, "decode", side_effect=lambda *_: nullcontext((audio, {}))), \
                patch.object(focus, "normal", return_value=(observed, original, {})), \
                patch.object(detect, "refine_bars", wraps=detect.refine_bars) as vote:
            baseline = detect.analyze_file("track", mode="normal")
            trial = detect.analyze_file("track", mode="normal", pulse_phase=True, bar_phase=True)
            with self.assertRaises(ValueError):
                detect.analyze_file("track", mode="normal", pulse_phase=True, include_grid=False)
        self.assertEqual(baseline["grid"], original)
        self.assertNotIn("pulse_phase", baseline["analysis"])
        self.assertEqual(trial["beats"], baseline["beats"])
        self.assertTrue(trial["analysis"]["pulse_phase"]["changed"])
        vote.assert_called_once()
        for fitted in (vote.call_args.args[2], trial["grid"]):
            np.testing.assert_allclose([b["us"] for b in fitted["beats"]], kicks * 1e6,
                                       atol=5000, rtol=0)
        json.dumps(trial, allow_nan=False)

    def compare(self, pcm, rate, original):
        before = copy.deepcopy(original)
        pcm.flags.writeable = False
        result, info = refine_pulses(pcm, rate, original)
        self.assertEqual(info["review_bars"], info["changed"])
        self.assertEqual(original, before)
        json.dumps((result, info), allow_nan=False)
        if result:
            times = [row["us"] for row in result["beats"]]
            self.assertEqual(result["count"], len(times))
            self.assertEqual(result["first"], times[0] / 1e6)
            self.assertTrue(np.all(np.diff(times) > 0))
        return result, info

    def test_ramp_and_step_use_local_attacks_without_changing_tempo_or_bar(self):
        bpm = np.r_[np.linspace(113, 126, 24), np.repeat(133., 24)]
        for rate in (44100, 48000):
            pcm, kicks, hats = drums(rate, 60 / bpm)
            original = grid(hats, bpm, rate // 4)
            result, info = self.compare(pcm, rate, original)
            self.assertEqual(info["segments"][0]["kind"], "half_period")
            self.assertEqual(result["unit"], rate // 4)
            self.assertEqual(len(result["beats"]), len(kicks))
            for hit, old, new in zip(kicks, original["beats"], result["beats"]):
                self.assertAlmostEqual(hit, new["us"] / 1e6, delta=.005)
                self.assertEqual((new["bar"], new["bpm"]), (old["bar"], old["bpm"]))

    def test_octaves_need_evidence_for_subdivisions_as_well_as_kicks(self):
        for bpm in (72, 174):
            pcm, kicks, hats = drums(44100, np.full(40, 60 / bpm))
            if bpm == 72:
                original = grid(np.sort(np.r_[kicks, hats]), 2 * bpm)
                kind = "half_tempo"
            else:
                original = grid(kicks[::2], bpm / 2)
                kind = "double_tempo"
            result, info = self.compare(pcm, 44100, original)
            self.assertEqual(info["segments"][0]["kind"], kind)
            self.assertEqual(result["count"], len(kicks))
            for hit, row in zip(kicks, result["beats"]):
                self.assertAlmostEqual(hit, row["us"] / 1e6, delta=.005)
                self.assertEqual(row["bpm"], 100 * bpm)

    def test_hat_intro_and_isolated_syncopation_cannot_move_the_grid(self):
        for control, kwargs in (
            ("hat-only", dict(keep=lambda i: False)),
            ("late entrance", dict(keep=lambda i: i >= 20)),
            ("syncopated bass", dict(keep=lambda i: i % 4 != 2)),
            ("deliberate offbeat kicks", dict(snare=False)),
            ("weak bass", dict(bass=.01)),
        ):
            with self.subTest(control=control):
                pcm, _, hats = drums(44100, np.full(32, .5), **kwargs)
                original = grid(hats, 120)
                output, info = self.compare(pcm, 44100, original)
                self.assertFalse(info["changed"])
                self.assertEqual(output, original)

    def test_conflicting_subdivisions_and_silence_keep_the_original(self):
        pcm, kicks, hats = drums(44100, np.full(32, .5))
        shifted = grid(hats, 120)
        # Both positions contain equally strong low attacks.
        offset = round(.25 * 44100)
        mixed = pcm.copy()
        mixed[offset:] += pcm[:-offset]
        for audio, source in ((mixed, shifted), (np.zeros_like(pcm), shifted),
                              (pcm, grid(kicks, 120)), (pcm, grid(hats[:8], 120)), (pcm, None)):
            output, info = self.compare(audio, 44100, source)
            self.assertFalse(info["changed"])
            self.assertEqual(output, source)

    def test_different_phases_on_either_side_of_a_break(self):
        pcm, kicks, hats = drums(44100, np.full(80, .5))
        pcm[round(16.3 * 44100):round(24.3 * 44100)] = 0
        original = grid(np.r_[kicks[:48], hats[48:]], 120)
        output, info = self.compare(pcm, 44100, original)
        self.assertTrue(info["changed"])
        self.assertEqual(output["beats"][:48], original["beats"][:48])
        self.assertEqual(output["count"], len(kicks))
        for hit, row in zip(kicks[48:], output["beats"][48:]):
            self.assertAlmostEqual(hit, row["us"] / 1e6, delta=.005)
        # A small timing change at the join is allowed and must be reported.
        original["beats"][47]["us"] += 12_000
        output, info = self.compare(pcm, 44100, original)
        times = [v["us"] / 1e6 for v in output["beats"][47:]]
        self.assertAlmostEqual(info["segments"][0]["max_step_change_s"],
                               max(abs(np.diff(times, n=2))))

    def test_repeated_subdivision_at_a_window_seam(self):
        pcm, kicks, hats = drums(44100, np.full(64, .5))
        original = grid(np.r_[kicks[:32], hats[31:]], 120)
        output, info = self.compare(pcm, 44100, original)
        self.assertEqual(info["segments"][0]["removed_subdivision"], 32)
        self.assertEqual(output["count"], len(kicks))
        self.assertEqual([row["bar"] for row in output["beats"]],
                         [(i + 2) % 4 + 1 for i in range(len(kicks))])
        np.testing.assert_allclose([v["us"] for v in output["beats"]], kicks * 1e6,
                                   atol=5000, rtol=0)

        # A reset inside the shifted part starts a separate bar sequence.
        for i, row in enumerate(original["beats"][48:]):
            row["bar"] = i % 4 + 1
        output, info = self.compare(pcm, 44100, original)
        self.assertEqual(output["count"], len(kicks))
        self.assertEqual([row["bar"] for row in output["beats"]],
                         [(i + 2) % 4 + 1 for i in range(47)]
                         + [i % 4 + 1 for i in range(len(kicks) - 47)])

    def test_preserve_audible_pickup_but_allow_one_extrapolated_beat_in_silence(self):
        rate = 44100
        audio, kicks, hats = drums(rate, np.full(48, .5))
        original = grid(np.r_[hats[0] - .5, hats], 120)
        audio[:round(.30 * rate)] = 0.
        adjusted, info = self.compare(audio, rate, original)
        self.assertEqual(info["segments"][0]["removed_silent_pickup"], 0)
        np.testing.assert_allclose([row["us"] for row in adjusted["beats"]], kicks * 1e6,
                                   atol=5000, rtol=0)
        pickup = audio.copy()
        at = round((hats[0] - .5) * rate)
        pickup[at:at+100] = .02
        unchanged, info = self.compare(pickup, rate, original)
        self.assertFalse(info["changed"])
        self.assertEqual(unchanged, original)

    def test_refuse_partial_shift_when_either_join_breaks_the_tempo(self):
        for first, stop in ((20, 40), (0, 40), (20, 64)):
            with self.subTest(first=first, stop=stop):
                pcm, _, hats = drums(44100, np.full(64, .5), keep=lambda i: first <= i < stop)
                original = grid(hats, 120)
                output, info = self.compare(pcm, 44100, original)
                self.assertGreaterEqual(info["scores"]["half_period"]["confirmed"], 16)
                self.assertFalse(info["changed"])
                self.assertEqual(info["segments"], [])
                self.assertEqual(output, original)

    def test_octave_changes_must_also_fit_the_next_unmodified_interval(self):
        for bpm in (72, 174):
            for leading in (True, False):
                with self.subTest(bpm=bpm, leading=leading):
                    pcm, kicks, hats = drums(44100, np.full(64, 60 / bpm),
                                             keep=lambda i: i < 34 if leading else i >= 30)
                    original = (grid(np.sort(np.r_[kicks, hats]), 2 * bpm) if bpm == 72
                                else grid(kicks[::2], bpm / 2))
                    output, info = self.compare(pcm, 44100, original)
                    self.assertEqual(info.get("reason"), "unsupported pulse join")
                    self.assertEqual(output, original)
                    self.assertFalse(info["changed"])

    def test_faint_tone_after_music_is_not_an_extra_kick(self):
        rate = 44100
        for bpm, count in ((120, 40), (174, 41)):
            audio, kicks, hats = drums(rate, np.full(count, 60 / bpm))
            audio = np.pad(audio, (0, rate))
            at = round((kicks[-1] + (60 if bpm == 120 else 30) / bpm) * rate)
            tone = 1e-5 * np.sin(2 * np.pi * 80 * np.arange(rate // 20) / rate)
            audio[at:at + len(tone)] = tone
            original = grid(hats, bpm) if bpm == 120 else grid(kicks[::2], bpm / 2)
            output, info = self.compare(audio, rate, original)
            self.assertTrue(info["changed"])
            self.assertEqual(output["count"], len(kicks))

    def test_halving_preserves_resets_and_refuses_a_stale_tempo_at_eof(self):
        audio, kicks, hats = drums(44100, np.full(40, 60 / 72))
        audio = np.pad(audio, (0, 44100))
        times = np.sort(np.r_[kicks, hats])
        reset = grid(times, 144)
        reset["beats"][11]["bar"] = 1
        for source in (reset, grid(np.r_[times, kicks[-1] + 60 / 72], 144)):
            output, info = self.compare(audio, 44100, source)
            self.assertEqual(output, source)
            self.assertFalse(info["changed"])

    def test_invalid_clock_bounds_and_tempo(self):
        pcm, kicks, _ = drums(44100, np.full(32, .5))
        original = grid(kicks, 120)
        for audio, rate in ((pcm, 0), (pcm, 44100.), (pcm[:, None], 44100)):
            with self.assertRaises(ValueError):
                refine_pulses(audio, rate, original)
        with self.assertRaises(ValueError):
            refine_pulses(pcm, 44100, dict(original, unit=1000))
        for key, value in (("us", -1), ("us", 10**9), ("bar", 0), ("bpm", 0), ("bpm", 65536)):
            bad = copy.deepcopy(original)
            bad["beats"][0 if value < 0 else -1][key] = value
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                refine_pulses(pcm, 44100, bad)
