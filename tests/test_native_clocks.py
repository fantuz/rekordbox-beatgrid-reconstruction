"""Read-only regression cases shared with Recordbox and Workbench."""
import base64
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import detect
import verify_exact
import writer
from anlz import read_grid
from test_anlz import analysis_file, dat_grid, mirror, section


def shifted(entries, delta):
    buf = bytearray(dat_grid(entries))
    struct.pack_into(">h", buf, 18, delta)
    return bytes(buf)


class NativeClocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dat = self.folder / "ANLZ.DAT"
        self.ext = self.folder / "ANLZ.EXT"

    def test_signed_header_and_raw_mirror_are_independent(self):
        for delta, first in ((414, 29), (-166, 178), (-230, 236), (-32768, 32768),
                             (32767, 1), (-200, 100), (5, 0xffffffff - 500)):
            rows = [(3, 12000, first), (4, 12500, first + 500)]
            self.dat.write_bytes(analysis_file(shifted(rows, delta)))
            self.ext.write_bytes(analysis_file(mirror(0x01000002, [123, 0], rows)))
            grid = read_grid(self.dat, self.ext)
            self.assertEqual(grid.header_shift_ms, delta)
            self.assertEqual(grid.raw_time_us[0], first * 1000 + 123)
            self.assertEqual(grid.time_us[0], (first + delta) * 1000 + 123)
            self.assertEqual(grid.has_preroll, first + delta < 0)
            self.assertEqual(grid.time_us[1], (first + delta + 500) * 1000)
            self.assertEqual(grid.mirror_state, "populated")
            self.ext.write_bytes(analysis_file(mirror(0x02000002)))
            self.assertEqual(read_grid(self.dat, self.ext).mirror_state, "cleared")
            self.assertEqual(read_grid(self.dat, self.ext).time_us[0], (first + delta) * 1000)

    def test_explicit_bar_origin_is_metadata_and_keeps_the_original_indices(self):
        rows = [(4, 12000, 100), (1, 12000, 600)]
        self.dat.write_bytes(analysis_file(shifted(rows, -166)))
        for revision in (0x01000002, 0x02000002):
            for origin in (1, 2):
                for full in (True, False):
                    with self.subTest(revision=revision, origin=origin, full=full):
                        data = (mirror(revision, [999, 123], rows, origin=origin) if full
                                else mirror(revision, origin=origin))
                        self.ext.write_bytes(analysis_file(data))
                        grid = read_grid(self.dat, self.ext)
                        self.assertEqual(grid.bar_origin_beat, origin)
                        self.assertEqual(grid.mirror_state, "populated" if full else "cleared")
                        self.assertEqual(grid.resolution_us, 1 if full else 1000)
                        np.testing.assert_array_equal(grid.bars, [4, 1])
                        times = [-65001, 434123] if full else [-66000, 434000]
                        np.testing.assert_array_equal(grid.time_us, times)
                        np.testing.assert_array_equal(grid.raw_time_us, np.array(times) + 166000)
                        self.assertEqual(self.ext.read_bytes(), analysis_file(data))
        self.assertIsNone(read_grid(self.dat).bar_origin_beat)
        self.ext.write_bytes(analysis_file(mirror(0x01000002, [999, 123], rows)))
        self.assertIsNone(read_grid(self.dat, self.ext).bar_origin_beat)

    def test_origin_does_not_bypass_mirror_validation(self):
        rows = [(1, 12000, 100), (2, 12000, 600)]
        self.dat.write_bytes(analysis_file(dat_grid(rows)))
        for full in (True, False):
            def companion(origin):
                return (mirror(0x01000002, [1, 2], rows, origin=origin) if full
                        else mirror(0x02000002, origin=origin))
            for origin in (3, 0xffffffff, 1 << 24):
                self.ext.write_bytes(analysis_file(companion(origin)))
                with self.assertRaisesRegex(ValueError, "bar origin"):
                    read_grid(self.dat, self.ext)
            for pos in (24, 32, 43, 47, 52, 55):
                bad = bytearray(companion(1))
                bad[pos] ^= 1
                self.ext.write_bytes(analysis_file(bad))
                with self.subTest(pos=pos, full=full), self.assertRaises(ValueError):
                    read_grid(self.dat, self.ext)

    def test_no_missing_beats_at_edits(self):
        rows = [(1, 12000, 0), (2, 12000, 500), (3, 12000, 1000), (4, 12000, 1540),
                (1, 12000, 2040), (1, 12000, 2540), (2, 12000, 4040)]
        self.dat.write_bytes(analysis_file(shifted(rows, 17)))
        g = read_grid(self.dat)
        self.assertEqual((len(g.bars), g.bars[5], g.time_us[5]), (7, 1, 2557000))
        self.assertEqual(g.time_us[-1], 4057000)

    def test_semantic_and_pair_failures(self):
        for rows in ([(0, 12000, 0)], [(5, 12000, 0)], [(1, 0, 0)],
                     [(1, 100, 9), (2, 100, 9)], [(1, 100, 9), (2, 100, 8)]):
            self.dat.write_bytes(analysis_file(dat_grid(rows)))
            with self.assertRaises(ValueError):
                read_grid(self.dat)
        wrong = bytearray(dat_grid())
        wrong[17] = 9
        for content in (wrong, dat_grid() + section(b"PQT9", b"")):
            self.dat.write_bytes(analysis_file(content))
            with self.assertRaises(ValueError):
                read_grid(self.dat)
        rows = [(1, 12345, 42)]
        self.dat.write_bytes(analysis_file(dat_grid(rows)))
        for i in (12, 20, 52, 55):
            bad = bytearray(mirror(0x02000002, [175], rows))
            bad[i] = 1
            self.ext.write_bytes(analysis_file(bad))
            with self.assertRaisesRegex(ValueError, "reserved"):
                read_grid(self.dat, self.ext)
        self.ext.write_bytes(analysis_file(section(b"PPTH", struct.pack(">I", 4), b"\0B\0\0")))
        with self.assertRaisesRegex(ValueError, "different media"):
            read_grid(self.dat, self.ext)

    def test_report_separates_effective_errors(self):
        self.dat.write_bytes(analysis_file(shifted([(3, 12000, 178), (4, 12000, 678)], -166)))
        report = {}
        generated = (np.array([3, 1]), np.array([12000, 12001]), np.array([12999, 513000]))
        with patch.object(verify_exact, "generated_grid", return_value=generated):
            self.assertFalse(verify_exact.compare("test", self.folder, "model8", 60, True, report=report))
        self.assertEqual(report["first_mismatch"], 1)
        self.assertEqual(report["max_abs_delta_us"], 1000)
        self.assertEqual(report["bar_mismatches"], 1)
        self.assertEqual(report["tempo_mismatches"], 1)
        json.dumps(report)

    def test_raw_pqtz_report_keeps_signed_edits_out_of_the_dat_clock(self):
        rows = [(3, 12740, 125), (4, 12740, 596)]
        self.ext.write_bytes(analysis_file(mirror(0x01000002, [99, 123], rows, origin=2)))
        for shift in (-166, 414):
            self.dat.write_bytes(analysis_file(shifted(rows, shift)))
            for offset, expected_ms in ((0, 0), (900, 0), (901, 1), (-100, -1)):
                with self.subTest(shift=shift, offset=offset):
                    generated = (np.array([3, 4]), np.array([12740, 12740]),
                                 np.array([125099 + offset, 596123]))
                    report = {}
                    with patch.object(verify_exact, "generated_grid", return_value=generated):
                        self.assertFalse(verify_exact.compare("test", self.folder, "model8", 60,
                                                              report=report))
                    self.assertEqual(report["first_delta_us"], offset - shift * 1000)
                    self.assertEqual(report["bar_origin_beat"], 2)
                    self.assertEqual(report["timing_mismatches"], 2)
                    self.assertEqual(report["raw_pqtz_first_delta_ms"], expected_ms)
                    self.assertEqual(report["raw_pqtz_last_delta_ms"], 0)
                    self.assertEqual(report["raw_pqtz_max_abs_delta_ms"], abs(expected_ms))
                    self.assertEqual(report["raw_pqtz_timing_mismatches"], int(expected_ms != 0))
                    self.assertEqual(report["raw_pqtz_grid_match"], expected_ms == 0)
                    json.dumps(report)

    def test_exact_edited_grid_passes_despite_raw_pqtz_timing_errors(self):
        rows = [(3, 12000, 125), (4, 12000, 625)]
        self.dat.write_bytes(analysis_file(shifted(rows, 414)))
        self.ext.write_bytes(analysis_file(mirror(0x01000002, [99, 123], rows)))
        generated = (np.array([3, 4]), np.array([12000, 12000]), np.array([539099, 1039123]))
        report = {}
        with patch.object(verify_exact, "generated_grid", return_value=generated):
            self.assertTrue(verify_exact.compare("test", self.folder, "model8", 60, report=report))
        self.assertEqual(report["timing_mismatches"], 0)
        self.assertEqual(report["raw_pqtz_timing_mismatches"], 2)
        self.assertEqual(report["raw_pqtz_last_delta_ms"], 414)
        self.assertFalse(report["raw_pqtz_grid_match"])

    def test_raw_pqtz_match_requires_count_bars_and_tempo(self):
        self.dat.write_bytes(analysis_file(dat_grid([(3, 12000, 125), (4, 12000, 625)])))
        for bars, tempos, times in (([], [], []), ([3], [12000], [125000]),
                                   ([3, 4, 1], [12000] * 3, [125000, 625000, 1125000]),
                                   ([3, 1], [12000] * 2, [125000, 625000]),
                                   ([3, 4], [12000, 12001], [125000, 625000])):
            with self.subTest(bars=bars, tempos=tempos):
                generated = tuple(np.array(a, dtype=np.int64) for a in (bars, tempos, times))
                report = {}
                with patch.object(verify_exact, "generated_grid", return_value=generated):
                    self.assertFalse(verify_exact.compare("test", self.folder, "model8", 60, True,
                                                          report=report))
                self.assertEqual(report["raw_pqtz_timing_mismatches"], 0)
                self.assertEqual(report["raw_pqtz_max_abs_delta_ms"], 0 if times else None)
                self.assertFalse(report["raw_pqtz_grid_match"])

    def test_analysis_clocks(self):
        self.assertEqual([writer.analysis_rate(s) for s in (44100, 48000, 88200, 96000)],
                         [44100, 48000, 44100, 48000])
        for unit in writer.GRID_UNITS:
            grid = detect.constant_grid([[0.6, 1]], 1, bpm=120, phase=4801 / unit, unit=unit)
            self.assertEqual(grid["beats"][0]["us"], 4801 * 1_000_000 // unit)
        pos = [4800, 28801, 52840, 76820]
        np.testing.assert_array_equal(writer.encode_timestamps(pos, 48000),
                                      [100000, 600020, 1100833, 1600416])

    def test_public_sections(self):
        data = json.loads(Path(__file__).with_name("public_grids.json").read_text(encoding="utf-8"))
        for key, n, bpm, start, step in (("P016", 368, 128, 285, 5167.944365),
                                         ("P053", 257, 120, 281, 5512.557861)):
            pair = data[key]
            self.dat.write_bytes(analysis_file(base64.b64decode(pair["PQTZ"], validate=True)))
            self.ext.write_bytes(analysis_file(base64.b64decode(pair["PQT2"], validate=True)))
            g = read_grid(self.dat, self.ext)
            self.assertEqual((len(g.bars), g.revision, g.resolution_us), (n, 0x01000002, 1))
            np.testing.assert_array_equal(g.bars, 1 + np.arange(n) % 4)
            np.testing.assert_array_equal(g.bpm100, np.full(n, bpm * 100))
            positions = writer.lattice_positions(start, step, n, 11025)
            np.testing.assert_array_equal(writer.encode_timestamps(positions, 11025), g.time_us)
