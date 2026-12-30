import contextlib
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import verify_exact
import verify_writer_facts

from anlz import read_grid

ENTRIES = [(3, 12740, 125), (4, 12740, 596)]


def section(tag, extra, payload=b""):
    header = 12 + len(extra)
    return struct.pack(">4sII", tag, header, header + len(payload)) + extra + payload


def analysis_file(*sections):
    return section(b"PMAI", bytes(16), b"".join(sections))


def dat_grid(entries=ENTRIES):
    records = b"".join(struct.pack(">HHI", *entry) for entry in entries)
    return section(b"PQTZ", struct.pack(">III", 0, 0x80000, len(entries)), records)


def mirror(revision, fractions=(), entries=(), *, origin=0):
    ends = (entries[0], entries[-1]) if entries else [(0, 0, 0)] * 2
    header = struct.pack(">III", 0, revision, 0)
    header += b"".join(struct.pack(">HHI", *entry) for entry in ends)
    header += struct.pack(">IIII", len(entries), sum(map(sum, entries)) & 0xffffffff, origin, 0)
    return section(b"PQT2", header, np.asarray(fractions, dtype=">u2").tobytes())


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.dat = self.folder / "ANLZ.DAT"
        self.ext = self.folder / "ANLZ.EXT"
        self.dat.write_bytes(analysis_file(dat_grid()))

    def test_known_populated_revisions_keep_fractions_and_bar_numbers(self):
        for revision in (0x01000002, 0x02000002):
            self.ext.write_bytes(analysis_file(mirror(revision, [179, 999], ENTRIES)))
            grid = read_grid(self.dat, self.ext)
            self.assertEqual(grid.resolution_us, 1)
            np.testing.assert_array_equal(grid.bars, [3, 4])
            np.testing.assert_array_equal(grid.bpm100, [12740, 12740])
            np.testing.assert_array_equal(grid.time_us, [125179, 596999])

    def test_cleared_missing_and_unrelated_companions_give_millisecond_precision(self):
        for companion in (None, section(b"PWV5", b"", bytes(256)), mirror(0x02000002), mirror(0x01000002)):
            if companion is not None:
                self.ext.write_bytes(analysis_file(companion))
            grid = read_grid(self.dat, self.ext)
            self.assertEqual(grid.resolution_us, 1000)
            np.testing.assert_array_equal(grid.time_us, [125000, 596000])
            with self.assertRaisesRegex(ValueError, "stored microsecond"):
                verify_writer_facts.reference_us(self.folder)

    def test_workbench_nudge_with_cleared_legacy_mirror_and_automatic_origin(self):
        # Same synthetic DAT records as Library Workbench's 1 ms nudge of revision 0x01000002.
        rows = [(3, 12403, 222), (4, 12403, 712), (1, 12399, 1192), (2, 12399, 1682)]
        raw = bytearray(dat_grid(rows))
        struct.pack_into(">h", raw, 18, 5)
        dat, ext = analysis_file(raw), analysis_file(mirror(0x01000002))
        self.dat.write_bytes(dat)
        self.ext.write_bytes(ext)
        grid = read_grid(self.dat, self.ext)
        self.assertEqual((grid.revision, grid.mirror_state, grid.resolution_us), (0x01000002, "cleared", 1000))
        self.assertIsNone(grid.bar_origin_beat)
        np.testing.assert_array_equal(grid.bars, [3, 4, 1, 2])
        np.testing.assert_array_equal(grid.bpm100, [12403, 12403, 12399, 12399])
        np.testing.assert_array_equal(grid.time_us, [227000, 717000, 1197000, 1687000])
        self.assertEqual((self.dat.read_bytes(), self.ext.read_bytes()), (dat, ext))

    def test_legacy_mirror_without_any_dat_beats_remains_empty(self):
        self.dat.write_bytes(analysis_file(dat_grid([])))
        self.ext.write_bytes(analysis_file(mirror(0x01000002)))
        self.assertEqual(read_grid(self.dat, self.ext).mirror_state, "empty")

    def test_cleared_tables_require_zero_anchors_count_and_checksum(self):
        for revision in (0x01000002, 0x02000002):
            for pos in (24, 32, 43, 47):
                bad = bytearray(mirror(revision))
                bad[pos] = 1
                self.ext.write_bytes(analysis_file(bad))
                with self.subTest(revision=revision, offset=pos), self.assertRaises(ValueError):
                    read_grid(self.dat, self.ext)

    def test_unknown_inconsistent_and_different_track_companions_are_rejected(self):
        wrong_anchor = [(1, 12740, 125), ENTRIES[1]]
        bad_checksum = bytearray(mirror(0x01000002, [0, 0], ENTRIES))
        bad_checksum[47] ^= 1
        examples = [mirror(0x03000002),
                    mirror(0x01000002, [1000, 0], ENTRIES),
                    mirror(0x01000002, [0, 0], wrong_anchor), bad_checksum,
                    mirror(0x02000002, [0], ENTRIES)]
        for i, data in enumerate(examples):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.ext.write_bytes(analysis_file(data))
                read_grid(self.dat, self.ext)
        self.dat.write_bytes(analysis_file(section(b"PPTH", struct.pack(">I", 4), b"\0A\0\0"), dat_grid()))
        self.ext.write_bytes(analysis_file(section(b"PPTH", struct.pack(">I", 4), b"\0B\0\0"), mirror(0x02000002)))
        with self.assertRaisesRegex(ValueError, "different media"):
            read_grid(self.dat, self.ext)

    def test_section_extents_and_repeated_grid_sections(self):
        self.dat.write_bytes(analysis_file(section(b"PCOB", b""), dat_grid(), section(b"PCOB", b"")))
        self.assertEqual(len(read_grid(self.dat).bars), 2)
        for blob in (analysis_file(dat_grid(), dat_grid()), analysis_file(dat_grid())[:-1],
                     analysis_file(b"PQTZ" + struct.pack(">II", 24, 0)),
                     analysis_file(dat_grid()[:-1]), analysis_file(b"trailing")):
            with self.subTest(size=len(blob)), self.assertRaises(ValueError):
                self.dat.write_bytes(blob)
                read_grid(self.dat)

    def comparison(self, generated_us, allow_ms=False, bar=3):
        actual = (np.array([bar, 4]), np.array([12740, 12740]), np.array(generated_us))
        with (patch.object(verify_exact, "generated_grid", return_value=actual),
              contextlib.redirect_stdout(io.StringIO()) as output):
            ok = verify_exact.compare("synthetic", self.folder, "model8", 60, allow_ms)
        return ok, output.getvalue()

    def test_coarse_matches_need_explicit_opt_in_and_never_claim_microsecond_exactness(self):
        for revision in (0x01000002, 0x02000002):
            with self.subTest(revision=revision):
                self.ext.write_bytes(analysis_file(mirror(revision)))
                ok, reason = self.comparison([125999, 596001])
                self.assertFalse(ok)
                self.assertIn("Microsecond evidence unavailable", reason)
                ok, reason = self.comparison([125999, 596001], allow_ms=True)
                self.assertTrue(ok)
                self.assertNotIn("EXACT MATCH", reason)
                self.assertFalse(self.comparison([126000, 596001], allow_ms=True)[0])
                self.assertFalse(self.comparison([125999, 596001], allow_ms=True, bar=1)[0])

    def test_populated_mirror_preserves_the_exact_gate_even_with_opt_in(self):
        self.ext.write_bytes(analysis_file(mirror(0x01000002, [99, 123], ENTRIES)))
        self.assertTrue(self.comparison([125099, 596123])[0])
        ok, reason = self.comparison([125100, 596123], allow_ms=True)
        self.assertFalse(ok)
        self.assertIn("delta +1", reason)


if __name__ == "__main__":
    unittest.main()
