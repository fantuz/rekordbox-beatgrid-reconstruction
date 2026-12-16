"""Offline comparison of ANLZ timing with Prolink's GET_BEAT_GRID encoder."""

import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anlz import read_grid
from test_anlz import analysis_file, dat_grid, mirror


def check_blob(blob, grid):
    """Compare the 0x4602 binary argument, without a dbserver envelope."""
    n = len(grid.bars)
    if not n or len(blob) != 20 + 16 * n:
        raise ValueError("empty or wrong-sized beat reply")
    version, count, size, kind, counter = struct.unpack_from("<5I", blob)
    if (version, count, size, kind) != (0x80000, n, 16 * n, 1) or not counter:
        raise ValueError("invalid beat prefix")
    raw_ms = grid.raw_time_us // 1000
    for i, (bar, tempo, ms, pad) in enumerate(struct.iter_unpack("<HHI8s", blob[20:])):
        if (bar, tempo, ms) != (grid.bars[i], grid.bpm100[i], raw_ms[i]):
            raise ValueError(f"beat {i}: expected raw PQTZ bar, centi-BPM and milliseconds")
        if pad != b"\xff" * 8:
            raise ValueError(f"beat {i}: incorrect padding")


class ProlinkComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.encoder = cls.folder / ("probe.exe" if sys.platform == "win32" else "probe")
        # Compile the pinned, std-only module directly. No Cargo dependencies,
        # audio, network session or device required.
        source = PROLINK / "crates/prolink-proto/src/analysis.rs"
        library = cls.folder / "libanalysis.rlib"
        subprocess.run(["rustc", "--edition=2021", "--crate-type=rlib",
                        "--crate-name=analysis", str(source), "-o", str(library)], check=True)
        subprocess.run(["rustc", "--edition=2021", str(Path(__file__).with_name("prolink_probe.rs")),
                        "--extern", f"analysis={library}", "-o", str(cls.encoder)], check=True)

    def compare(self, q, p, *, elapsed_ms=None):
        dat, ext = self.folder / "ANLZ.DAT", self.folder / "ANLZ.EXT"
        dat.write_bytes(analysis_file(q))
        ext.write_bytes(analysis_file(p))
        grid = read_grid(dat, ext)
        header = struct.unpack_from(">I", q, 4)[0]
        command = [str(self.encoder)]
        if elapsed_ms is not None:
            command.append(str(elapsed_ms))
        reply = subprocess.run(command, input=q[header:], stdout=subprocess.PIPE,
                               check=True, timeout=10).stdout
        check_blob(reply, grid)
        return grid, reply

    def test_public_grids(self):
        pairs = json.loads(Path(__file__).with_name("public_grids.json").read_text(encoding="utf-8"))
        for key, n in (("P016", 368), ("P053", 257)):
            with self.subTest(pair=key):
                grid, blob = self.compare(*(base64.b64decode(pairs[key][name], validate=True)
                                            for name in ("PQTZ", "PQT2")))
                self.assertEqual(len(grid.bars), n)
                self.assertEqual(grid.resolution_us, 1)
                self.assertTrue((grid.raw_time_us % 1000 != 0).any())
                print(f"{key}: verified {n} Prolink records in {len(blob)} bytes")

    def test_edit_and_fraction_do_not_change_the_payload(self):
        rows = [(4, 12800, 100), (1, 12000, 569), (1, 10000, 1069)]
        full = mirror(0x01000002, [999, 0, 123], rows)
        cleared = mirror(0x02000002)
        _, baseline = self.compare(dat_grid(rows), full)
        marked = mirror(0x01000002, [999, 0, 123], rows, origin=2)
        for shift in (414, -166):
            q = bytearray(dat_grid(rows))
            struct.pack_into(">h", q, 18, shift)
            for companion, fraction, origin in ((full, 999, None), (cleared, 0, None),
                                                 (marked, 999, 2), (mirror(0x02000002, origin=2), 0, 2)):
                with self.subTest(shift=shift, fraction=fraction, origin=origin):
                    grid, blob = self.compare(q, companion)
                    self.assertEqual(grid.bar_origin_beat, origin)
                    self.assertEqual(grid.time_us[0], (100 + shift) * 1000 + fraction)
                    self.assertEqual(grid.has_preroll, shift < 0)
                    self.assertEqual(blob, baseline)

    def test_elapsed_counter_saturates_without_changing_grid_records(self):
        rows = [(4, 12800, 100), (1, 12000, 569), (2, 10000, 1069)]
        q = bytearray(dat_grid(rows))
        struct.pack_into(">h", q, 18, -166)
        p = mirror(0x01000002, [999, 0, 123], rows)
        _, baseline = self.compare(q, p)
        # Starting at 0x06000000, 40 ticks/ms first exceeds u32 at 104857600 ms.
        for elapsed_ms, expected in ((0, 0x06000000), (1250, 0x06000000 + 50000),
                                     (104857599, 0xFFFFFFD8), (104857600, 0xFFFFFFFF),
                                     (104857601, 0xFFFFFFFF), (2**64 - 1, 0xFFFFFFFF)):
            with self.subTest(elapsed_ms=elapsed_ms):
                _, reply = self.compare(q, p, elapsed_ms=elapsed_ms)
                self.assertEqual(reply, baseline[:16] + struct.pack("<I", expected) + baseline[20:])

    def test_malformed_and_shifted_replies_fail(self):
        rows = [(3, 12000, 100), (4, 12000, 600)]
        grid, blob = self.compare(dat_grid(rows), mirror(0x02000002))
        for offset in (0, 4, 8, 12, 20, 22, 24, 28, 40):
            bad = bytearray(blob)
            bad[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                check_blob(bad, grid)
        # The counter may differ between replies, but must be nonzero.
        check_blob(blob[:16] + struct.pack("<I", 1) + blob[20:], grid)
        for bad in (blob[:16] + bytes(4) + blob[20:], blob[:-1], blob + b"\0"):
            with self.assertRaises(ValueError):
                check_blob(bad, grid)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tests/verify_prolink.py PATH_TO_PROLINK_CHECKOUT")
    PROLINK = Path(sys.argv.pop()).resolve()
    unittest.main(verbosity=2)
