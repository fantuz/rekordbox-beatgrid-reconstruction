"""Read the beat records and the timestamp precision present in an ANLZ pair."""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np


@dataclass
class ReferenceGrid:
    bars: np.ndarray
    bpm100: np.ndarray
    time_us: np.ndarray
    resolution_us: int


def _sections(path: Path, wanted: tuple[bytes, ...]) -> dict[bytes, bytes]:
    sections = {}
    with path.open("rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        prefix = file.read(12)
        if len(prefix) != 12 or prefix[:4] != b"PMAI":
            raise ValueError(f"{path}: invalid PMAI header")
        header, total = struct.unpack_from(">II", prefix, 4)
        if not 12 <= header <= total == size:
            raise ValueError(f"{path}: invalid PMAI length")
        at = header
        while at < size:
            file.seek(at)
            prefix = file.read(12)
            if len(prefix) != 12:
                raise ValueError(f"{path}: incomplete section header")
            tag, header, length = struct.unpack(">4sII", prefix)
            if not 12 <= header <= length <= size - at:
                raise ValueError(f"{path}: invalid {tag!r} section length")
            if tag in wanted:
                if tag in sections:
                    raise ValueError(f"{path}: duplicate {tag!r} section")
                section = prefix + file.read(length - 12)
                if len(section) != length:
                    raise ValueError(f"{path}: incomplete {tag!r} section")
                sections[tag] = section
            at += length
    return sections


def read_grid(dat_path: Path, ext_path: Path | None = None) -> ReferenceGrid:
    """Keep DAT precision when the optional fractional table is absent or cleared."""
    dat = _sections(dat_path, (b"PQTZ", b"PPTH"))
    q = dat.get(b"PQTZ", b"")
    if len(q) < 24 or struct.unpack_from(">I", q, 4)[0] != 24:
        raise ValueError(f"{dat_path}: missing or invalid PQTZ header")
    count = struct.unpack_from(">I", q, 20)[0]
    if len(q) != 24 + 8 * count:
        raise ValueError(f"{dat_path}: PQTZ count disagrees with its length")
    records = np.frombuffer(q, dtype=[("bar", ">u2"), ("bpm", ">u2"), ("ms", ">u4")],
                            count=count, offset=24)
    bars = records["bar"].astype(np.int64)
    bpms = records["bpm"].astype(np.int64)
    ms = records["ms"].astype(np.int64)
    coarse = ReferenceGrid(bars, bpms, ms * 1000, 1000)
    if ext_path is None or not ext_path.exists():
        return coarse
    ext = _sections(ext_path, (b"PQT2", b"PPTH"))
    if b"PPTH" in dat and b"PPTH" in ext and dat[b"PPTH"] != ext[b"PPTH"]:
        raise ValueError(f"{ext_path}: DAT and EXT refer to different media paths")
    if b"PQT2" not in ext:
        return coarse
    p = ext[b"PQT2"]
    if len(p) < 56 or struct.unpack_from(">I", p, 4)[0] != 56:
        raise ValueError(f"{ext_path}: invalid PQT2 header")
    revision = struct.unpack_from(">I", p, 16)[0]
    if revision not in (0x01000002, 0x02000002):
        raise ValueError(f"{ext_path}: unsupported PQT2 revision {revision:#010x}")
    n, checksum = struct.unpack_from(">II", p, 40)
    if len(p) != 56 + 2 * n:
        raise ValueError(f"{ext_path}: PQT2 count disagrees with its length")
    if revision == 0x02000002 and n == 0:
        # A desktop grid edit can clear the entire mirror, including its anchors.
        if any(p[12:16]) or any(p[20:]):
            raise ValueError(f"{ext_path}: inconsistent cleared PQT2 header")
        return coarse
    if n != count:
        raise ValueError(f"{ext_path}: PQT2 count {n} differs from PQTZ count {count}")
    anchors = q[24:32] + q[-8:] if count else bytes(16)
    entry_sum = int(bars.sum() + bpms.sum() + ms.sum()) & 0xFFFFFFFF
    if p[24:40] != anchors or checksum != entry_sum:
        raise ValueError(f"{ext_path}: PQT2 anchors or checksum disagree with PQTZ")
    fractions = np.frombuffer(p, dtype=">u2", count=n, offset=56)
    if (fractions >= 1000).any():
        raise ValueError(f"{ext_path}: PQT2 microsecond fraction outside 0..999")
    return ReferenceGrid(bars, bpms, coarse.time_us + fractions, 1)
