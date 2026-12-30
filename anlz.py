"""Read the beat records and the timestamp precision present in an ANLZ pair."""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ReferenceGrid:
    bars: np.ndarray
    bpm100: np.ndarray
    time_us: np.ndarray
    resolution_us: int
    header_shift_ms: int = 0
    revision: int | None = None
    mirror_state: str = "absent"
    # Explicit Set 1.1 position, one-based in the original DAT beat list.
    bar_origin_beat: int | None = None

    @property
    def raw_time_us(self) -> np.ndarray:
        """Timestamp before the user edit, on the original lattice."""
        return self.time_us - 1000 * self.header_shift_ms

    @property
    def has_preroll(self) -> bool:
        return bool(len(self.time_us) and self.time_us[0] < 0)


MAX_BEATS = 1_000_000
LIMITS = {b"PPTH": 65552, b"PQTZ": 24 + 8 * MAX_BEATS, b"PQT2": 56 + 2 * MAX_BEATS}


def _path(section: bytes | None) -> str | None:
    if section is None:
        return None
    if (len(section) < 20 or len(section) % 2
            or struct.unpack_from(">I", section, 4)[0] != 16
            or struct.unpack_from(">I", section, 12)[0] != len(section) - 16):
        raise ValueError("invalid PPTH media path size")
    value = section[16:].decode("utf-16-be")
    if not value.endswith("\0") or "\0" in value[:-1]:
        raise ValueError("invalid PPTH media path terminator")
    return value[:-1]


def _sections(path: Path, wanted: tuple[bytes, ...]) -> dict[bytes, bytes]:
    sections = {}
    with path.open("rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        prefix = file.read(12)
        if len(prefix) != 12 or prefix[:4] != b"PMAI":
            raise ValueError(f"{path}: invalid PMAI header")
        header, total = struct.unpack_from(">II", prefix, 4)
        if not 28 == header <= total == size:
            raise ValueError(f"{path}: invalid PMAI length")
        at = header
        sections_seen = 0
        while at < size:
            sections_seen += 1
            if sections_seen > 4096:
                raise ValueError(f"{path}: excessive section count")
            file.seek(at)
            prefix = file.read(12)
            if len(prefix) != 12:
                raise ValueError(f"{path}: incomplete section header")
            tag, header, length = struct.unpack(">4sII", prefix)
            if not 12 <= header <= length <= size - at:
                raise ValueError(f"{path}: invalid {tag!r} section length")
            if tag.startswith(b"PQT") and tag not in wanted:
                raise ValueError(f"{path}: misplaced or unsupported {tag!r} timing section")
            if tag in wanted:
                if length > LIMITS[tag]:
                    raise ValueError(f"{path}: excessive {tag!r} length")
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
    if q[12:18] != struct.pack(">IH", 0, 8):
        raise ValueError(f"{dat_path}: unsupported PQTZ revision")
    shift = struct.unpack_from(">h", q, 18)[0]
    count = struct.unpack_from(">I", q, 20)[0]
    if len(q) != 24 + 8 * count:
        raise ValueError(f"{dat_path}: PQTZ count disagrees with its length")
    records = np.frombuffer(q, dtype=[("bar", ">u2"), ("bpm", ">u2"), ("ms", ">u4")],
                            count=count, offset=24)
    bars = records["bar"].astype(np.int64)
    bpms = records["bpm"].astype(np.int64)
    ms = records["ms"].astype(np.int64)
    if ((bars < 1).any() or (bars > 4).any() or (bpms == 0).any()
            or (ms[1:] <= ms[:-1]).any()):
        raise ValueError(f"{dat_path}: invalid bar, tempo or non-increasing PQTZ timestamp")
    # Signed arithmetic preserves negative preroll and the original beat indices.
    # Keep ms unchanged for the raw mirror anchors and wrapping sum below.
    coarse = ReferenceGrid(bars, bpms, (ms + shift) * 1000, 1000, shift)
    media = _path(dat.get(b"PPTH"))
    if ext_path is None or not ext_path.exists():
        return coarse
    ext = _sections(ext_path, (b"PQT2", b"PPTH"))
    if media != _path(ext.get(b"PPTH")):
        raise ValueError(f"{ext_path}: DAT and EXT refer to different media paths")
    if b"PQT2" not in ext:
        return coarse
    p = ext[b"PQT2"]
    if len(p) < 56 or struct.unpack_from(">I", p, 4)[0] != 56:
        raise ValueError(f"{ext_path}: invalid PQT2 header")
    revision = struct.unpack_from(">I", p, 16)[0]
    if revision not in (0x01000002, 0x02000002):
        raise ValueError(f"{ext_path}: unsupported PQT2 revision {revision:#010x}")
    if any(p[12:16] + p[20:24] + p[52:56]):
        raise ValueError(f"{ext_path}: nonzero reserved PQT2 field")
    # PQT2 can retain an explicit bar origin even after its fractions are
    # cleared. It refers to the DAT, including any beats before time zero.
    origin = struct.unpack_from(">I", p, 48)[0]
    if origin > count:
        raise ValueError(f"{ext_path}: PQT2 bar origin outside the PQTZ beat list")
    coarse.bar_origin_beat = origin or None
    n, checksum = struct.unpack_from(">II", p, 40)
    if len(p) != 56 + 2 * n:
        raise ValueError(f"{ext_path}: PQT2 count disagrees with its length")
    if n == 0 and (count > 0 or revision == 0x02000002):
        # rekordbox 7.3.0 can clear either revision without setting a bar origin.
        # A legacy pair with no DAT beats is still an empty grid, handled below.
        if any(p[24:48]):
            raise ValueError(f"{ext_path}: inconsistent cleared PQT2 header")
        coarse.revision = revision
        coarse.mirror_state = "cleared"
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
    if not n:
        coarse.revision = revision
        coarse.mirror_state = "empty"
        return coarse
    return ReferenceGrid(bars, bpms, coarse.time_us + fractions, 1, shift, revision, "populated",
                         bar_origin_beat=coarse.bar_origin_beat)
