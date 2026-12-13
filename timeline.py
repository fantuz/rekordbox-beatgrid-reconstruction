"""Decode the first audio stream with a bounded RAM working set and explicit origin."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

BR1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
BR2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)


def _frame(data, p):
    if p + 4 > len(data):
        return None
    header = int.from_bytes(data[p:p + 4], "big")
    version = (header >> 19) & 3
    layer = (header >> 17) & 3
    br, sr = (header >> 12) & 15, (header >> 10) & 3
    if (header >> 21 != 2047 or version not in (2, 3) or layer != 1
            or br in (0, 15) or sr == 3):
        return None
    rate = (44100, 48000, 32000)[sr] // (1 if version == 3 else 2)
    samples = 1152 if version == 3 else 576
    bitrate = (BR1 if version == 3 else BR2)[br] * 1000
    length = (samples * bitrate) // (8 * rate) + ((header >> 9) & 1)
    return length, samples, rate, (header >> 6) & 3


def leading_frame(data):
    """Inspect three compatible Layer III headers. None means inconclusive."""
    p = 0
    while (p := data.find(b"\xff", p)) >= 0:
        first = _frame(data, p)
        if first:
            length, samples, rate, channels = first
            second = _frame(data, p + length)
            third = _frame(data, p + length + second[0]) if second else None
            if third and first[1:] == second[1:] == third[1:]:
                mono = channels == 3
                side = (17 if mono else 32) if samples == 1152 else (9 if mono else 17)
                tag = data[p + 4 + side:p + 12 + side]
                tagged = (len(tag) == 8 and (tag[:4] == b"Info"
                          or (tag[:4] == b"Xing" and tag[7] & 1)))
                vbri = data[p + 36:p + 40] == b"VBRI"
                return (samples if tagged or vbri else 0), rate
        p += 1
    return None


def read_lead(path):
    """Skip leading ID3 tags without reading embedded artwork into RAM."""
    with Path(path).open("rb") as stream:
        for _ in range(32):
            tag = stream.read(10)
            if tag[:3] != b"ID3":
                stream.seek(-len(tag), 1)
                head = stream.read(8192)
                result = leading_frame(head)
                if result is not None:
                    return result
                return leading_frame(head + stream.read(4 * 1024**2 - len(head)))
            if len(tag) != 10 or tag[3] not in (2, 3, 4) or any(x >= 128 for x in tag[6:]):
                return None
            size = 0
            for byte in tag[6:]:
                size = (size << 7) | byte
            stream.seek(size + (10 if tag[3] == 4 and tag[5] & 16 else 0), 1)
    return None


def origin(path, rate, timeline):
    """Map ffprobe's actual front trim and the matching metadata frame once."""
    if timeline not in ("decoder", "rekordbox"):
        raise ValueError("unsupported timeline")
    info = dict(timeline=timeline, lead_samples=0, skipped_samples=0,
                padding_samples=0, timing_source="decoder")
    if timeline == "decoder":
        return info
    args = ["ffprobe", "-v", "error", "-select_streams", "a:0",
            "-read_intervals", "%+#1", "-show_packets", "-show_streams",
            "-show_entries", "stream=codec_name,sample_rate:packet_side_data=skip_samples",
            "-of", "json", str(path)]
    result = json.loads(subprocess.check_output(args))
    stream = result["streams"][0]
    if stream.get("codec_name") != "mp3":
        info["timing_source"] = "non-mp3"
        return info
    hz = int(stream["sample_rate"])
    frames = read_lead(path)
    if not frames or frames[1] != hz:
        info["timing_source"] = "unrecognized-mp3"
        return info
    packet = next(iter(result.get("packets", [])), {})
    trims = [int(d["skip_samples"]) for d in packet.get("side_data_list", [])
             if "skip_samples" in d]
    skip = trims[0] if trims else 0
    if not 0 <= skip <= hz or len(trims) > 1:
        raise ValueError("ambiguous or excessive decoder trim")
    lead = frames[0]
    info.update(timing_source="mp3", source_rate=hz, lead_samples=lead,
                skipped_samples=skip, padding_samples=((skip + lead) * rate + hz // 2) // hz)
    return info


@contextmanager
def decode(path, rate, seconds, timeline):
    """Spool PCM to a private temporary file. Release the view before closing."""
    info = origin(path, rate, timeline)
    limit = int(seconds * rate) if seconds else None
    pad = info["padding_samples"]
    if limit is not None:
        pad = min(pad, limit)
    info["padding_samples"] = pad
    with tempfile.TemporaryFile() as pcm:
        if pad:
            pcm.write(bytes(pad * 4))
            pcm.flush()
        if limit is None or limit > pad:
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                   "-map", "0:a:0", "-ac", "1", "-ar", str(rate)]
            if limit is not None:
                cmd += ["-t", f"{(limit - pad) / rate:.9f}"]
            subprocess.run(cmd + ["-f", "f32le", "pipe:1"], check=True, stdout=pcm)
        size = pcm.seek(0, 2) // 4
        if limit is not None:
            size = min(size, limit)
        if not size:
            yield np.empty(0, dtype=np.float32), info
            return
        signal = np.memmap(pcm, mode="r", dtype="<f4", shape=(size,))
        try:
            yield signal, info
        finally:
            signal._mmap.close()
