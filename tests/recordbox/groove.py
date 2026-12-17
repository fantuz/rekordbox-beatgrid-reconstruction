"""Independent human drum performances for offline grid regression tests.

Google LLC, Groove MIDI Dataset v1.0.0, CC BY 4.0.
https://magenta.withgoogle.com/datasets/groove
https://creativecommons.org/licenses/by/4.0/
Use the first 20 seconds of each recording, downmixed to mono. Parse the
original MIDI kick events directly. No audio or annotation data are bundled.
"""

import csv
import hashlib
import io
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import wave
import zipfile
import zlib

import numpy as np


ROOT = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0"
MIDI_SHA = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"
SECONDS = 20
# Name, performance, start and byte count of an HTTP range in Google's ZIP,
# SHA-256 of that exact compressed range. No 5 GB archive download required.
SELECTION = [
    ("disco", "drummer1/session3/7", 1332840781, 8675232,
     "4b7cf590b1203ab625be5d83e329f8667bdb243345837899452d4f05df358438"),
    ("funk", "drummer8/eval_session/1", 42672725, 3733359,
     "6701f204d227a84f7e8539783d986070ec9928ec369254fb41557ec1b06ce14a"),
    ("rock", "drummer7/session2/53", 2922125881, 4570961,
     "9f58be7dd822ce1c75631f533464c12d4aeaaef2d8316564d7e75af7d04c5e6c"),
    ("hiphop", "drummer7/session2/93", 3158546048, 4053965,
     "7a7a63c0213924221460082ce2f81fde56d95471666245551c6aafea70693aad"),
    ("pop", "drummer5/eval_session/7", 4066168034, 3210408,
     "8326156539b821abb7363f1ef3d446ab82e6b626a6b1354261619d128a95704d"),
]

# Selected by metadata before inspecting audio or kick labels. All five are
# in the test split. Keep the analysis protocol identical across cohorts.
HOLDOUT = [
    ("holdout-rock120", "drummer3/session1/11", 5056157215, 1530631,
     "34aff14080993540ba4f7b6b17d5161bda64a881355d6efd3bae9ab99b3b9b19"),
    ("holdout-soul", "drummer5/eval_session/3", 4061119345, 5048828,
     "4db010ef35889eb206f8335c36f1ba70fe73b5a1919b5dd8f90c7fe73fbcf162"),
    ("holdout-fusion", "drummer7/session2/112", 3030215617, 5462352,
     "262ef187be132ac65ebb34549f07ca62df9e9acc237ba7942d4b305fb805b7d9"),
    ("holdout-funk105", "drummer8/eval_session/2", 31688045, 4574674,
     "0eb0d3d516b541e6f4b6ffac1f483b9be9cf68bff94c6c710c0b1641ab67e44a"),
    ("holdout-rock100", "drummer9/session1/7", 3579844010, 1620995,
     "e21894a0a3c1d039e90cb8ec36308dd44feaf7383e1b96285bd59cc68eac3d24"),
]


def checked(path, sha, size, offset=None, download=False):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing. Enable the explicit download option first.")
        request = Request(ROOT + ("-midionly.zip" if offset is None else ".zip"))
        if offset is not None:
            request.add_header("Range", f"bytes={offset}-{offset + size - 1}")
        with urlopen(request, timeout=60) as response:
            if offset is not None and response.status != 206:
                raise ValueError("Range request was not honored. Refusing full archive.")
            raw = response.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Unrecognized download for {path.name}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Cache mismatch for {path.name}")
    return data


def decode_clip(block, audio_name):
    # Pinned local ZIP file header with method 8 (DEFLATE).
    name_len, extra_len = struct.unpack_from("<HH", block, 26)
    start = 30 + name_len + extra_len
    if (block[:4] != b"PK\x03\x04" or block[8:10] != b"\x08\x00"
            or block[30:30 + name_len].decode() != "groove/" + audio_name):
        raise ValueError("Unexpected ZIP entry")
    wav = zlib.decompress(block[start:], -15)
    if zlib.crc32(wav) != struct.unpack_from("<I", block, 14)[0]:
        raise ValueError("Wrong WAV CRC")
    with wave.open(io.BytesIO(wav), "rb") as f:
        rate = f.getframerate()
        channels = f.getnchannels()
        if rate != 44100 or f.getsampwidth() != 2 or channels not in (1, 2):
            raise ValueError("Expected 44.1 kHz 16-bit mono or stereo PCM")
        samples = np.frombuffer(f.readframes(rate * SECONDS), dtype="<i2")
        mono = samples.reshape((rate * SECONDS, channels)).mean(axis=1, dtype=np.float32)
    return rate, mono / np.float32(32768)


def midi_kicks(raw, bpm):
    # Minimal format-0 MIDI parser for the pinned single-tempo drum tracks.
    f = io.BytesIO(raw)
    if f.read(12) != b"MThd\x00\x00\x00\x06\x00\x00\x00\x01":
        raise ValueError("Expected SMF format 0")
    ppq = int.from_bytes(f.read(2), "big")
    if not (0 < ppq < 32768) or f.read(4) != b"MTrk":
        raise ValueError("Unexpected MIDI timing")
    size = int.from_bytes(f.read(4), "big")
    end = f.tell() + size

    def varlen():
        n = 0
        for _ in range(4):
            b = f.read(1)[0]
            n = (n << 7) | (b & 127)
            if b < 128:
                return n
        raise ValueError("Invalid MIDI integer")

    ticks, status, period = 0, None, None
    kicks = []
    while f.tell() < end:
        ticks += varlen()
        b = f.read(1)[0]
        if b == 255:
            kind = f.read(1)[0]
            data = f.read(varlen())
            if kind == 81:
                if ticks != 0 or period is not None:
                    raise ValueError("Unexpected tempo change")
                period = int.from_bytes(data, "big")
            status = None
            continue
        if b >= 128:
            status = b
            b = f.read(1)[0]
        if status is None or not 128 <= status < 240:
            raise ValueError("Unexpected MIDI message")
        if status & 240 not in (192, 208):
            velocity = f.read(1)[0]
            if status == 153 and b == 36 and velocity:
                kicks.append(ticks)
    if not kicks or period is None or abs(60000000 / period - bpm) > .01:
        raise ValueError("Missing kicks or inconsistent tempo metadata")
    return period, [round(t * period / ppq) for t in kicks if t * period < SECONDS * 1e6 * ppq]


def signals(cache, download=False, *, holdout=False):
    """Yield sample name, rate, mono PCM, clock and kick labels in microseconds."""
    cache = Path(cache)
    data = checked(cache / "midi.zip", MIDI_SHA, 3260318, download=download)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        with archive.open("groove/info.csv") as f:
            info = {r["id"]: r for r in csv.DictReader(io.TextIOWrapper(f))}
        for name, identifier, start, size, expected in (HOLDOUT if holdout else SELECTION):
            row = info[identifier]
            if holdout and row["split"] != "test":
                raise ValueError("Holdout must use test performances")
            period, attacks = midi_kicks(archive.read("groove/" + row["midi_filename"]),
                                        int(row["bpm"]))
            raw = checked(cache / f"{name}.bin", expected, size, start, download)
            rate, pcm = decode_clip(raw, row["audio_filename"])
            yield name, rate, pcm, dict(id=identifier, split=row["split"], bpm=int(row["bpm"]),
                                       period_us=period, kicks_us=attacks)
