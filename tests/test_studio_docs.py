"""Check that the Studio guide states the limits the page enforces."""

from pathlib import Path
import re
import unittest


WEB = Path(__file__).resolve().parents[1] / "web"


def number(pattern, source):
    match = re.search(pattern, source)
    if not match:
        raise AssertionError(f"studio.html no longer matches {pattern!r}")
    return int(match.group(1))


class StudioLimitsDocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (WEB / "studio.html").read_text(encoding="utf-8")
        guide = (WEB / "README.md").read_text(encoding="utf-8")
        start = guide.index("\n## Long audio files and detector JSON\n")
        end = guide.find("\n## ", start + 1)
        cls.section = " ".join(guide[start:end if end > 0 else None].split())

    def assertDocumented(self, text):
        self.assertIn(text, self.section)

    def test_timeline_and_decoding_limits(self):
        hours = number(r"MAX_TIME=(\d+)\*3600", self.page)
        seconds = number(r"if\(duration<=(\d+)&&file\.size<=\d+\*MiB\)", self.page)
        mib = number(r"if\(duration<=\d+&&file\.size<=(\d+)\*MiB\)", self.page)
        self.assertEqual(seconds % 60, 0)
        self.assertDocumented(f"up to {hours} hours")
        self.assertDocumented(f"up to {seconds // 60} minutes and {mib} MiB")

    def test_streamed_wav_preview(self):
        block = number(r"chunk=Math\.floor\((\d+)\*MiB/stride\)", self.page)
        preview = number(r"end=Math\.min\(frames,rate\*(\d+)\)", self.page)
        low = number(r"if\(rate<(\d+)\|\|rate>\d+", self.page)
        high = number(r"if\(rate<\d+\|\|rate>(\d+)", self.page)
        self.assertDocumented(f"blocks of up to {block} MiB")
        self.assertDocumented(f"first {preview} seconds")
        self.assertDocumented(f"{low // 1000} to {high // 1000} kHz")

    def test_detector_json_limits(self):
        mib = number(r"if\(file\.size>(\d+)\*MiB\)throw Error\('Select a JSON file", self.page)
        beats = number(r"MAX_BEATS=(\d+)", self.page)
        self.assertDocumented(f"up to {mib} MiB")
        self.assertDocumented(f"{beats:,} beats per list")
        # The page's own help text must agree with the guide.
        self.assertIn(f"up to {mib} MiB and {beats:,} beats per grid", self.page)

    def test_publishing_note(self):
        self.assertDocumented("`gh-pages`")
        self.assertDocumented("does not update the live page")


if __name__ == "__main__":
    unittest.main()
