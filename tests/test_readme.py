"""Keep the README badges tied to files and settings the repository contains."""

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/fantuz/rekordbox-beatgrid-reconstruction"


class Badges(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.links.append({"href": attrs["href"]})
        elif tag == "img":
            self.links[-1].update(src=attrs["src"], alt=attrs["alt"])


def heading_anchors(markdown):
    anchors = set()
    for line in markdown.splitlines():
        match = re.match(r"#{1,6} (.+)", line)
        if match:
            slug = re.sub(r"[^\w\- ]", "", match.group(1).strip().lower())
            anchors.add(slug.replace(" ", "-"))
    return anchors


class ReadmeBadgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        block = re.search(r"<!-- project-badges:start -->(.*?)<!-- project-badges:end -->",
                          cls.readme, re.DOTALL)
        parser = Badges()
        parser.feed(block.group(1))
        cls.badges = parser.links
        cls.checks = (ROOT / ".github/workflows/beatgrid-checks.yml").read_text(encoding="utf-8")
        cls.platforms = json.loads((ROOT / ".github/test-platforms.json").read_text(encoding="utf-8"))

    def test_every_badge_has_an_image_and_description(self):
        self.assertGreaterEqual(len(self.badges), 15)
        for badge in self.badges:
            self.assertTrue(badge.get("src") and badge.get("alt"), badge)

    def test_local_links_and_sections_exist(self):
        anchors = heading_anchors(self.readme)
        for badge in self.badges:
            href = badge["href"]
            if href.startswith("#"):
                self.assertIn(href[1:], anchors, href)
            elif not href.startswith("https://"):
                self.assertTrue((ROOT / href).is_file(), href)

    def test_workflow_badges_name_committed_workflows(self):
        for badge in self.badges:
            match = re.fullmatch(re.escape(REPO) + r"/actions/workflows/([\w.-]+\.yml)/badge\.svg\?branch=main",
                                 badge["src"])
            if match:
                self.assertTrue((ROOT / ".github/workflows" / match.group(1)).is_file(), badge["src"])
                self.assertTrue(badge["href"].startswith(f"{REPO}/actions/workflows/{match.group(1)}"), badge)

    def test_ci_matrix_reads_the_platform_list(self):
        self.assertIn("matrix: ${{ fromJSON(needs.source.outputs.platforms) }}", self.checks)
        self.assertIn("jq -c \"{include: $filter}\" .github/test-platforms.json", self.checks)
        self.assertEqual([sorted(row) for row in self.platforms], [["numpy", "os", "python"]] * len(self.platforms))

    def test_python_and_platform_badges_match_the_ci_matrix(self):
        versions = [row["python"] for row in self.platforms]
        ci = next(b for b in self.badges if b["src"].startswith("https://img.shields.io/badge/CI-Python"))
        self.assertIn("Python%20" + "%20%7C%20".join(versions) + "-", ci["src"])
        minimum = min(versions, key=lambda v: tuple(map(int, v.split("."))))
        self.assertTrue(any(f"/badge/Python-{minimum}%2B-" in b["src"] for b in self.badges))
        self.assertIn(f"Requires Python {minimum}+", self.readme)

        families = {"ubuntu": "Linux", "macos": "macOS", "windows": "Windows"}
        tested = {families[row["os"].split("-")[0]] for row in self.platforms}
        platform = next(b for b in self.badges if b["src"].startswith("https://img.shields.io/badge/tested-"))
        named = set(platform["src"].split("tested-")[1].rsplit("-", 1)[0].split("%20%7C%20"))
        self.assertEqual(named, tested)


if __name__ == "__main__":
    unittest.main()
