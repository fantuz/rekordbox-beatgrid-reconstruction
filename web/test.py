"""Build Studio and test its packaged algorithm against native Python fixtures."""
import argparse
import base64
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from build import WEB, build

sys.path[:0] = [str(WEB.parent), str(WEB.parent / "tests")]
import adaptive
import focus
from test_focus import pulses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true", help="also exercise the HTML in an offline browser")
    args = parser.parse_args()
    page = build()
    payload, = re.findall(r"atob\('([A-Za-z0-9+/=]+)'\)", page.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("pulse", "meter", "bar"):
            binary = root / (name + ("-tests.exe" if sys.platform == "win32" else "-tests"))
            subprocess.run(["rustc", "--edition=2021", "--test", str(WEB / f"{name}.rs"),
                            "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
        module = root / "tempo.wasm"
        module.write_bytes(base64.b64decode(payload, validate=True))
        cases = {"wasm": str(module), "intervals": [], "scans": []}
        for times in ([.25, .75, 1.25, 3.25, 5.25, 7.25, 9.25, 11.25, 11.95],
                      [.1, .6, 1.101, 1.6, 2.3, 3.0, 3.7, 4.4],
                      np.cumsum(np.linspace(.48, .68, 24))):
            cases["intervals"].append(dict(times=list(times), labels=adaptive.local_tempos(times).tolist()))
        for rate in (24000, 44100, 48000):
            for name in ("steady", "step", "rest"):
                times = np.arange(.25, 32, .5)
                if name == "step":
                    times = np.r_[times, 32.25 + .6 * np.arange(53)]
                pcm = pulses(rate, times, 64 if name == "step" else 32)
                # Remove three attacks after synthesis so the next accent
                # and its bar label still follow the original four-beat cycle.
                targets = []
                for i, t in enumerate(times):
                    sample = round(t * rate)
                    if name == "rest" and 16 <= i < 19:
                        pcm[sample:sample + round(.16 * rate)] = 0
                    else:
                        targets.append([sample, i % 4 + 1])
                path = root / f"{rate}-{name}.f32"
                pcm.tofile(path)
                cases["scans"].append(dict(
                    file=str(path), name=name, rate=rate, targets=targets,
                    cuts=[round(ms * rate / 1000) for ms in (43, 97, 137, 211, 313, 487)],
                    mode=adaptive.choose_mode(pcm, rate),
                    pulse=asdict(focus.legacy_pulse(pcm[:8 * rate], rate)),
                    tempos=[[8, 120], [-8, 100 if name == "step" else 120]],
                ))
        subprocess.run(["node", str(WEB / "test.cjs")], input=json.dumps(cases), text=True, check=True)
        subprocess.run(["node", str(WEB / "test-pulse.cjs"), str(module)], check=True)
        if args.browser:
            from detect import constant_grid

            # Start on beat three and use a non-integral period to catch a reset
            # of bar position or loss of microseconds in Studio's JSON path.
            beats = [[0.125 + i * 60 / 127.4, (i + 2) % 4 + 1] for i in range(24)]
            fixture = dict(duration=11.25, beats=beats, grid=constant_grid(beats, 11.25))
            subprocess.run(["node", str(WEB / "test-studio.cjs"), str(page)],
                           input=json.dumps(fixture), text=True, check=True)


if __name__ == "__main__":
    main()
