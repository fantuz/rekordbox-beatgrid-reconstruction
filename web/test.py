"""Run the browser algorithm against the native Python functions and fixtures."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from build import WEB, compile_tempo

sys.path[:0] = [str(WEB.parent), str(WEB.parent / "tests")]
import adaptive
import focus
from test_focus import pulses


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        module = root / "tempo.wasm"
        compile_tempo(module)
        cases = {"wasm": str(module), "intervals": [], "scans": []}
        for times in ([.25, .75, 1.25, 3.25, 5.25, 7.25, 9.25, 11.25, 11.95],
                      [.1, .6, 1.101, 1.6, 2.3, 3.0, 3.7, 4.4],
                      np.cumsum(np.linspace(.48, .68, 24))):
            cases["intervals"].append(dict(times=list(times), labels=adaptive.local_tempos(times).tolist()))
        for rate in (24000, 44100, 48000):
            for variable in (False, True):
                times = np.arange(.25, 32, .5)
                if variable:
                    times = np.r_[times, 32.25 + .6 * np.arange(53)]
                pcm = pulses(rate, times, 64 if variable else 32)
                path = root / f"{rate}-{variable}.f32"
                pcm.tofile(path)
                cases["scans"].append(dict(
                    file=str(path), rate=rate, beats=times.tolist(),
                    mode=adaptive.choose_mode(pcm, rate),
                    pulse=asdict(focus.legacy_pulse(pcm[:8 * rate], rate)),
                    tempos=[[8, 120], [-8, 100 if variable else 120]],
                ))
        subprocess.run(["node", str(WEB / "test.cjs")], input=json.dumps(cases), text=True, check=True)


if __name__ == "__main__":
    main()
