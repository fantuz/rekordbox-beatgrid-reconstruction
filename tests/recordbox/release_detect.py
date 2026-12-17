"""Run one Beatgrid checkout's Auto detector on already decoded mono PCM."""
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def main():
    source = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(source))
    import detect

    if Path(detect.__file__).resolve().parent != source:
        raise RuntimeError("unexpected detector import")
    pcm = np.fromfile(sys.argv[2], dtype="<f4")
    rate = int(sys.argv[3])

    def decode(path, requested_rate, *unused):
        if requested_rate != rate:
            raise ValueError("PCM rate differs from the requested analysis rate")
        return contextlib.nullcontext((pcm, {}))

    detect.timeline.decode = decode
    detect.focus.source_rate = lambda path: rate
    start = time.perf_counter_ns()
    report = detect.analyze_file(sys.argv[2], mode="auto")
    elapsed = (time.perf_counter_ns() - start) // 1000
    info = report["analysis"]
    print(json.dumps(dict(us=elapsed, route=[info.get("mode"), info.get("fallback", "")],
                          beats=[[row["us"], row["bar"], row["bpm"]]
                                 for row in report["grid"]["beats"]])))


if __name__ == "__main__":
    main()
