"""Build a portable Beatgrid Studio page using Python and a Rust WASM target."""
import base64
from pathlib import Path
import subprocess
import tempfile

WEB = Path(__file__).resolve().parent


def compile_tempo(output):
    subprocess.run([
        "rustc", "--edition=2021", "--target", "wasm32-unknown-unknown",
        "--crate-type=cdylib", "-C", "opt-level=s", "-C", "panic=abort",
        "-C", "strip=symbols", str(WEB / "tempo.rs"), "-o", str(output)
    ], check=True)


def build():
    source = (WEB / "studio.html").read_text(encoding="utf-8")
    adapter = (WEB / "adaptive.js").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        module = Path(tmp) / "tempo.wasm"
        compile_tempo(module)
        payload = base64.b64encode(module.read_bytes()).decode("ascii")
    page = source.replace("/* TEMPO_ADAPTER */", adapter).replace("TEMPO_MODULE", payload)
    path = WEB / "dist" / "index.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(page, encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(build())
