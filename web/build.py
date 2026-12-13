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
        # Rust can retain the source name in panic messages even after stripping.
        "-C", "strip=symbols", "tempo.rs", "-o", str(Path(output).resolve())
    ], cwd=WEB, check=True)


def build():
    source = (WEB / "studio.html").read_text(encoding="utf-8")
    adapter = (WEB / "adaptive.js").read_text(encoding="utf-8")
    if source.count("/* TEMPO_ADAPTER */") != 1 or source.count("TEMPO_MODULE") != 1:
        raise ValueError("Expected one adapter and one WebAssembly slot in studio.html")
    with tempfile.TemporaryDirectory() as tmp:
        module = Path(tmp) / "tempo.wasm"
        compile_tempo(module)
        code = module.read_bytes()
        if any(name.encode() in code for name in {str(WEB), WEB.as_posix()}):
            raise ValueError("WebAssembly contains the absolute checkout path")
        payload = base64.b64encode(code).decode("ascii")
    page = source.replace("/* TEMPO_ADAPTER */", adapter).replace("TEMPO_MODULE", payload)
    path = WEB / "dist" / "index.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(page, encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(build())
