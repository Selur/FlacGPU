"""Performance regression check: times fixed encodes and compares them with a recorded baseline.

Usage:
  python tools/perfcheck.py --record          # store the current timings as baseline for this machine
  python tools/perfcheck.py [--tolerance 0.15] # fail if any case is slower than baseline * (1 + tolerance)
Corpus: $FLACGPU_BENCH_DIR (required; holds the files named in CASES).
Baseline file: $FLACGPU_PERF_BASELINE or target/perf-baseline.json (machine-specific).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = Path(os.environ.get("FLACGPU_BIN", ROOT / "target" / "release" / ("flacgpu.exe" if os.name == "nt" else "flacgpu")))
BENCH = Path(os.environ.get("FLACGPU_BENCH_DIR", ""))
BASELINE = Path(os.environ.get("FLACGPU_PERF_BASELINE", ROOT / "target" / "perf-baseline.json"))
CASES = [
    ("movie-stereo16.wav", 5, "cpu"),
    ("movie-stereo16.wav", 8, "cpu"),
    ("movie-stereo16.wav", 8, "auto"),
    ("movie-stereo16.wav", 11, "auto"),
    ("truehd.wav", 8, "auto"),
    ("dtsma-7.1-24-96.wav", 11, "auto"),
]


def measure(name, level, backend, runs):
    out = BENCH / "out" / "perf.flac"
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        subprocess.run([str(EXE), str(BENCH / name), "-o", str(out), f"-{level}", "--lax", "-f", "-q",
                        "--backend", backend], check=True)
        best = min(best, time.perf_counter() - start)
    out.unlink()
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--tolerance", type=float, default=0.15)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    if not BENCH.name:
        sys.exit("set FLACGPU_BENCH_DIR to the directory with the benchmark corpus")
    results = {f"{n} L{l} {b}": measure(n, l, b, args.runs) for n, l, b in CASES}
    if args.record:
        BASELINE.write_text(json.dumps({"host": platform.node(), "results": results}, indent=2))
        print(f"baseline recorded: {BASELINE}")
        return
    base = json.loads(BASELINE.read_text())
    if base["host"] != platform.node():
        print(f"warning: baseline was recorded on {base['host']}")
    failed = False
    for key, secs in results.items():
        ref = base["results"].get(key)
        verdict = "new" if ref is None else ("SLOWER" if secs > ref * (1 + args.tolerance) else "ok")
        failed |= verdict == "SLOWER"
        print(f"{key:<32} {secs:7.2f} s  baseline {ref if ref is None else f'{ref:.2f}'}  {verdict}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
