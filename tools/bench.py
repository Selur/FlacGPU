"""Compare flacgpu with reference flac and CUETools FLACCL: size, wall time, and flac -t validity.

Usage: python tools/bench.py [--levels 5,8] [--runs 1] [--work DIR] file.wav [...]
Encoders: FLACGPU_BIN (default: the release build), FLACGPU_REF_FLAC (default: flac in PATH),
FLACGPU_FLACCL (CUETools FLACCL; compared only when set).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLACGPU = Path(os.environ.get("FLACGPU_BIN", ROOT / "target" / "release" / ("flacgpu.exe" if os.name == "nt" else "flacgpu")))
REF_FLAC = Path(os.environ.get("FLACGPU_REF_FLAC") or shutil.which("flac") or "flac")
FLACCL = Path(os.environ.get("FLACGPU_FLACCL", ""))


def encoders(level):
    lax = ["--lax"] if level > 8 else []
    yield f"flacgpu -{level}", lambda i, o: [str(FLACGPU), i, "-o", o, f"-{level}", "-f", "-q", *lax]
    if REF_FLAC.exists() and level <= 8:
        yield f"flac -{level}", lambda i, o: [str(REF_FLAC), i, "-o", o, f"-{level}", "-f", "-s"]
    if FLACCL.name and FLACCL.exists():
        yield f"FLACCL -{level}", lambda i, o: [str(FLACCL), i, "-o", o, f"-{level}", "-q", *lax]


def run(cmd):
    start = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True)
    elapsed = time.perf_counter() - start
    if res.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {res.stderr.decode(errors='replace')[-400:]}")
    return elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--levels", default="5,8")
    ap.add_argument("--runs", type=int, default=1, help="timed runs; the fastest counts")
    ap.add_argument("--work", default=os.environ.get("FLACGPU_BENCH_TMP", str(ROOT / "target" / "bench-work")))
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in args.levels.split(",")]

    print("| file | encoder | size (bytes) | vs flac | time (s) | valid |")
    print("|---|---|---:|---:|---:|---|")
    for f in args.files:
        src = Path(f)
        for level in levels:
            rows = []
            for name, make in encoders(level):
                out = work / f"{src.stem}.{name.replace(' ', '').replace('-', '_')}.flac"
                best = min(run(make(str(src), str(out))) for _ in range(args.runs))
                valid = subprocess.run([str(REF_FLAC), "-t", "-s", "-w", str(out)], capture_output=True).returncode == 0
                rows.append((name, out.stat().st_size, best, valid))
                out.unlink()
            ref = next((s for n, s, _, _ in rows if n.startswith("flac ")), None)
            for name, size, secs, valid in rows:
                rel = f"{(size / ref - 1) * 100:+.2f}%" if ref else "-"
                print(f"| {src.name} | {name} | {size} | {rel} | {secs:.2f} | {'yes' if valid else 'NO'} |")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
