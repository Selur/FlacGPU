"""Differential check: two flacgpu binaries must produce byte-identical FLAC files; also reports the speedup.

Usage: python tools/diffcheck.py --base OLD.exe [--new NEW.exe] [--levels 0,5,8,11] [--args "..."] [--new-args "..."] file.wav [...]
Exit code 1 if any output differs.
"""

import argparse
import filecmp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def encode(exe, src, out, level, extra):
    lax = ["--lax"] if level > 8 else []
    cmd = [str(exe), str(src), "-o", str(out), f"-{level}", "-f", "-q", *lax, *extra]
    start = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"{exe} failed: {res.stderr.decode(errors='replace')[-400:]}")
    return time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", default=str(ROOT / "target" / "release" / ("flacgpu.exe" if os.name == "nt" else "flacgpu")))
    ap.add_argument("--levels", default="0,5,8,11")
    ap.add_argument("--args", default="", help="extra encoder arguments for both binaries")
    ap.add_argument("--new-args", default="", help="extra arguments for the new binary only (e.g. --backend opencl)")
    ap.add_argument("--work", default=os.environ.get("FLACGPU_BENCH_TMP", str(ROOT / "target" / "bench-work")))
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    extra = args.args.split()
    failed = False
    print("| file | level | base (s) | new (s) | speedup | identical |")
    print("|---|---:|---:|---:|---:|---|")
    for f in args.files:
        src = Path(f)
        for level in (int(x) for x in args.levels.split(",")):
            a, b = work / f"{src.stem}.base.flac", work / f"{src.stem}.new.flac"
            ta = encode(args.base, src, a, level, extra)
            tb = encode(args.new, src, b, level, extra + args.new_args.split())
            same = filecmp.cmp(a, b, shallow=False)
            failed |= not same
            print(f"| {src.name} | {level} | {ta:.2f} | {tb:.2f} | {ta / tb:.2f}x | {'yes' if same else 'NO'} |")
            sys.stdout.flush()
            a.unlink()
            b.unlink()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
