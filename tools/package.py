"""Builds a release binary and packs it with README, LICENSE and third-party licenses.

Usage: python tools/package.py [--features metal] [--no-default-features]
Output: dist/flacgpu-<version>-<os>-<arch>[-cpu].zip, e.g. flacgpu-0.2.2-macos-arm64.zip
"""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Release names for Rust host triples; an unknown triple keeps its Rust name.
OS_NAMES = {"apple-darwin": "macos", "pc-windows-msvc": "windows", "unknown-linux-gnu": "linux"}
ARCH_NAMES = {"aarch64": "arm64", "x86_64": "x64"}


def platform_name(host):
    """'aarch64-apple-darwin' -> 'macos-arm64'."""
    arch, _, system = host.partition("-")
    if system not in OS_NAMES or arch not in ARCH_NAMES:
        return host
    return f"{OS_NAMES[system]}-{ARCH_NAMES[arch]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="")
    ap.add_argument("--no-default-features", action="store_true")
    args = ap.parse_args()
    cmd = ["cargo", "build", "--release", "-p", "flacgpu"]
    if args.features:
        cmd += ["--features", args.features]
    if args.no_default_features:
        cmd.append("--no-default-features")
    subprocess.check_call(cmd, cwd=ROOT)
    host = next(l.split(": ")[1] for l in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
                if l.startswith("host: "))
    meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT))
    version = next(p["version"] for p in meta["packages"] if p["name"] == "flacgpu")
    exe = ROOT / "target" / "release" / ("flacgpu.exe" if "windows" in host else "flacgpu")
    flavour = "-cpu" if args.no_default_features else ""
    out = ROOT / "dist" / f"flacgpu-{version}-{platform_name(host)}{flavour}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(exe, exe.name)
        for doc in ["README.md", "LICENSE", "THIRD_PARTY_LICENSES.md"]:
            z.write(ROOT / doc, doc)
    print(out)


if __name__ == "__main__":
    main()
