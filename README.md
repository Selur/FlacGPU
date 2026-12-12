# FlacGPU

A native, cross-platform FLAC encoder inspired by [FLACCL](https://github.com/LasmGratel/FLACCL), written in Rust. No .NET runtime.

**Status:** multithreaded CPU encoder with runtime-selected AVX2/AVX-512 kernels (portable/NEON elsewhere) an OpenCL GPU backend and a Metal backend for macOS (`--features metal`, validated on Apple M4 Pro). CUDA is not planned: on NVIDIA the same kernel runs through OpenCL.

The GPU evaluates predictor candidates with integer arithmetic only; analysis and the final choice stay on the CPU, so CPU and GPU produce byte-identical files on every device.

Every subframe is chosen by its exact encoded size, and the output decodes bit-exactly with the reference `flac`.

## Speed

flacgpu is not a faster libFLAC. At the same level it evaluates more predictor candidates and picks each subframe by
its exact size, so its files are usually slightly smaller than those of `flac`, but on a fast multicore CPU it takes
longer than a multithreaded `flac` 1.5 at the same level. The GPU backends are mainly a way to move work away from
the CPU: with `--backend opencl` or `metal` the GPU evaluates the candidates and the CPU only analyzes the audio and
writes the file, and `auto` hands work to the GPU when that is faster. This helps most at high levels, on a weaker CPU,
or when the CPU is busy with other work.

`--fast` narrows the search of any level (at most two LPC orders per window, no coefficient precision search,
partition orders up to 6). With it, `-8 --fast` is in the speed class of multithreaded `flac -8` and still produces
slightly smaller files; plain `-8` keeps its wider search and its output.

`--variable-blocksize` lets each block be coded as one frame, two halves or four quarters, whichever is smallest
(above level 3 a quick level-0 pass picks the split, and only the chosen frames get the full search). It helps most on
multichannel film sound and adds noticeable encoding work, most of all at lower levels. On steady material it can
even come out slightly larger, because variable-blocking frame headers carry the sample number instead of the
shorter frame number. With `--lax` it starts from blocks four times as long (16384 samples at 44.1/48 kHz) and cuts
them down to 512 where that is smaller: long blocks suit steady material such as solo piano, the cuts keep busy
passages small. On the test files this made `-9 --lax` about 0.5 % smaller again, at roughly twice the time. Blocks
above 4608 samples are outside the streamable subset at up to 48 kHz, which some hardware players do not accept.

## Usage

```
flacgpu input.wav                     # writes input.flac, level 8
flacgpu input.wav -o out.flac -5      # compression levels -0 .. -11 (9..11 need --lax at <= 48 kHz)
flacgpu input.wav -o out.flac -8 --fast  # narrower search: close to flac -8 in speed, still smaller files
flacgpu *.wav -8                      # several inputs, one after another (each to its own .flac; the GPU is opened once)
flacgpu input.wav -o out.flac -8 -l 12   # maximum LPC order, as flac -l
flacgpu - -o out.flac < input.wav     # stdin
flacgpu input.wav -o - > out.flac     # stdout (no seek table, MD5 left empty)
flacgpu in.flac -o out.flac --copy-tags  # re-encode FLAC, keeping tags, pictures and cue sheet
flacgpu --raw --raw-rate 44100 --raw-channels 2 --raw-bits 16 input.pcm -o out.flac
flacgpu input.wav --backend opencl    # always evaluate on the GPU (auto picks CPU or GPU per batch by measurement)
flacgpu --list-devices                # CPU features, kernels, GPU devices
flacgpu --show-config -8              # effective encoder settings
flacgpu -t *.flac                     # test FLAC files: decode every frame, check CRCs, length and MD5
flacgpu input.wav --benchmark -8      # encode without writing anything and print the speed
```

Options: `--fast` (narrower, much faster search), `--variable-blocksize` (split blocks where that is smaller), `-t/--test` (check a FLAC file instead of encoding), `--benchmark` (encode to nowhere, report the speed), `-V/--verify` (decode every frame and compare), `-b/--block-size`, `-l/--max-lpc-order`, `-p/--padding`, `--lax`, `--no-md5`, `--no-seektable`, `--no-fsync` (skip flushing the file to disk before it replaces the target), `--copy-tags` (FLAC input), `-f/--force`, `-q/--quiet`, `--version`, `--threads`, `--backend auto|cpu|opencl|metal|cuda`, `--gpu-device`, `--cpu-optimization auto|scalar|portable|sse41|avx|avx2|avx512`.

Input: WAV/RF64 (PCM or WAVE_FORMAT_EXTENSIBLE) or FLAC (an ID3v2 tag in front is skipped), 4–24 bits, 1–8 channels.
FLAC input needs `-o`. Its stored MD5 is checked against the decoded audio unless `--no-md5` is given. Without
`--copy-tags` only the channel mask is carried over; with it, Vorbis comments and PICTURE, CUESHEET and APPLICATION
blocks are copied (vendor string, seek table and padding are written anew).

## Requirements and backends

- **CPU**: any x86-64 or ARM64 CPU. On x86-64 the best of SSE2, SSE4.1, AVX, AVX2 and AVX-512 kernels is picked at run time (`--list-devices` shows them); all produce identical files, on every platform.
- **OpenCL** (Windows, Linux): a GPU driver with an OpenCL runtime (NVIDIA, AMD, Intel). OpenCL is loaded at run time;
  without it the encoder runs on the CPU.
- **Metal** (macOS): build with `--features metal`; `auto` uses it when it measures faster, `--backend metal` forces it.
- `--backend auto` (default) starts on the CPU, opens a discrete GPU in the background only when the remaining work
  justifies it, and then uses whichever path measures faster per batch. Output is identical either way.
- An explicitly requested backend that cannot start is an error; `auto` falls back to the CPU silently.

Diagnostics: `--list-devices` lists CPU features, available kernel sets and GPU devices; `--show-config` prints the
effective settings; the summary line names the engine(s) used; `FLACGPU_TIMING=1` prints GPU phase timings and the
scheduler's decisions.

## Building

Requires Rust 1.85 or later.

```
cargo build --release
cargo build --release --no-default-features   # CPU-only build (no OpenCL support)
cargo test --workspace        # round-trip tests use the reference `flac` (FLACGPU_REF_FLAC or PATH), skipped without it
python tools/package.py       # dist/flacgpu-<version>-<os>-<arch>.zip, e.g. macos-arm64 (add --no-default-features for a CPU-only build)
```

## Layout

| Crate | Purpose |
|---|---|
| `crates/flac-core` | FLAC format, bitstream, scalar reference encoder, stream writer |
| `crates/flac-cpu` | CPU feature detection and kernel dispatch |
| `crates/flac-gpu` | GPU backends |
| `crates/flac-io` | PCM input (WAV, FLAC, raw) |
| `crates/flac-runtime` | Configuration, backend selection, parallel pipeline |
| `app` | `flacgpu` command line |

## License

LGPL-2.1-or-later, see [LICENSE](LICENSE). Third-party crates: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
(regenerate with `tools/third_party.py`).
