# FLACCL Native — Technical Architecture and Implementation Plan

**Status:** Proposed  
**Primary language:** Rust  
**Native extensions:** C/C++ only where profiling demonstrates a measurable benefit  
**Targets:** NVIDIA, AMD and Intel GPUs; x86-64 and ARM64 CPUs; Windows, Linux and macOS  
**Primary objective:** Maximum encoding throughput without reducing compression quality or lossless correctness  
**Runtime objective:** No .NET runtime dependency

---

## 1. Project goals

Build a modern, cross-platform native FLAC encoder inspired by FLACCL. Retain and validate the useful existing GPU algorithms, remove the .NET dependency, and redesign the application around a high-throughput CPU/GPU pipeline.

### Required outcomes

- Native executable with no .NET runtime dependency.
- Support for NVIDIA, AMD and Intel GPUs where a supported compute runtime is available.
- Support for x86-64 and ARM64 CPUs.
- Windows, Linux and macOS support.
- CPU-only operation when no compatible GPU is present.
- Runtime hardware detection and backend selection.
- CPU SIMD acceleration and parallel processing.
- GPU acceleration with asynchronous execution and reusable buffers.
- Lossless output and FLAC format compliance.
- No compression-quality regression at equivalent settings.
- Reproducible benchmarks and regression tests.

### Non-goals for the first release

- Rewriting every GPU kernel before measuring the existing kernels.
- Requiring a GPU or a vendor-specific runtime.
- Making byte-identical output a universal requirement. Different valid encoders can produce different FLAC bitstreams while decoding to identical PCM.
- Adding every possible GPU API before the first native release.

---

## 2. Architectural decisions

| Area | Decision |
|---|---|
| Primary language | Rust |
| Encoding core | Native Rust |
| CPU implementation | Scalar Rust reference plus architecture-specific SIMD |
| CPU parallelism | Rayon initially; bounded queues for pipeline stages |
| Initial GPU backend | OpenCL |
| macOS GPU backend | Metal |
| NVIDIA-specific optimization | CUDA as a later optional backend |
| Future GPU option | Vulkan Compute, only if justified |
| C/C++ | Optional block-level kernels or mature libraries when benchmarks justify them |
| Build system | Cargo; CMake only for native components that need it |
| CLI | Clap |
| Logging and diagnostics | tracing |
| Error handling | thiserror in libraries; anyhow at application boundary |
| Benchmarking | Criterion plus end-to-end benchmark harness |
| Format reference | RFC 9639 and reference libFLAC |
| Runtime | No .NET dependency |

**Important platform qualification:** OpenCL is useful for NVIDIA, AMD and Intel devices on supported Windows/Linux configurations, but it should not be the only GPU API. Apple deprecated OpenCL in favor of Metal. Metal should therefore be a first-class macOS backend. Actual device support depends on hardware, OS version, drivers and installed runtimes.

Do not assume that every vendor implements the same OpenCL version or extensions. Query capabilities at runtime.

---

## 3. Proposed workspace

Use a Cargo workspace with independently testable crates.

```text
flac-native/
├── Cargo.toml
├── rust-toolchain.toml
├── crates/
│   ├── flac-core/
│   │   ├── src/
│   │   │   ├── format/
│   │   │   │   ├── streaminfo.rs
│   │   │   │   ├── metadata.rs
│   │   │   │   ├── frame.rs
│   │   │   │   └── subframe.rs
│   │   │   ├── bitstream/
│   │   │   │   ├── writer.rs
│   │   │   │   ├── bit_buffer.rs
│   │   │   │   └── crc.rs
│   │   │   ├── encoding/
│   │   │   │   ├── predictor.rs
│   │   │   │   ├── fixed.rs
│   │   │   │   ├── lpc.rs
│   │   │   │   ├── residual.rs
│   │   │   │   ├── rice.rs
│   │   │   │   └── stereo.rs
│   │   │   └── lib.rs
│   │   ├── tests/
│   │   └── Cargo.toml
│   │
│   ├── flac-cpu/
│   │   ├── src/
│   │   │   ├── scalar/
│   │   │   ├── x86/
│   │   │   │   ├── sse42.rs
│   │   │   │   ├── avx2.rs
│   │   │   │   └── avx512.rs
│   │   │   ├── arm/
│   │   │   │   ├── neon.rs
│   │   │   │   └── sve.rs
│   │   │   ├── dispatch.rs
│   │   │   └── lib.rs
│   │   └── Cargo.toml
│   │
│   ├── flac-gpu/
│   │   ├── src/
│   │   │   ├── backend.rs
│   │   │   ├── scheduler.rs
│   │   │   ├── buffers.rs
│   │   │   ├── opencl/
│   │   │   ├── metal/
│   │   │   ├── cuda/
│   │   │   └── lib.rs
│   │   ├── kernels/
│   │   │   ├── opencl/
│   │   │   └── metal/
│   │   └── Cargo.toml
│   │
│   ├── flac-io/
│   │   ├── src/
│   │   │   ├── wav.rs
│   │   │   ├── raw.rs
│   │   │   ├── pcm.rs
│   │   │   ├── readers.rs
│   │   │   └── lib.rs
│   │   └── Cargo.toml
│   │
│   ├── flac-runtime/
│   │   ├── src/
│   │   │   ├── hardware.rs
│   │   │   ├── capabilities.rs
│   │   │   ├── configuration.rs
│   │   │   ├── scheduler.rs
│   │   │   └── lib.rs
│   │   └── Cargo.toml
│   │
│   └── flac-test/
│       ├── src/
│       ├── tests/
│       └── Cargo.toml
│
├── app/
│   ├── Cargo.toml
│   └── src/main.rs
│
├── tests/
│   ├── audio/
│   ├── golden/
│   └── regression/
│
├── benches/
└── docs/
```

### Dependency rules

- `flac-core` owns FLAC format structures, exact bit-cost logic and backend-neutral encoding types.
- `flac-cpu` implements CPU execution of the core algorithms.
- `flac-gpu` implements GPU execution and device-specific resource management.
- `flac-io` handles input/output formats and PCM conversion.
- `flac-runtime` detects hardware, selects execution plans and coordinates work.
- The CLI depends on the runtime and I/O layers.
- The core must not depend on OpenCL, Metal, CUDA, Rayon or CLI libraries.
- GPU and CPU backends must not own separate, divergent definitions of FLAC format semantics.

The precise crate dependency graph should be kept acyclic. Shared data types should live in a small backend-neutral crate or in `flac-core`; avoid circular dependencies between CPU, GPU and runtime crates.

---

## 4. Encoding pipeline

The encoder should use distinct stages with well-defined inputs and outputs.

1. **PCM ingestion**
   - Read WAV or supported raw PCM.
   - Validate sample rate, bit depth and channel count.
   - Convert input to a canonical internal sample representation without unnecessary copies.

2. **Block preparation**
   - Split input into FLAC frames/blocks.
   - Prepare channel buffers.
   - Reuse preallocated scratch buffers.
   - Preserve sample order and frame boundaries.

3. **Channel assignment and stereo analysis**
   - Evaluate supported channel assignments.
   - Evaluate stereo decorrelation modes where applicable.
   - Keep all final decisions based on exact encoded cost.

4. **Predictor analysis**
   - Constant subframe.
   - Verbatim subframe.
   - Fixed predictors, orders 0–4.
   - LPC predictors within the configured search range.

5. **Residual calculation**
   - Calculate exact integer residuals.
   - Respect FLAC predictor and sample-width constraints.
   - Detect and handle overflow correctly.

6. **Rice partition evaluation**
   - Evaluate legal partition orders and Rice parameters.
   - Include escape coding where appropriate.
   - Calculate exact bit costs, including required headers and parameters.

7. **Candidate selection**
   - Compare complete candidate bit costs.
   - Use deterministic tie-breaking.
   - Select the minimum-cost valid representation for the configured search policy.

8. **Bitstream generation**
   - Write frame headers and subframes.
   - Write metadata and STREAMINFO.
   - Calculate required CRC values.
   - Preserve output frame order.

The final bitstream writer should initially remain CPU-side. GPU acceleration should focus on computationally intensive analysis and residual work unless profiling demonstrates that another stage is worth moving.

---

## 5. Backend interfaces

Define backend-neutral operations rather than exposing vendor APIs to the encoding core.

An illustrative synchronous interface:

```rust
pub trait ComputeBackend: Send + Sync {
    fn device_info(&self) -> DeviceInfo;
    fn capabilities(&self) -> DeviceCapabilities;

    fn analyze_predictors(
        &self,
        input: &PcmBlock,
    ) -> Result<PredictorResults>;

    fn calculate_residuals(
        &self,
        input: &PcmBlock,
        predictors: &PredictorResults,
    ) -> Result<ResidualResults>;

    fn calculate_rice_costs(
        &self,
        residuals: &ResidualResults,
    ) -> Result<RiceResults>;
}
```

This is a conceptual starting point, not the final high-throughput API. The production implementation should use asynchronous submissions, owned device buffers, explicit completion events and bounded in-flight work. Avoid forcing a host readback after every kernel.

### Backend responsibilities

| Backend | Purpose | Priority |
|---|---|---:|
| Scalar CPU | Correctness baseline and universal fallback | 1 |
| SIMD CPU | High-throughput CPU execution | 1 |
| OpenCL | Broad GPU support where runtimes are available | 1 |
| Metal | macOS and Apple Silicon GPU execution | 2 |
| CUDA | NVIDIA-specific optimization | 3 |
| Vulkan Compute | Evaluate if it offers a meaningful deployment or performance advantage | 4 |

Keep algorithm specifications and correctness tests shared across backends. Kernel source and tuning parameters may be backend-specific.

---

## 6. CPU implementation and SIMD

The scalar implementation is the correctness oracle for optimized CPU paths.

Use runtime feature detection and dispatch:

- x86-64: SSE-family baseline as appropriate, AVX2, and AVX-512 when available.
- ARM64: NEON; evaluate SVE/SVE2 on supported processors.
- Other targets: scalar fallback.

Do not compile the entire application for the build machine's native CPU. Release binaries should have a deliberate baseline and select optimized functions at runtime.

### Optimization order

| Operation | SIMD opportunity | Priority |
|---|---|---:|
| Fixed predictor calculations | High | 1 |
| LPC autocorrelation | High | 1 |
| Residual generation | High | 1 |
| Stereo decorrelation | High | 2 |
| Rice cost estimation | High | 2 |
| CRC | Workload-dependent | 3 |
| Bitstream writing | Usually less suitable | 4 |

Use safe Rust interfaces around narrowly scoped architecture-specific intrinsics. Consider C/C++ only after a repeatable benchmark proves a meaningful advantage or an existing mature implementation is available.

If native components are used, call them at block/batch granularity. Avoid per-sample FFI calls and unnecessary format conversions.

---

## 7. GPU scheduling and memory management

GPU performance depends on end-to-end pipeline throughput, not just kernel speed.

Implement:

- Persistent device allocations.
- Reusable host and device scratch buffers.
- Bounded in-flight frame batches.
- Asynchronous transfers and kernel submissions.
- Explicit synchronization through events/fences.
- Double or triple buffering where it improves overlap.
- Batched work submission to amortize launch overhead.
- Per-device workload thresholds.
- CPU fallback for work that is too small to benefit from GPU dispatch.

### Hybrid scheduling

A conceptual execution plan:

```text
                    PCM input
                        |
                  Block scheduler
                    /       \
             Small batches   Large batches
                  |               |
               CPU SIMD       GPU backend
                  |               |
                  +-------+-------+
                          |
                 Candidate results
                          |
                  Exact cost check
                          |
                  Ordered bitstream
```

The scheduler should benchmark or calibrate crossover thresholds per device and operation. Do not hardcode a universal minimum block size.

### Memory considerations

- Use preallocated buffers and avoid allocations in steady-state inner loops.
- Use pinned host memory only when the backend benefits from it.
- Minimize host/device round trips.
- On Apple Silicon, account for unified memory and avoid unnecessary copies.
- Keep output ordering and stream-level metadata coordination correct when frames are processed concurrently.

---

## 8. Compression quality and determinism

Correctness has several distinct dimensions:

1. **Losslessness:** decoded samples must exactly equal the source samples.
2. **Format compliance:** generated frames and metadata must comply with the FLAC specification.
3. **Compression quality:** at equivalent settings, the new encoder must not regress against the agreed reference target.
4. **Backend consistency:** CPU and GPU paths must use equivalent candidate sets and exact final cost calculations.

### Arithmetic rules

- Final residuals and bit-cost calculations must use defined integer arithmetic.
- LPC analysis may use floating point, but coefficient quantization, rounding and overflow behavior must be specified.
- Do not silently accept CPU/GPU rounding differences that change final encoding decisions.
- Define deterministic tie-breaking when candidate costs are equal.
- Test boundary values and all supported sample widths.

### Validation rules

- Decode generated files using an independent reference decoder.
- Compare decoded PCM sample-for-sample with the input.
- Verify STREAMINFO MD5 against the source PCM as defined by FLAC.
- Test mono through supported multichannel layouts.
- Test 16-bit, 24-bit and any other explicitly supported input depths.
- Test edge cases, short files, silence, noise and unusual block boundaries.
- Compare compression ratio against the original FLACCL at matched settings.

Byte-identical FLAC output should not be required across different encoders. Different valid encodings can decode to exactly the same PCM. A strict deterministic mode may be offered separately.

Use RFC 9639 as the primary FLAC format reference and libFLAC as an independent decoder and comparison implementation.

---

## 9. Compression algorithm optimization

Prioritize optimizations that preserve the candidate search and exact final bit-cost calculation.

| Optimization | Potential | Risk |
|---|---|---|
| SIMD autocorrelation | High | Low–medium |
| Parallel LPC candidate analysis | High | Low |
| SIMD residual generation | High | Low |
| Early candidate rejection | High | Medium |
| Better Rice parameter search | Medium–high | Medium |
| Adaptive block sizing | Medium–high | Medium |
| Improved stereo mode selection | Medium | Medium |
| GPU batching | High | Medium |

### LPC

LPC analysis is a strong optimization target because autocorrelation and candidate evaluation can be computationally expensive.

First reproduce the original algorithm's decisions. Then benchmark alternative autocorrelation, coefficient calculation and quantization implementations.

Any approximation used to rank candidates must not silently exclude a candidate that could produce a better valid encoding if equivalent compression quality is a hard requirement.

### Adaptive block sizing

Evaluate configurable block sizes and eventually adaptive block sizing. Measure compression ratio, analysis cost, GPU occupancy and end-to-end throughput. Ensure metadata and frame handling remain correct.

---

## 10. Technology and dependency shortlist

Keep dependencies limited and verify crate maintenance, licensing and target support before committing to them.

| Purpose | Candidate |
|---|---|
| CLI | `clap` |
| CPU parallelism | `rayon` |
| OpenCL | `opencl3` |
| Metal | Rust Metal bindings / carefully scoped native wrapper |
| CUDA | CUDA Driver API integration |
| Errors | `thiserror`, `anyhow` at application boundary |
| Logging | `tracing` |
| Benchmarks | `criterion` plus end-to-end harness |
| C++ interop | `cxx` or a carefully designed C ABI |
| Native build integration | CMake only where required |

Do not choose a dependency solely because it appears in this plan. Validate current release status, platform support, license and API stability during Phase 0.

---

## 11. CLI design

Preserve a straightforward FLACCL-style workflow while exposing explicit backend selection.

```bash
# Basic encoding
flac-native input.wav -o output.flac

# Automatic hardware selection
flac-native input.wav --backend auto --compression maximum

# CPU-only
flac-native input.wav --backend cpu --cpu-optimization auto

# Explicit GPU backend
flac-native input.wav --backend opencl --gpu-device 0

# Tune block size and thread count
flac-native input.wav \
    --backend auto \
    --block-size 8192 \
    --threads auto \
    --compression maximum

# List compute devices
flac-native --list-devices

# Benchmark
flac-native --benchmark

# Verify output against source
flac-native --verify input.wav output.flac

# Show effective configuration
flac-native --show-config
```

The exact option names and compatibility behavior should be finalized after auditing the original CLI.

The device listing should report the CPU architecture and detected instruction sets, GPU vendor/model, backend availability, relevant capabilities and the selected execution plan.

---

## 12. Build and distribution strategy

Provide a CPU-only build and feature-gated GPU builds.

Illustrative commands:

```bash
# CPU-only build
cargo build --release --no-default-features

# OpenCL build
cargo build --release --features opencl

# Platform-specific Metal build
cargo build --release --features metal

# CUDA build, where supported
cargo build --release --features cuda
```

Feature names and dependency wiring should be adjusted to the actual workspace. Do not make a Windows build require the Metal SDK or a macOS build require CUDA.

Distribution goals:

- Standalone native executable.
- No .NET or Java runtime.
- CPU-only binary available.
- GPU runtimes and drivers treated as optional system dependencies.
- Clear startup diagnostics when a requested backend is unavailable.
- Graceful fallback only when the user has selected automatic mode; explicit backend requests should report failure clearly.

---

## 13. Benchmarking methodology

Create the benchmark suite before substantial optimization.

### Baselines

Compare:

- Original FLACCL.
- Reference `flac` / libFLAC.
- New scalar CPU backend.
- New SIMD CPU backend.
- New OpenCL backend.
- New Metal backend.
- CUDA backend when implemented.

### Audio test corpus

Include:

- Classical music.
- Electronic music.
- Speech.
- Dense/high-frequency music.
- Piano.
- Silence.
- Synthetic noise.
- Mono and multichannel material.
- Different sample rates and supported bit depths.

Use a legally distributable, versioned corpus. Record checksums and test parameters so results are reproducible.

### Metrics

Measure:

- Encoding throughput in MB/s.
- Real-time factor.
- Wall-clock time.
- CPU utilization.
- GPU utilization.
- Kernel execution time.
- Host/device transfer time.
- Peak host and device memory.
- Compression ratio and output size.
- Energy consumption where practical.

Report both end-to-end throughput and isolated kernel timings. GPU utilization alone is not a success metric.

### Initial acceptance targets

| Metric | Acceptance criterion |
|---|---|
| PCM correctness | Zero sample mismatches |
| FLAC validity | All generated test files decode successfully |
| Metadata integrity | Correct STREAMINFO and MD5 |
| Compression quality | No regression against agreed reference at matched settings |
| CPU fallback | Fully functional without GPU runtime |
| SIMD correctness | Equivalent output decisions to scalar reference |
| GPU correctness | Equivalent output decisions under the same deterministic profile |
| Performance | Measurable improvement over the relevant baseline |
| Allocation behavior | No avoidable steady-state inner-loop allocations |

Do not set a numerical speedup promise until the hardware and original baseline have been measured.

---

## 14. Development roadmap

### Phase 0 — Repository and algorithm audit

- [ ] Inventory all original source files and licenses.
- [ ] Map `FLACCLWriter.cs` methods to the new architecture.
- [ ] Map all OpenCL kernels in `flac.cl` to pipeline stages.
- [ ] Identify CPU/GPU synchronization and transfer points.
- [ ] Record original CLI behavior and encoding settings.
- [ ] Establish reference test vectors and baseline measurements.
- [ ] Identify all format, arithmetic and overflow assumptions.

**Deliverable:** Source-to-target migration map, baseline report and verified test corpus.

### Phase 1 — Native foundation

- [ ] Create Cargo workspace.
- [ ] Implement bit writer and bit-level tests.
- [ ] Implement CRC and metadata writing.
- [ ] Implement frame and subframe writing.
- [ ] Implement scalar predictor and residual algorithms.
- [ ] Implement Rice partition evaluation.
- [ ] Implement WAV/PCM ingestion.
- [ ] Generate valid FLAC files.
- [ ] Validate with independent reference decoders.

**Deliverable:** Functional native CPU encoder.

### Phase 2 — CPU optimization

- [ ] Add runtime CPU feature detection.
- [ ] Implement AVX2 paths.
- [ ] Implement NEON paths.
- [ ] Evaluate AVX-512 and SVE where supported.
- [ ] Optimize LPC autocorrelation.
- [ ] Optimize residual generation.
- [ ] Add bounded parallel frame processing.
- [ ] Remove avoidable hot-path allocations.
- [ ] Benchmark against scalar and reference encoders.

**Deliverable:** Optimized cross-architecture CPU encoder.

### Phase 3 — OpenCL integration

- [ ] Implement device discovery and capability queries.
- [ ] Port the original OpenCL host integration.
- [ ] Reuse original kernels where correct and beneficial.
- [ ] Define GPU buffer layouts.
- [ ] Implement persistent buffers.
- [ ] Implement asynchronous submissions and events.
- [ ] Add batching and transfer/compute overlap.
- [ ] Validate on representative NVIDIA, AMD and Intel devices.
- [ ] Benchmark CPU/GPU crossover thresholds.

**Deliverable:** OpenCL-accelerated encoder on supported systems.

### Phase 4 — Metal integration

- [ ] Implement Metal device discovery.
- [ ] Implement Metal buffer and command-queue management.
- [ ] Port and validate required compute kernels.
- [ ] Optimize unified-memory handling.
- [ ] Test Apple Silicon.
- [ ] Test Intel Mac CPU fallback where applicable.

**Deliverable:** Native macOS GPU acceleration.

### Phase 5 — Advanced optimization

- [ ] Improve adaptive workload scheduling.
- [ ] Tune per-device batch sizes.
- [ ] Evaluate early candidate rejection without quality regression.
- [ ] Optimize stereo mode selection.
- [ ] Evaluate adaptive block sizing.
- [ ] Add CUDA backend if benchmarks justify it.
- [ ] Evaluate multi-GPU scheduling.
- [ ] Evaluate Vulkan Compute only if it adds real value.

**Deliverable:** High-throughput multi-backend encoder.

### Phase 6 — Release hardening

- [ ] Add fuzz testing for parsers and bitstream handling.
- [ ] Expand differential and regression tests.
- [ ] Add cross-platform CI.
- [ ] Test clean machines without GPU runtimes.
- [ ] Verify licensing and third-party notices.
- [ ] Produce release binaries and packaging.
- [ ] Document backend requirements and diagnostics.
- [ ] Establish performance regression thresholds.

**Deliverable:** Production-ready native release.

---

## 15. CI and platform matrix

Test at minimum:

| OS | CPU architecture | Required test |
|---|---|---|
| Windows | x86-64 | CPU build and tests |
| Windows | ARM64 | CPU build and tests |
| Linux | x86-64 | CPU build and tests |
| Linux | ARM64 | CPU build and tests |
| macOS | x86-64 | CPU build and tests |
| macOS | ARM64 | CPU build and tests |

GPU tests should run on dedicated hardware runners where possible. Ordinary CI should still compile and test backend-independent code without requiring GPU hardware.

Separate:
- Build/test jobs.
- CPU SIMD jobs on known hardware.
- GPU integration jobs.
- Performance benchmark jobs.

Avoid treating a successful cross-compilation as proof of runtime hardware compatibility.

---

## 16. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Different GPU floating-point behavior | Specify rounding and quantization; use exact final integer evaluation |
| GPU transfer overhead | Batch work, reuse buffers and overlap transfers |
| OpenCL runtime variation | Capability queries, per-vendor testing and CPU fallback |
| macOS OpenCL limitations | Implement Metal as a first-class backend |
| SIMD arithmetic differences | Differential tests against scalar implementation |
| Compression regressions | Exact cost accounting and matched-setting corpus comparisons |
| FFI overhead | Use block-level native calls and avoid per-sample boundaries |
| Scope expansion | Deliver CPU baseline and OpenCL backend before CUDA/Vulkan |
| Licensing incompatibilities | Audit all original and third-party licenses before porting |

---

## 17. Final recommended implementation order

The most practical order is:

1. Audit the original repository and establish reproducible baselines.
2. Build a correct scalar Rust FLAC encoder.
3. Establish differential tests and exact bit-cost evaluation.
4. Optimize CPU execution with SIMD and parallelism.
5. Port and integrate the original OpenCL kernels.
6. Build an asynchronous GPU pipeline and tune batching.
7. Implement Metal for macOS.
8. Add CUDA only where it provides measurable benefit.
9. Investigate advanced compression and scheduling optimizations.
10. Harden, package and release.

The CPU implementation must remain a fully supported product path, not merely a debugging fallback.

## 18. Primary references

- [Original FLACCL repository](https://github.com/LasmGratel/FLACCL)
- [RFC 9639 — Free Lossless Audio Codec (FLAC)](https://www.rfc-editor.org/rfc/rfc9639.html)
- [Xiph FLAC reference implementation](https://github.com/xiph/flac)
- [Apple Metal documentation](https://developer.apple.com/documentation/metal)
- [OpenCL specification and resources — Khronos Group](https://www.khronos.org/opencl/)
- [opencl3 Rust bindings](https://docs.rs/opencl3/latest/opencl3/)

---

## 19. Definition of done

The project is ready for its first production release when:

- It builds and runs without .NET on all target OS/CPU combinations.
- It can encode supported PCM input to valid FLAC.
- Independent decoders reproduce the source PCM exactly.
- STREAMINFO metadata and MD5 are correct.
- CPU scalar and optimized paths pass the same correctness suite.
- OpenCL works on the supported test devices and fails gracefully when unavailable.
- Metal works on supported macOS hardware.
- Compression quality meets the agreed baseline at matched settings.
- Benchmarks demonstrate where CPU and GPU backends are beneficial.
- Documentation explains installation, runtime dependencies, backend selection and troubleshooting.

**Central design principle:** keep FLAC semantics and exact final encoding decisions in a backend-neutral Rust core. Treat CPU SIMD, OpenCL, Metal and CUDA as interchangeable execution engines. Optimize the entire pipeline based on reproducible measurements rather than optimizing isolated kernels in advance.
