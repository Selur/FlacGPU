# Bauen und Testen

## Toolchain

Rust stable mit MSVC-Host unter Windows; `rust-toolchain.toml` verlangt `stable` mit `rustfmt` und `clippy`. `rust-version = 1.85` im Workspace ist die Untergrenze (Edition 2024). Wo die Toolchain auf dem Entwicklungsrechner liegt und wie eine Shell sie lädt, steht in `local/README.md`.

## Workspace

| Crate | Inhalt |
|---|---|
| `flac-core` | Format (`format/`), Bitwriter und CRC (`bitstream/`), skalare Encoder-Suche (`encoding/`), Stream-Ausgabe (`stream.rs`). Keine Abhängigkeit auf rayon, GPU, CLI. |
| `flac-cpu` | `portable.rs` (autovektorisierbare Kernel), `variants.rs` (Portable/SSE4.1/AVX/AVX2/AVX-512 per `#[target_feature]`), `dispatch.rs` (Feature-Erkennung, Auswahl); `benches/encode.rs`, `tests/kernels.rs` |
| `flac-gpu` | Backend-Typen, `EvalJob`; Feature `opencl`: `opencl.rs` (Geräte, Puffer, Launches) und `kernels/opencl/evaluate.cl`; `tests/opencl_exact.rs` |
| `flac-io` | WAV/RF64/WAVE_FORMAT_EXTENSIBLE, FLAC (Decoder aus `flac-core`), Raw-PCM, `PcmSource` |
| `flac-runtime` | Optionen → `EncoderConfig`, Backend- und Kernel-Auflösung, Batch-Pipeline (Lese-, MD5- und Schreib-Thread, rayon-Pool), eigenes MD5 (`md5fast.rs`), `--test` (`check.rs`), `--list-devices`-Bericht |
| `app` (`flacgpu`) | clap-CLI; `-0`…`-11` werden vor clap zu `--level N` umgeschrieben; `-l` wird vorher mit Hinweis abgelehnt (in flac/FLACCL die LPC-Ordnung) |

Für Typprüfung ohne Zielrechner (Targets per `rustup target add`): `aarch64-apple-darwin`, `x86_64-apple-darwin`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu` — `cargo clippy --workspace --lib --bins --target <t>` (ohne `--all-targets`/`--tests`: Criterions `alloca` braucht einen C-Cross-Compiler). Metal: `cargo clippy -p flacgpu --features metal --target aarch64-apple-darwin`.

Features: `opencl` ist in `flacgpu` und `flac-runtime` Standard; `metal` (nur Apple) ist opt-in (OpenCL wird zur Laufzeit geladen); `cargo build --release --no-default-features` baut ein reines CPU-Binary. Vor Commits beide Varianten mit clippy prüfen.

Profile: `release` mit thin-LTO, `codegen-units = 1`; `test` mit `opt-level = 3`, weil die Rundlauftests echte Audiodaten kodieren.

## Befehle

```bash
cargo build --release                       # target/release/flacgpu.exe
cargo fmt --all && cargo clippy --workspace --all-targets
cargo test --workspace
```

## Tests

- Unit-Tests in `flac-core`: Bitwriter, UTF-8-Zahlen, CRC-8/16-Prüfwerte, Rice-Kosten gegen Nachzählung, Quantisierung, Levinson.
- `app/tests/roundtrip.rs`: erzeugt synthetische WAVs (16/24/20-in-24/8 Bit, Mono/Stereo/6 Kanäle, Stille, Rauschen, Vollaussteuerung, Wasted Bits, 6 Samples, 37 Hz), kodiert mit `flacgpu` (Stufen 0/3/5/8/11, Blockgrößen 192…16384), prüft mit `flac -t -w` (inkl. MD5) und vergleicht nach `flac -d` jedes Sample. Referenz: `FLACGPU_REF_FLAC`, sonst `flac` im PATH; ohne Referenz werden die Rundläufe übersprungen. Dateinamen tragen Stufe und Zusatzoptionen, weil die Tests parallel laufen.
  - Suchtest `reference_decoder_seeks_correctly` (2026-12-11): kodiert ein Signal mit Wechseln laut/leise alle 700 Samples fest, mit `--variable-blocksize` und mit `--variable-blocksize --lax` (prüft, dass wirklich geteilt wurde) und dekodiert Ausschnitte mit `flac --skip/--until` (15 Startpunkte, auch an Block- und Teilungsgrenzen, × 3 Längen) sowie, falls vorhanden, mit ffmpeg `-ss` (Startpunkte Vielfache von 441 Samples = 10 ms, im Mikrosekundenraster exakt); jeder Ausschnitt muss sampleweise der Eingabe gleichen. ffmpeg: `FLACGPU_REF_FFMPEG`, sonst `ffmpeg` im PATH, sonst übersprungen (die CI installiert nur `flac`). libFLAC verträgt manche Fehler beim Suchen (ein Kopf mit falscher Blocking-Strategie suchte noch richtig), ffmpeg verlässt sich auf Kopfnummern und Seektable und fand ihn; ein falsches STREAMINFO-Minimum fällt ebenfalls auf (beides per absichtlich eingebautem Fehler geprüft). Läuft auf Windows, M4 Pro und CachyOS.
- In Debug-Builds prüft `Subframe::write` die exakte Bitbuchhaltung jedes Subframes.
- `crates/flac-gpu/tests/gpu_exact.rs`: für jedes Gerät jedes kompilierten Backends GPU-Größen gegen `RiceScratch::choose` (130 gemischte und 6000 Kandidaten); ohne Gerät übersprungen. `throughput` (ignoriert) misst ns je Kandidat. `roundtrip_gpu` in `app/tests` kodiert alle synthetischen Fälle mit jedem Backend, das in `--list-devices` eine GPU zeigt.
- Mac: `tools/mac-validate.sh [wav …]` (siehe [04](04-stand.md), Metal); nimmt als Referenzdecoder `FLACGPU_REF_FLAC`, sonst `flac` im PATH, und prüft jede Metal-Kodierung zusätzlich mit `flac -t -w`. Ablauf von Windows aus: Arbeitsbaum per `git ls-files` als tar auf den Mac kopieren, dort entpacken, Befehle als Skriptdatei schicken (Anführungszeichen überleben `ssh` unter Windows nicht zuverlässig); Rechner und Pfade in `local/README.md`.
- `dmath::tests::golden_bits` schlägt auf jeder Plattform fehl, deren Gleitkommaergebnisse abweichen würden; Fingerabdruck der Zwischenwerte: `cargo run --release -p flac-core --example fingerprint`.
- `flac-core` `frame::tests::batch_path_matches_direct_encoding`: `analyze` + CPU-`evaluate` + `finish` = `encode`.
- `crates/flac-cpu/tests/kernels.rs`: jeder verfügbare Kernel-Satz gegen `ScalarKernels` (ganzzahlig exakt, Autokorrelation bitgleich).
- `rice.rs`-Tests: exakte Kosten gegen Nachzählung, Untergrenze ≤ exakte Kosten für jedes k (Escape, Stille, 31-Bit-Rauschen).

## Härtungstests und Werkzeuge

- `flac-core` `decode_tests`: Zufallsrahmen kodieren und mit dem eigenen Decoder vergleichen; beschädigte Rahmen müssen als Fehler enden.
- `flac-io/tests/robustness.rs`: mutierte und zufällige WAV-Köpfe, nie Panik, Größengrenze für Kopf-Chunks.
- `flac-runtime/src/md5fast.rs` (Unit-Tests): RFC-1321-Testvektoren und Vergleich mit dem `md-5`-Crate (Dev-Abhängigkeit) für alle Längen 0…299, 511–513, 1000, 4095–4097, 5000, jeweils am Stück und in Stücken von 1, 3, 63, 64, 65, 200 Byte.
- `flac-io/tests/flac_input.rs`: FLAC-Ströme aus dem `flac-core`-Encoder (1–8 Kanäle, 8–24 Bit, mit/ohne Längenangabe) dekodieren bei jeder Lesegröße exakt; Metadaten, MD5-Angabe, ID3v2-Vorspann, 32 Bit abgelehnt, Kürzung als Fehler, 3000 Mutationen ohne Panik.
- In `app/tests/roundtrip.rs`: `roundtrip_flac_input` (Referenz-`flac` mit Tags und Bild als Eingabe, mit/ohne `--copy-tags`), `reencode_own_output`, `flac_input_needs_output_name`, `flac_input_md5_mismatch` (falsche MD5 bricht ab, keine Ausgabedatei; mit `--no-md5` geht es).
- `tools/third_party.py` (Drittlizenzen), `tools/package.py` (Zip in `dist/`, gitignored), `tools/perfcheck.py` (Leistungsgrenzen, Basis maschinenbezogen in `FLACGPU_PERF_BASELINE`).
- CI-Entsprechung lokal: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, dasselbe mit `-p flacgpu --no-default-features` und `--features flacgpu/metal --target aarch64-apple-darwin --lib --bins`, `cargo test --workspace --release`.

## Differenzprüfung bei Optimierungen

Optimierungen dürfen die Ausgabe nicht ändern. Vorher das aktuelle Binary als Basis sichern (vorhandene Basis-Binaries: `local/README.md`), danach:

```bash
python tools/diffcheck.py --base flacgpu-baseline.exe --levels 0,3,5,8,11 datei.wav …
```

Vergleicht die FLAC-Dateien byteweise (Exit 1 bei Abweichung) und zeigt den Zeitgewinn. Mit `--new-args "--backend opencl [--gpu-device N]"` wird der GPU-Pfad gegen dasselbe Basis-Binary geprüft. GPU-Phasenzeiten: `FLACGPU_TIMING=1`. Gewollte Änderungen der Ausgabe (Presets, Algorithmen) erst nach Selurs Zustimmung; danach das Basis-Binary neu setzen.

## Benchmark

Kernel und Einzelthread-Rahmen: `cargo bench -p flac-cpu --bench encode` (Criterion; 64 Rahmen aus `FLACGPU_BENCH_WAV`, ohne Variable ein synthetisches Stereosignal; Kernel-Satz über `FLACGPU_BENCH_KERNELS=scalar|portable|sse41|avx|avx2`, sonst Auto). Enthält Stufe-8-Varianten zur Kostenaufteilung der Suche.

Ende-zu-Ende:

`python tools/bench.py --levels 5,8 [--runs 3] datei.wav …` vergleicht `flacgpu`, `flac` und CUETools-FLACCL (Größe, Wandzeit, `flac -t`). Pfade über `FLACGPU_BIN`, `FLACGPU_REF_FLAC`, `FLACGPU_FLACCL` (FLACCL nur, wenn gesetzt); Ausgaben nach `FLACGPU_BENCH_TMP`, sonst `target/bench-work` (werden gelöscht).

Korpus (lokal, nicht verteilbar, nicht im Repo):

| Datei | Herkunft | Format |
|---|---|---|
| `test2.0.wav`, `test5.1.wav`, `testMono.wav` | Testaufnahmen | 48 kHz/16 Bit, 2/6/1 Kanäle |
| `movie-stereo16.wav` | `fullMovie_dts-hd.mka`, 300 s, Downmix | 48 kHz/16 Bit stereo |
| `truehd.wav` | `dolby-audiosphere-lossless…m2ts`, verlustfrei | 48 kHz/24 Bit, 8 Kanäle |
| `dtsma-7.1-24-96.wav` | `DTS Master Audio, 7.1 channels, 24 bits, 96kHz.dtsma` | 96 kHz/24 Bit, 8 Kanäle |

Die letzten drei sind mit ffmpeg erzeugt; Orte in `local/README.md`.

Verteilbarer Korpus mit Prüfsummen (`app/tests/golden.rs`, im Repo, läuft mit `cargo test`): elf erzeugte Signale nach den Materialklassen des Plans (tonale Musik, klavierartiges Abklingen, dichtes Rauschen, sprachartige Silben mit Pausen, Fast-Stille, 5.1 mit fast stillem LFE, 24 Bit/96 kHz, 8 Bit, Wasted Bits, Vollaussteuerung, 3 Kanäle mit 20 in 24 Bit und krummer Länge), je 2–6 s. Sie entstehen nur aus Ganzzahlrauschen und `flac_core::encoding::dmath::cos` (kein `sin`/`powf` der Plattform) und sind daher überall bitgleich. Jedes Signal wird mit `-0`, `-3`, `-5`, `-8`, `-11 --lax`, `-8 --fast`, `-5 -b 1152`, `-5 --variable-blocksize`, `-8 --variable-blocksize`, `-9 --variable-blocksize --lax` kodiert (CPU und jede gefundene GPU); verglichen wird die MD5 der Audiorahmen (ohne Metadaten, die Vendor-Zeichenkette trägt die Version) mit `app/tests/golden.txt`, ebenso die MD5 der Eingaben. Nach einer gewollten Änderung des Bitstroms: `FLACGPU_UPDATE_GOLDEN=1 cargo test -p flacgpu --release --test golden corpus_matches` und die geänderte Liste mit committen. Geprüft 2026-12-11: Windows x86-64 (CPU, RTX 4080, AMD-iGPU) und M4 Pro (NEON, Metal) liefern dieselben Prüfsummen, ebenso Linux x86-64 mit AVX ohne AVX2 (CachyOS, i7-3615QM, nur CPU; scalar/portable/sse4.1/avx bytegleich) (88; seit der variablen Blockgröße und der ersten Aufnahme 120, seit `-9 --variable-blocksize --lax` 132); die CI prüft damit bei jedem Push Windows/Linux × x86-64/ARM64. Dazu kommen echte, frei lizenzierte Aufnahmen aus `app/tests/data` (Herkunft und Lizenz in `app/tests/data/README.md`, `.gitignore`-Ausnahme `!/app/tests/data/*.flac`), direkt als FLAC-Eingabe kodiert (prüft so auch den FLAC-Leser); bisher „Wood Metal Sequence“ von Phonosupf (CC0, 8,9 s Perkussion, 505 KB).
