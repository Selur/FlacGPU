# Stand der Umsetzung

Phase 0 (Audit), Phase 1 (nativer CPU-Encoder), Phase 2 (CPU-Optimierung: SIMD-Kernel, Kandidaten-Pruning, Pipeline) Phase 3 (OpenCL-Backend), Phase 4 (Metal-Backend, am 2026-12-04 auf einem M4 Pro abgenommen) Phase 5 (adaptiver Scheduler, GPU-Kernel-Optimierung, Bewertungen) und Phase 6 (Härtung) sind umgesetzt; jede Phase ist ein eigener Commit. Phasen siehe [01-technical-plan.md](01-technical-plan.md).

## Encoder-Kern (flac-core)

- Feste Blockgröße, mit `--variable-blocksize` variabel (siehe unten); Standard ≈ 100 ms (größte Zweierpotenz ≤ Abtastrate/10, 256…16384; 4096 bei 44,1/48 kHz) wie FLACCL.
- Subframes: Constant, Verbatim, Fixed 0–4, LPC bis Ordnung 32; Wasted Bits; Escape-Partitionen; Rice-Methode 0/1 je nach größtem Parameter.
- **Exakte Endauswahl**: jeder Kandidat (Fixed-Ordnung, LPC-Fenster × Ordnung × Präzision) wird vollständig residual- und Rice-kodiert; der kleinste nach exakter Bitzahl gewinnt (Gleichstand: der zuerst geprüfte). FLACCL wählt Ordnung, Stereo-Modus und Subframe-Typ dagegen nach Float-Schätzung ([02](02-flaccl-audit.md) Abschnitt 5.8).
- Rice: Partitionsordnung nach Schätzung je Partition `min(n(k+1) + (Σu >> k) − n(2^k−1)/2^(k+1), 5 + n·Escape-Breite)` (`rice::partition_estimate`, gleich im GPU-Kernel): `Σu >> k` überschätzt `Σ(u >> k)` im Mittel um die abgeschnittenen Bits, und ohne Escape sehen stille Partitionen wie `n` Bit aus. Die frühere Schätzung ohne beides wählte bei Mehrkanalmaterial zu grobe Ordnungen; die Korrektur (2026-12-11) spart bei Stufe 0–7 auf test5.1 1,3–1,7 %, truehd 1,5 %, dtsma 0,04 %, test2.0 0,03 %, movie/testMono ±0,001 %; Stufe 8 unverändert. Für die gewählte Ordnung exakte Kosten für k−1…k+1 je Partition plus Escape. Ab Stufe 8 (`exact_partition_search`) exakte Kosten für alle Ordnungen.
- **Pruning ohne Qualitätsverlust**: je Partition gilt `Σ⌊u/2^k⌋ ≥ (S − n(2^k−1))/2^k`; die daraus folgende, in k konvexe Untergrenze (Minimum bei k ≈ log2((S+n)/n) − 0,53, geprüft für j−1…j+1) plus exakte Escape-Kosten ergibt eine beweisbare Untergrenze je Partitionsordnung (`rice::partition_lower_bound`). Ein Kandidat, dessen Untergrenze die aktuelle Bestgröße erreicht, wird ohne exakte Rice-Kodierung verworfen; im Modus `exact_partition_search` wird jede Ordnung exakt kodiert (die Schranke schloss dort nur ~12 % der Ordnungen aus und kostete mehr, als sie sparte; ohne sie Stufe 8 CPU auf der 100-min-Datei 17,7 → 14,3 s, Bytes gleich). Die besten Parameter wechseln per Puffertausch statt Kopie, Partitionslängen als Zweierpotenz teilen per Shift. Entscheidungen und Bytes bleiben identisch (geprüft mit `tools/diffcheck.py`).
- Stereo: Stufen 0–1 schätzen den Modus (Summe der Fixed-2-Residuen), ab Stufe 2 werden L, R, M, S exakt kodiert und das kleinste Paar gewählt.
- LPC: Fenster → Autokorrelation (f64) → Levinson-Durbin → Ordnungsauswahl (Schätzung oder erschöpfend) → Quantisierung mit Fehlerrückführung wie libFLAC; Präzision nach Blockgröße (7…13), bei ≤ 17 Bit Samplebreite auf `32 − bps − log2(order)` begrenzt; Residuen in i64, Kandidat verworfen, wenn ein Residuum nicht in i32 passt.
- Fenster: Tukey(p), PartialTukey(n), PunchoutTukey(n) (Überlappung 0,5, Taper 0,5), Hann, Welch, Bartlett, Flattop.

### Stufen (eigene Presets; Ordnungen wie FLACCL)

| Stufe | Fixed | max. LPC | Ordnungssuche | Fenster | Präzisionsschritte | Stereo | exakte Partitionssuche |
|---|---|---:|---|---|---:|---|---|
| 0 | — | 7 | beste 1 | tukey | 0 | Schätzung | nein |
| 1 | 2 | 7 | 1 | tukey | 0 | Schätzung | nein |
| 2 | 2 | 8 | 1 | tukey | 0 | exakt | nein |
| 3 | 2 | 8 | 2 | tukey | 0 | exakt | nein |
| 4 | 2 | 8 | 2 | tukey, partial(2) | 0 | exakt | nein |
| 5 | 2 | 8 | 3 | tukey, partial(2) | 0 | exakt | nein |
| 6 | 2 | 12 | 3 | + punchout(3) | 0 | exakt | nein |
| 7 | 2 | 12 | 4 | wie 6 | 1 | exakt | nein |
| 8 | 0–4 | 12 | 6 | wie 6 | 1 | exakt | ja |
| 9 | 0–4 | 32 | 8 | wie 6 | 2 | exakt | ja |
| 10 | 0–4 | 32 | alle | + welch | 2 | exakt | ja |
| 11 | 0–4 | 32 | alle | tukey, partial(2), partial(3), punchout(3), welch, hann | 3 | exakt | ja |

Stufen 9–11 brauchen bei ≤ 48 kHz `--lax` (LPC-Ordnung > 12).

`--fast` (`EncoderConfig::make_fast`, jede Stufe): höchstens 2 LPC-Ordnungen je Fenster (`Exhaustive` → `Estimate(2)`), keine Präzisionssuche, Partitionsordnung höchstens 6 (wie libFLAC `-r 6`); Fenster, maximale LPC-Ordnung, Fixed-Prädiktoren, Stereo und exakte Partitionssuche bleiben. Ohne `--fast` ändert sich nichts an den Bytes; mit `--fast` sind CPU und GPU bytegleich (Rundlauftests Stufe 8/11, Vergleich 6 Dateien × Stufe 5/8/11 × OpenCL/`auto`/AMD-iGPU). 100-min-Datei (`auto`, MD5, fsync; normal → `--fast`, Größe): Stufe 5 2,30 → 2,23 s (+0,004 %), Stufe 7 2,54 → 2,39 s (+0,04 %), Stufe 8 3,57 → 2,36 s (+0,04 %; mit `--no-fsync` 1,85 s; 497 232 060 B, kleiner als `flac -8` mit 497 386 320 B und FLACCL), Stufe 9 6,29 → 2,55 s (+0,11 %; 0,54 % kleiner als `flac -8`), Stufe 11 47,8 → 3,32 s (+0,14 %); Stufe 8 `--fast` nur CPU 2,86 s (normal ~14 s).

## Stream und Ein-/Ausgabe

- Metadaten: STREAMINFO, SEEKTABLE (alle 10 s, nur bei Dateiausgabe mit bekannter Länge), VORBIS_COMMENT (Vendor `FlacGPU x.y.z`, ggf. `WAVEFORMATEXTENSIBLE_CHANNEL_MASK`), PADDING (Standard 4096).
- Dateiausgabe über Temp-Datei im Zielordner, `sync_all` (abschaltbar mit `--no-fsync`, spart ~0,57 s je 500 MB Ausgabe) und Umbenennen; danach werden STREAMINFO (min./max. Rahmengröße, Samples, MD5) und Seekpunkte zurückgeschrieben. stdout: kein Seektable, MD5 und Rahmengrößen bleiben 0 (= unbekannt).
- Eingabe: WAV/RF64, PCM und WAVE_FORMAT_EXTENSIBLE (Integer), 4…24 signifikante Bits in 1…4-Byte-Containern, 1…8 Kanäle, stdin, Raw-PCM (`--raw --raw-rate --raw-channels --raw-bits`). 32-Bit-PCM wird abgelehnt (Side-Kanal bräuchte 33 Bit). FLAC-Eingabe (`flac-io/src/flac.rs`): STREAMINFO und Metadaten lesen, Rahmen mit dem Decoder aus `flac-core` dekodieren (Fenster 2 MB, bei Fehlschlag bis 64 MB verdoppelt, bevor der Rahmen als kaputt gilt), Rahmennummern lückenlos, Länge gegen STREAMINFO, Daten nach dem letzten Sample (ID3v1) ignoriert; ID3v2-Vorspann wird übersprungen; die gespeicherte MD5 wird im Scheduler mit der MD5 der gelesenen PCM verglichen (Abbruch, Temp-Datei gelöscht). Kanalmaske aus `WAVEFORMATEXTENSIBLE_CHANNEL_MASK`. `.flac`-Eingabe braucht `-o` (Standardname wäre die Eingabe). `--copy-tags` übernimmt Vorbis-Kommentare (ohne Vendor und Kanalmaske, die neu geschrieben werden) sowie PICTURE/CUESHEET/APPLICATION unverändert nach VORBIS_COMMENT; reservierte Blocktypen fallen weg. Dekodiert wird spekulativ parallel (`FlacReader::decode_ahead`, rayon): jeder Sync-Code (`0xFFF8`/`0xFFF9`) in 8 MB Eingabe gilt als möglicher Rahmenanfang und wird dekodiert; danach läuft der Leser die Rahmen in Reihenfolge ab wie ein sequentieller Decoder und nimmt ein Ergebnis nur dort, wo ein Rahmen wirklich beginnt (falsche Sync-Codes im Audiostrom werden verworfen; ein am Batch-Ende abgeschnittener Rahmen wird wie zuvor an Ort und Stelle dekodiert). Prüfungen und Fehlermeldungen bleiben gleich (gekippte Bytes, Abschneiden, angehängter Datenmüll, falscher Sync-Code, genullte Bereiche: gleiche Meldung wie zuvor). 100-min-Datei als FLAC-Eingabe: Stufe 0 8,29 → 2,29 s, Stufe 5 8,46 → 2,72 s, Stufe 8 8,73 → 4,06 s (WAV-Eingabe 1,52 / 1,70 / 3,11 s); Ausgabe bytegleich zur WAV-Eingabe (36 von 36: 6 Dateien × FLAC aus `flac -0`, `-8`, `-5 -b 1152` × Stufe 0/8, auch über stdin). Auf dem M4 Pro (2026-12-04): alle Tests grün; sechs Korpusdateien als `flac`-1.5.0-Eingabe mit Tags und Bild über CPU und Metal PCM-gleich und untereinander byteidentisch; FLAC- statt WAV-Eingabe movie Stufe 0 0,47 statt 0,09 s, Stufe 8 gleich schnell. Falle: `flac -T` wandelt aus dem Zeichensatz der Locale, über `ssh` (Locale C) wird aus „Ü“ „##“ — Testtags im CLI-Rundlauf darum ASCII.
- Pipeline: Batches von Threads × 8 Rahmen. Ein Lese-Thread liest den nächsten Batch, wandelt ihn in MD5-Bytes und entschachtelt ihn; ein eigener Hash-Thread rechnet die MD5 (3 Byte-Puffer im Umlauf), während der rayon-Pool den aktuellen Batch kodiert (3 Batches im Umlauf, Puffer werden zurückgegeben). Jeder Pool-Thread behält seinen `FrameEncoder` (Fenster, Scratch) für den ganzen Lauf. Ausgabe in Reihenfolge auf dem Hauptthread.

## GPU-Backend OpenCL (flac-gpu, Phase 3)

- **Aufteilung, die das Ergebnis geräteunabhängig hält**: Fenster, Autokorrelation, Levinson-Durbin und Quantisierung (Float) bleiben auf der CPU und erzeugen die Kandidatenliste (`FrameEncoder::analyze` → `FramePlan`). Die GPU rechnet je Kandidat nur ganzzahlig: Residuum, Überlaufprüfung und die komplette Rice-Suche (Schätz- und `exact_all`-Modus, Escape, Methode 0/1) — eine Portierung von `RiceScratch::choose` ohne Pruning (`kernels/opencl/evaluate.cl`). Die CPU wählt den ersten Kandidaten minimaler Größe (gleich der sequentiellen Regel „strikt kleiner“, `select_channel`), entscheidet den Stereo-Modus aus diesen Größen und kodiert nur die geschriebenen Signale (`code_channel`, prüft per `assert_eq!`, dass CPU- und GPU-Größe übereinstimmen; `finish` 79 → 59 µs je Stereo-Rahmen). Fixed-Prädiktoren laufen als ganzzahlige LPC-Koeffizienten mit Shift 0.
- Die FLACCL-Kernel aus `flac.cl` wurden nicht übernommen: Sie schätzen in Float (Ordnung, Stereo, Subframe-Typ), wären also geräteabhängig und nicht exakt; zwei ihrer Fehler ([02](02-flaccl-audit.md) Abschnitt 8.2) betreffen genau diese Pfade.
- Kernel: eine Work-Group (256 bzw. 128 Work-Items) je Kandidat. Residuum in 32 Bit, wenn `(Σ|c|+1)·peak < 2³¹` (Host setzt `narrow` in `JobList::push`), sonst 64 Bit mit Überlaufprüfung; gefaltetes Residuum im globalen Scratch; Partitionsstatistik als Pyramide im Local Memory (~21 KB); `estimate_param` ohne 64-Bit-Division (`k0 = max k mit n·2^k ≤ S`); exakte Summen je feinster Partition mit dem `k` der Elternpartition; im `exact_all`-Modus schreibt jede Ordnung Kosten und Parameter ihrer Partitionen in den Local Memory (2 Barrieren je Ordnung), eine gemeinsame Baumreduktion über alle 511 Knoten liefert dann die Summen aller Ordnungen (8 Barrieren statt neun Work-Group-Reduktionen mit zusammen ~100; Stufe 8 GPU-Zeit 3,57 → 3,44 s, M4 Pro movie Stufe 8 1,33 → 1,25 s). Die Summen der Partitionen jeder Ordnung entstehen parallel als Baum über die Feinpartitionen (`sum_groups`, `up` Barrieren je Ordnung) statt seriell in einem Work-Item je Partition (bei groben Ordnungen bis zu 256 Feinpartitionen); Metal addiert Gruppen bis 32 Feinpartitionen per `simd_shuffle_down` in Registern (`SIMD_WIDTH`, nur im Metal-Prolog definiert; größere Gruppen behalten eine Summe je SIMD-Gruppe, höchstens 8 serielle Additionen), M4 Pro Stufe 8 GPU-Zeit movie 0,85 → 0,715 s, truehd `auto` 0,35 → 0,28 s: RTX 4080 100-min-Datei Stufe 8 `--backend opencl` 3,79 → 3,55 s; M4 Pro movie Stufe 8 Metal-GPU-Zeit 1,21 → 0,85 s, `auto` 1,10 → 0,65 s (Metal übernimmt nun gut die Hälfte der Rahmen statt ~10 %).
- Jobliste (`flac_gpu::JobList`): je Kandidat ein 16-Byte-Kopf (`EvalJob`: Sample-Offset, Koeffizientenstart, Blockgröße, Ordnung/Shift/`narrow` gepackt) und die Koeffizienten als `i16` nur bis zur Ordnung in einem gemeinsamen Strom (FLAC-Koeffizienten haben höchstens 15 Bit); vorher 148 Byte je Kandidat mit 32 `i32`-Koeffizienten. `GpuWork::gather` kopiert Signale und baut Jobs je Rahmen parallel im rayon-Pool und hängt die Rahmenlisten danach an (100-min-Datei Stufe 8: gather 1,05 → 0,46 s, Stufe 7 auto 2,67 → 2,24 s; Stufe 8 bleibt GPU-gebunden, Kernel 3,6 s, davon ~0,8 s fester Aufwand für 21,6 Mio. Work-Groups und ~1,2 s für neun Reduktionen über die Partitionsordnungen).
- Host (`opencl.rs`): OpenCL wird zur Laufzeit geladen (`opencl3` mit `dynamic`, Apache-2.0, über „or later“ mit LGPL-3 verträglich). `Evaluator` hat `submit`/`ready`/`collect` (`evaluate` = beides); OpenCL hält zwei Auswertungen in Flug (`in_flight` = 2), je mit eigenen persistenten Puffern und eigener Queue: der blockierende Upload eines Batches läuft, während die Kernel des vorigen rechnen; `collect` liest blockierend (ein nicht blockierendes Lesen in pageable Speicher wartet bei NVIDIA schon beim Einreihen auf die Kernel). Queues mit Profiling: `collect` liefert die Belegzeit des Geräts (Ende des letzten Kernels ab Start des ersten bzw. Ende der vorigen Auswertung), der Scheduler nimmt max(Belegzeit, Upload) als Gerätezeit; ohne diese Messung enthielt die Gerätezeit die Wartezeit bis zum Abholen und löste unnötige CPU-Reste aus (Stufe 7 `auto` +0,15 s). Der GPU-Thread pollt mit einem offenen Batch alle 50 µs auf neue Arbeit oder Fertigstellung; ist die CPU-Seite der Engpass, liefert er das fertige Ergebnis vor dem nächsten Upload. Metal: `in_flight` = 1 (Upload ist eine CPU-Kopie in gemeinsamen Speicher, keine Kernelzeiten ohne zusätzliches Crate-Feature), Verhalten wie zuvor. 100-min-Datei RTX 4080: Stufe 8 `--backend opencl` 3,60 → 2,95 s, `auto` 3,81 → 3,10 s, Stufe 7 unverändert ~2,1 s. Launches in Blöcken (Scratch ≤ 256 MB). Ohne `--gpu-device` wird die GPU mit den meisten Compute Units gewählt.
- Pipeline (`flac-runtime`): GPU-Thread wertet Batch k aus, während der rayon-Pool Batch k+1 analysiert und k−1 fertigstellt (zwei `GpuWork`-Sätze im Umlauf). `FLACGPU_TIMING=1` gibt die Phasenzeiten aus.
- `--backend auto` (Standard) ist seit Phase 5 adaptiv, siehe unten. Explizites `--backend opencl` meldet Fehler, statt auf die CPU auszuweichen.
- Bauen: Feature `opencl` (Standard in `flacgpu`/`flac-runtime`); `cargo build --no-default-features` ergibt ein reines CPU-Binary.
- Geprüft: `crates/flac-gpu/tests/opencl_exact.rs` (GPU-Größen = CPU-Referenz für 8…31 Bit, n 17…16384, Ordnung 0…32, Überlauf, beide Suchmodi, eingeschränkte Ordnungsbereiche), `roundtrip_opencl` (alle synthetischen Fälle, Stufen 5/8/11, `flac -t -w`), `diffcheck.py --new-args "--backend opencl"` gegen das Phase-1-Binary: alle 30 Kombinationen (6 Dateien × Stufen 0/3/5/8/11) byteidentisch; ebenso auf der AMD-iGPU (gfx1036, `--gpu-device 1`).
- Beim Test gefunden und in CPU und GPU behoben: `max_usable_order` konnte bei Mindestpartitionsordnung > 0 eine Ordnung liefern, die die Blockgröße nicht teilt (die Presets nutzen immer 0, die Ausgabe war nie betroffen).

### Messwerte OpenCL (RTX 4080, Ryzen 9 7950X; Wandzeit, bestes von 2; Stand Phase 3, aktuelle Werte unter „Messwerte (2026-12-11)“)

| Datei | Stufe | CPU | OpenCL |
|---|---:|---:|---:|
| movie-stereo16 (300 s) | 5 | 0,16 s | 0,31 s |
| movie-stereo16 | 8 | 0,93 s | 0,48 s |
| movie-stereo16 | 11 | 12,5 s | 5,2 s |
| dtsma 7.1/24/96 (21 s) | 8 | 0,30 s | 0,46 s |
| dtsma 7.1/24/96 | 11 | 3,05 s | 1,99 s |
| test2.0 (17 s) | 11 | 0,73 s | 0,60 s |

Gegenüber Phase 1: Stufe 11 bis 16,5× (movie 87 → 5,3 s), Stufe 8 bis 7,7× (movie 4,1 → 0,53 s). GPU-Zeit Stufe 8 movie: 0,24 s für 1,08 Mio. Kandidaten (14 Batches). AMD-iGPU: korrekt, aber 13 s (1 CU) — `auto` meidet sie.

## Phase 6: Härtung

- **Decoder** (`flac-core/src/decode.rs`): dekodiert beliebige FLAC-Rahmen (feste/variable Blockung, alle Subframe-Typen, Methoden 0/1, Escape, Wasted Bits, Stereo), prüft CRC-8/16, Wertebereich, Kopfangaben; rechnet wrappend, damit kaputte Eingaben als Fehler enden.
- **Decoder-Tempo**: `BitReader` lädt das 64-Bit-Wort in einem Schritt und zählt Unärcodes per `leading_zeros` (FLAC-Eingabe vorher ~80 MB/s, jetzt ~150 MB/s PCM).
- **`--version` nur lang**: `-V` ist `--verify` wie bei `flac`; vorher kollidierte es mit dem `-V` von clap, und jeder Debug-Assert-Build (also alle Tests in `app/tests`) brach beim Start ab.
- **`-V/--verify`**: jeder Rahmen wird nach dem Kodieren im Worker dekodiert und mit der Eingabe verglichen (CPU- und GPU-Pfad; im GPU-Pfad behält der Batch dafür seine Eingabe). Kosten bei Stufe 8 ~2 %.
- **Zufallstests** (Fuzz-Ersatz ohne nightly): `decode_tests::random_frames_decode_to_input` (400 Rahmen: alle Stufen, 4…24 Bit, 1–8 Kanäle, n 1…5000, Wasted Bits, 37 Hz…700 kHz), `corrupted_frames_are_rejected_without_panic` (2000 Bitkipper/Kürzungen), `flac-io/tests/robustness.rs` (60 000 mutierte/zufällige WAV-Köpfe, RIFF/extensible/RF64). Gefunden und behoben: Überlauf-Panik im Decoder bei kaputten Daten; `fmt`/`ds64`-Chunks ohne Größengrenze (jetzt ≤ 64 KB).
- **CI** (`.github/workflows/ci.yml`, Remote `github.com/Selur/FlacGPU`): Windows/Linux × x86-64/ARM64 bei Push/PR (fmt, clippy `-D warnings` mit und ohne GPU-Features, Tests in Release; Referenz-`flac` per apt bzw. offizielles xiph-Paket 1.5.0 — Chocolateys flac 1.3.4 lehnt gültige Nicht-Subset-Ströme der Stufe 11 ab); macOS nur `macos-latest` (arm64), nur bei Tags (`v*` oder `X.Y.Z`) und manuell (knappe Runner); ein Tag-Push zusammen mit dem Zweig startete beim ersten Mal keinen eigenen Lauf, dann manuell per `gh workflow run ci.yml --ref <tag>`; `concurrency` bricht überholte Läufe ab. Bei Tags baut `linux-release` nach grünem `test` auf `ubuntu-22.04` und `ubuntu-22.04-arm` (niedrige glibc-Anforderung) die Linux-Zips per `tools/package.py` und hängt sie an das Release des Tags (legt es an, falls es fehlt); `windows-release` (`windows-latest`, statische CRT über `RUSTFLAGS=-C target-feature=+crt-static`, läuft ohne Visual-C++-Laufzeit) und der `macos`-Job selbst (nach den Tests, `--features metal`, `MACOSX_DEPLOYMENT_TARGET=13.0`, nur arm64) hängen ihre Zips ebenso an. Kein Windows-ARM-Paket. Gehostete Runner haben keine GPU: dort wird der CPU-Rückfall von `auto` geprüft.
- **Lizenzen**: `tools/third_party.py` erzeugt `THIRD_PARTY_LICENSES.md` (51 Crates, alle MIT/Apache-2.0/Zlib o. ä., verträglich) und bricht bei unbekannten Lizenzen ab.
- **Pakete**: `tools/package.py [--no-default-features] [--features metal]` → `dist/flacgpu-<version>-<os>-<arch>[-cpu].zip` (`macos`/`windows`/`linux`, `arm64`/`x64`; unbekannte Triples behalten den Rust-Namen) mit Exe, README, LICENSE, Drittlizenzen.
- **Leistungsgrenzen**: `tools/perfcheck.py --record` speichert Zeiten fester Fälle (movie L5/L8 cpu, L8/L11 auto, truehd L8, dtsma L11) maschinenbezogen in `FLACGPU_PERF_BASELINE` (Standard `target/perf-baseline.json`); ohne `--record` Fehler bei > 15 % langsamer.
- **Rechner ohne GPU-Runtime**: OpenCL wird dynamisch geladen; fehlt es, liefert `--list-devices` keine Geräte und `auto` bleibt auf der CPU. Reines CPU-Paket per `--no-default-features`. Auf diesem Rechner nicht simulierbar (OpenCL.dll liegt im System); die CI-Läufe decken es ab.

## Phase 5: adaptiver Scheduler und GPU-Kernel

**Adaptiver Scheduler (`--backend auto`, Standard).** Auf Apple-Systemen mit `--features metal` startet er Metal, sonst eine OpenCL-GPU mit ≥ 16 Compute Units. CPU- und GPU-Pfad liefern bitgleiche Rahmen, daher wird je Batch der schnellere Pfad gewählt (`scheduler.rs`, `Policy`):
- Der erste Batch ist klein (1 Rahmen je Thread) und läuft auf der CPU: liefert früh eine CPU-Rate.
- OpenCL wird erst gestartet, wenn die projizierte Rest-CPU-Zeit (`Rahmen × gemessene Zeit/Rahmen`) ≥ 0,5 s ist (`AUTO_GPU_MIN_SECONDS`) oder die Länge unbekannt ist — sonst kostet der Treiberstart (~0,2 s, kann auch das Prozessende verzögern) mehr, als er bringt. Nur GPUs mit ≥ 16 Compute Units (`AUTO_GPU_MIN_COMPUTE_UNITS`); die beste GPU wird genommen.
- CPU neben der GPU: ist die GPU der Engpass (Gerätezeit E je Rahmen > CPU-Seite H der GPU-Rahmen), kodiert die CPU die letzten Rahmen jedes GPU-Batches selbst, während die GPU den Rest auswertet; Anteil f = (E − H)/(E − H + C) mit der CPU-Rate C, höchstens 50 % (`Policy::cpu_tail`). Der Rest kommt in ganzen Durchgängen (Vielfache der Threadzahl; weniger Rahmen als Threads dauern trotzdem einen Durchgang eines Rahmens, ~3,5 ms bei Stufe 8): gewählt wird t ∈ {0, P, 2P, …} mit dem kleinsten max(E·(N−t), H·(N−t) + C·t). Vorher kostete ein zu kleiner Rest bei 16 Threads (128 Rahmen je Batch, ~1,6 ms Spielraum) mehr, als er sparte: 100-min-Datei Stufe 8 `auto` 16 Threads 5,25 → 3,49 s, 24 Threads 4,15 → 3,51 s, 32 Threads unverändert ~3,7 s (dort ist 24 der beste Wert, weil Hauptthread und Pool um die Kerne konkurrieren). Ausgabe in Reihenfolge (Rest nach den GPU-Rahmen seines Batches). 100-min-Datei Stufe 8: ~11 % der Rahmen auf der CPU, GPU-Zeit 3,32 → 2,89 s, Wand nur 3,94 → 3,83 s, weil Hauptthread (1,66 s GPU-Versorgung + 1,56 s Rest) nun begrenzt; Stufe 7 unverändert (E ≈ H). Nur im adaptiven Modus.
- Während des Starts laufen kurze Batches auf der CPU; würde der nächste Batch auf der CPU ≥ 0,5 s dauern, wartet der Scheduler auf die GPU.
- Danach zwei GPU-Batches als Messung, dann laufend der Pfad mit der kleineren Zeit/Rahmen (abklingende Mittelwerte, Faktor 0,7). Vor einem CPU-Batch werden offene GPU-Batches abgeschlossen (Reihenfolge).
- Kosten eines GPU-Batches = max(CPU-Seite: Analyse + Sammeln + Abschluss, GPU-Zeit des Batches), erfasst beim Abschluss in `finish_batch`: so viel kostet er im überlappenden Dauerbetrieb. Die Wandzeit eines Schritts taugt nicht: bei der kurzen Messung überlappt nichts, die GPU erschien bis 1,65× zu teuer und `auto` blieb bei knapp schnellerer GPU auf der CPU (Hydrogenaudio-Bericht 2026-12-11: RTX A1000 + 20 Threads, 9120 von 76 236 Rahmen auf der GPU).
- Gegenprobe des langsameren Pfads alle `n` Batches mit `n = Messbatches × (langsam/schnell − 1) / 0,02`, begrenzt auf 16…1024 (`PROBE_BUDGET`): die Proben kosten ≤ 2 % der Laufzeit. Mit festem Abstand 16 kostete jede CPU-Probe bei 6× schnellerer GPU so viel wie 6 GPU-Batches. Messung (100-min-Datei aus movie ×20, Stufe 8, RTX 4080, auto vorher → nachher / opencl fest): 32 Threads 6,45 → 4,55 / 4,46 s, 20 Threads 8,31 → 5,39 / 4,55 s, 8 Threads 11,04 → 7,98 / 8,18 s; byteidentisch. Einheitstests der Entscheidungen in `scheduler.rs` (`simulate`).
- `FLACGPU_TIMING=1` zeigt die Entscheidungen; die Zusammenfassung nennt die Rahmen je Pfad.

| Datei / Stufe | CPU | GPU fest | auto |
|---|---:|---:|---:|
| movie L5 | 0,15 s | 0,30 s | 0,16 s |
| movie L8 | 0,92 s | 0,47 s | 0,57 s |
| dtsma L8 | 0,28 s | 0,43 s | 0,28 s |
| dtsma L11 | 3,01 s | 1,73 s | 1,96 s |
| truehd L11 | 4,35 s | 2,47 s | 2,61 s |
| test2.0 L11 | 0,73 s | 0,51 s | 0,60 s |

(GPU-Spalte vor der Kernel-Optimierung unten gemessen.)

**GPU-Kernel.** Durchsatztest `cargo test -p flac-gpu --release --features opencl -- --ignored --nocapture throughput` (n 4096, Ordnung 1–32): Schätzmodus 115 → 118 ns, exakte Partitionssuche **264 → 169 ns** je Kandidat auf der RTX 4080.
- Ursache war Speicherverkehr: jede Partitionsordnung las das gefaltete Residuum (16 KB) erneut aus L2 (10 Durchläufe je Kandidat, ~640 GB/s). Jetzt liest jedes Work-Item seine feinste Partition einmal und summiert die exakten Werte für die `k` aller Ordnungen gleichzeitig in Registern (`#if WG >= MAX_PARTS`; sonst je Ordnung aus dem Speicher). Hinweise aller Knoten vorab (`all_hints`).
- Summen per Baum-Reduktion statt seriell in Work-Item 0 (brachte allein nichts messbar, ist aber sauberer).
- Verworfen: Pruning der Ordnungen über Unter-/Obergrenzen auf der GPU — zusätzliches Local Memory und Reduktionen machten es langsamer (264 → 327 ns).
- Ergebnis Ende-zu-Ende (movie, `--backend opencl`): Stufe 11 5,2 → 3,5 s, Stufe 8 0,48 → 0,45 s. Gegen Phase 1: Stufe 11 bis 24×, Stufe 8 bis 7,8×; `auto` Stufe 11 bis 22×.
- Prüfung: `gpu_exact` prüft jetzt **jedes Gerät** (auch die AMD-iGPU) und zusätzlich große Einreichungen (6000 Kandidaten, `large_batches_match_cpu_reference`).

**Bewertungen (umgesetzt wird nur, was misst):**
- *CUDA*: nicht umgesetzt. Auf NVIDIA läuft derselbe Kernel per OpenCL; der Engpass ist Speicher/Latenz, nicht die API. CUDA brächte Toolkit/NVRTC-Abhängigkeit ohne erwartbaren Gewinn.
- *Vulkan Compute*: nicht umgesetzt. OpenCL deckt Windows/Linux (NVIDIA, AMD, Intel) ab, Metal macOS; 64-Bit-Integer- und Shared-Memory-Unterstützung wären in Vulkan je Gerät zu prüfen.
- *Multi-GPU*: nicht umgesetzt. Hier gibt es nur eine brauchbare GPU (die iGPU ist 30× langsamer als die CPU); der Scheduler teilt bereits zwischen CPU und GPU auf.
- *Stereo-Auswahl*: bleibt exakt (alle vier Signale). Ein Schätzen wäre schneller, kostet aber Kompression (Stufe-8-Variante „Stereo geschätzt“: +0,05 %).
- *Batchgröße*: 1 Rahmen/Thread im ersten Batch, danach 8 Rahmen/Thread (256 bei 32 Threads); bei Stufe 11 ist die GPU ausgelastet, größere Batches bringen dort nichts.
- *Variable Blockgröße* (`--variable-blocksize`, umgesetzt 2026-12-11, siehe unten).

## GPU-Backend Metal (flac-gpu, Phase 4)

- **Ein Algorithmus für alle GPUs**: `kernels/common/evaluate_body.h` enthält die komplette Auswertung; `kernels/opencl/evaluate.cl` und `kernels/metal/evaluate.metal` liefern nur Präludium (Adressraum-/Barrier-Makros `FN`, `GLOBAL`, `GLOBAL_RO`, `LOCAL`, `PRIVATE`, `BARRIER_LOCAL`, `BARRIER_ALL`) und Einstiegspunkt; der Host setzt `#define WG`, Präludium, Rumpf (`#include_body`) und Einstieg zusammen. Die OpenCL-Prüfungen sichern damit auch den Metal-Rumpf.
- Host (`metal.rs`, `objc2-metal` 0.3, nur `target_vendor = "apple"`): Systemgerät (`MTLCreateSystemDefaultDevice`), MSL-Übersetzung zur Laufzeit (`newLibraryWithSource`), Threadgroup 256, Puffer mit `StorageModeShared` (Unified Memory: Hochladen = Kopie in den Puffer, Ergebnisse direkt lesen), ein Command Buffer je Batch mit einem Encoder je Block (Scratch ≤ 256 MB), Parameter per `setBytes`.
- `flac_gpu::Evaluator` (Trait) und `flac_gpu::open(kind, index)` kapseln beide Backends; die Laufzeit kennt nur noch `Engine::Gpu(Box<dyn Evaluator>)`. Cargo-Features: `opencl`, `metal`, intern `gpu`.
- **Abnahme (2026-12-04, Apple M4 Pro, 14 Kerne, macOS 27.2)**: MSL übersetzt beim ersten Lauf; `gpu_exact` 0 Abweichungen (130 gemischte, 6000 große Kandidaten, 16 Runden); Metal-Ausgabe byteidentisch zur CPU in allen 18 Kombinationen (6 Dateien × Stufen 5/8/11) und — nach der deterministischen Mathematik unten — auch zu Windows (36/36). Die NEON-Kernel bestehen dort erstmals die Differenztests auf echter ARM-Hardware.
- Tempo M4 Pro (Metal / CPU, Wandzeit): Stufe 8 movie 1,36 / 1,33 s, truehd 0,64 / 0,52 s, dtsma 0,33 / 0,38 s; Stufe 11 movie 22,3 / 18,5 s, truehd 9,1 / 6,6 s, dtsma 4,2 / 6,4 s. Die 14 NEON-Kerne sind meist schneller als die 20-Kern-GPU; Metal gewinnt bei 8 Kanälen/96 kHz. `auto` nutzt Metal deshalb nur per Messung (siehe Scheduler).
- Apples OpenCL 1.2 (deprecated) läuft ebenfalls: die Warteschlange fällt auf die 1.2-Funktion zurück, wenn `clCreateCommandQueueWithProperties` fehlt.
- Mac-Werkzeuge: Rust 1.100.1; Quellen per tar aus dem Windows-Arbeitsbaum (Orte in `local/README.md`). Referenzdecoder ist ein statisches `flac` 1.5.0 (arm64), übergeben per `FLACGPU_REF_FLAC`; ohne die Variable nimmt `tools/mac-validate.sh` `flac` aus dem PATH. Damit laufen auf dem Mac alle Rundläufe (inkl. `roundtrip_gpu` für Metal und Apples OpenCL), und 36/36 Metal- und CPU-Kodierungen der sechs Testdateien bestehen `flac -t -w`.

## Plattformunabhängige Ergebnisse (2026-12-04)

- **Befund**: Windows und macOS lieferten für die 8-Kanal/96-kHz-Datei andere Bytes (beide gültig). Ursache: `cos` (Fenster), `log2` (Ordnungsschätzung, Quantisierung) und `powf` der Plattform-Mathebibliotheken unterscheiden sich in den letzten Bits (Fingerabdruck-Beispiel `cargo run --release -p flac-core --example fingerprint` auf beiden Systemen verglichen); kleine Fensterunterschiede kippten gelegentlich eine Entscheidung.
- **Lösung**: `flac-core/src/encoding/dmath.rs` — eigenes `cos` (Cody-Waite-Reduktion mit dreiteiligem π/2, fdlibm-Polynome) und `log2` (Exponent/Mantisse aus den Bits, atanh-Reihe), `floor_log2` exakt aus dem Exponenten. Nur IEEE-Grundrechenarten, die überall korrekt gerundet sind; Rust fusioniert und reassoziiert nicht. Konstanten als Bitmuster. Genauigkeit ≤ 4·10⁻¹⁶; `golden_bits` prüft Bitmuster und schlägt auf jeder abweichenden Plattform fehl.
- **Ergebnis**: Mac (CPU, Metal) und Windows (CPU, NVIDIA, AMD, auto) byteidentisch. Auswirkung auf die Größe: nur dtsma ändert sich um wenige Bytes, gesamt +0,0004 %. Neues Basis-Binary für `diffcheck.py` ist dieser Stand.

## AMD-OpenCL: Warteschlange je Batch neu (2026-12-04)

- **Befund** (durch 30-fache Wiederholung der GPU-Tests): Die AMD-iGPU (gfx1036, AMD-APP 3652.0) lieferte ab dem zweiten `evaluate`-Aufruf derselben Warteschlange zeitweise falsche Größen (meist zu groß, einmal Müll), in beiden Suchmodi, schon seit Phase 3. NVIDIA und Apple: 0 Fehler.
- **Eingegrenzt**: keine Abhilfe durch volle Barrieren, `volatile`-Scratch, Work-Group 64/128, neues Kernel-Objekt, neues Programm, neue Puffer, blockierende Uploads, `clFinish`, Pausen; Abhilfe durch neuen Kontext oder neue **Warteschlange**. Keine Lesevorgänge auf nicht geschriebenen lokalen Speicher gefunden; Ursache vermutlich im Treiber.
- **Lösung**: `opencl.rs` erzeugt je `evaluate` eine neue In-Order-Warteschlange (Kosten vernachlässigbar, NVIDIA-Tempo unverändert). 15 volle Testläufe mit je 16 Runden: 0 Fehler. `large_batches_match_cpu_reference` wertet jetzt jede Geräteprüfung 16-mal aus, damit sporadische Fehler in einem Lauf auffallen.

## CPU-Kernel (flac-cpu)

- `DspKernels` (flac-core) kapselt die heißen Schleifen: `autocorrelation`, `fixed_residual`, `lpc_residual`, `partition_stats` (Falten, Summen, Escape-Breite je Partition), `rice_sums3` (exakte Rice-Summen für k, k+1, k+2 aller Partitionen einer Ordnung). `ScalarKernels` ist das Orakel.
- `flac-cpu/src/portable.rs`: eine für Autovektorisierung geschriebene Fassung (`#[inline(always)]`); `variants.rs` kompiliert sie per `#[target_feature]` als `PortableKernels` (Baseline: SSE2 bzw. NEON auf AArch64), `Sse41Kernels` (32-Bit-Multiplikation `pmulld` statt SSE2-Emulation), `AvxKernels` (VEX, 256-Bit-Float), `Avx2Kernels`, `Avx512Kernels` (F/BW/VL). Auto wählt AVX-512 → AVX2 → AVX → SSE4.1 → Portable. Messung (Ryzen 7950X, alle Stufen auf derselben CPU erzwungen, movie Stufe 8, 32 Threads, `--backend cpu`): Portable 1,46 s, SSE4.1 1,31 s, AVX 1,17 s, AVX2 1,00 s, AVX-512 0,92 s; LPC-Residuum Ordnung 12: 5,37 / 2,28 / 2,63 / 1,30 µs. Alle Stufen byteidentisch. `dispatch.rs` wählt zur Laufzeit; `--cpu-optimization auto|scalar|portable|avx2|avx512`, eine nicht unterstützte explizite Wahl ist ein Fehler.
- LPC-Residuum: 32-Bit-Lanes, wenn `(Σ|c| + 1) · max|x| < 2³¹` (dann ist jede Teilsumme und das Residuum exakt), sonst 64-Bit-Lanes mit Überlaufprüfung. Bei ≤ 17 Bit Samplebreite garantiert die Präzisionsgrenze den 32-Bit-Pfad.
- Autokorrelation: über die Lags vektorisiert, jede Lag summiert weiter in aufsteigender Samplereihenfolge ab demselben Startwert wie `Iterator::sum` → bitgleiche f64-Ergebnisse (Rust reassoziiert und fusioniert nie). Der Test prüft die Bitmuster. Sie läuft nur über die Zeilen, in denen das Fenster nicht null ist (`WindowSet::rows`, Teilbereiche von PartialTukey, PunchoutTukey ohne Lücke; Produkte außerhalb sind null): Stufe 8 ~36 % weniger Zeilen, `analyze` 140 → 122 µs je Stereo-Rahmen, Bytes gleich.
- Ordnungsauswahl (`OrderSearch::Estimate`): die Bitschätzung jeder Ordnung wird einmal je Fenster berechnet und dann sortiert (vorher im Vergleicher bei jedem Vergleich neu, mit Logarithmus); `analyze` Stufe 8 125 → 96 µs je Stereo-Rahmen, Stufe 7 100-min-Datei `auto` 2,23 → 2,11 s. Ausprobiert und verworfen (2026-12-11): eigenes Runden statt `f64::round` in `quantize` (langsamer), Rice-Summen aller Ordnungen in einem Durchgang (27 Akkumulatoren bleiben nicht in Registern, 3,3× langsamer als neun `rice_sums3`-Durchgänge), Nullprüfung je Zeile in der Autokorrelation (3× langsamer). Ein leerer GPU-Kernel kostet für 21,6 Mio. Work-Groups nur 0,04 s; der feste GPU-Aufwand je Lauf ist der Upload (~0,5 s, vor allem 4,6 GB Samples), während dem die GPU wartet.
- `rice_sums3`: `Σ⌊b/2⌋ = (Σb − Σ(b&1))/2`, `Σ⌊b/4⌋ = (Σb − Σ(b&3))/4` — ein 64-Bit-Akkumulator, zwei 32-Bit.
- MD5-Eingabe: breitenspezialisierte Umwandlung (1/2/3/4 Byte). MD5 selbst (md-5, reines Rust, ~0,57 GB/s, `md5sum` ~0,9 GB/s) ist der serielle Boden bei niedrigen Stufen (seit 2026-12-11 eigenes MD5, siehe „MD5 mit kurzer Abhängigkeitskette“). Auf eigenem Thread (2026-12-11) sank die 100-min-Datei (1,15 GB) bei Stufe 0 von 2,73 auf 2,05 s, bei Stufe 3 von 2,72 auf 2,11 s, bei Stufe 5 von 2,84 auf 2,38 s (Bytes gleich); ohne MD5 braucht Stufe 3 1,54 s.
- Differenztest `crates/flac-cpu/tests/kernels.rs`: alle auf der CPU verfügbaren Sätze gegen Skalar, inkl. 8…31 Bit, Extremwerte, Ordnung 1…32, Shift 0…15, Überlauffälle.

## Messwerte (2026-12-11, Ryzen 9 7950X, 16 Kerne/32 Threads, AVX-512-Kernel, RTX 4080)

Größe relativ zu `flac` (git-59fa340) derselben Stufe; alle Ausgaben bestehen `flac -t`. Zeiten: bestes von 3 Läufen, Wandzeit inkl. Prozessstart, Standardeinstellungen (MD5, fsync; flacgpu `auto`, `flac -X -j 16`, FLACCL 2.2.6 ohne `--cpu-threads`). Die Größen von flacgpu bei Stufe 5 sind seit der korrigierten Partitionsordnungsschätzung bei Mehrkanalmaterial kleiner als am 2026-12-03.

| Datei | flacgpu -5 | FLACCL -5 | flacgpu -8 | FLACCL -8 | Zeit -5 flacgpu/flac/FLACCL | Zeit -8 flacgpu/flac/FLACCL |
|---|---:|---:|---:|---:|---|---|
| test2.0 (17 s) | −0,62 % | −0,40 % | −0,54 % | −0,13 % | 0,07 / 0,06 / 0,32 s | 0,10 / 0,06 / 0,32 s |
| test5.1 (33 s) | −3,58 % | +87,06 % | −2,71 % | +1,98 % | 0,09 / 0,08 / 0,35 s | 0,10 / 0,08 / 0,34 s |
| testMono (120 s) | −0,21 % | +0,12 % | −0,12 % | +0,03 % | 0,08 / 0,07 / 0,35 s | 0,14 / 0,07 / 0,37 s |
| movie-stereo16 (300 s) | −0,20 % | +0,08 % | −0,08 % | +0,30 % | 0,18 / 0,15 / 0,53 s | 0,50 / 0,16 / 0,53 s |
| truehd 7.1/24 (61 s) | −1,68 % | +0,18 % | −1,53 % | +0,77 % | 0,19 / 0,15 / 0,51 s | 0,37 / 0,14 / 0,51 s |
| dtsma 7.1/24/96 (21 s) | −0,23 % | +3,07 % | −0,32 % | +0,65 % | 0,18 / 0,11 / 0,46 s | 0,26 / 0,11 / 0,46 s |

100-min-Datei (movie ×20, 1,15 GB): `flac -8 -j 16` 1,7 s (497 386 320 B); flacgpu Stufe 8 `auto` 3,55 s, mit `--no-fsync` 3,10 s (497 020 677 B, −0,07 %), CPU allein ~14 s; FLACCL `-8` 4,58 s, mit `--cpu-threads 8` 2,44 s (498 846 736 B, +0,29 %). Stufe 5: flacgpu 2,29 s (`--no-fsync` 1,82 s), FLACCL 4,60 s bzw. 2,47 s, flac 1,4 s. Bei Stufe 8 ist FLACCL mit zusätzlichen CPU-Threads auf langen Dateien schneller, flacgpu erzeugt 0,37 % kleinere Dateien.

`tools/perfcheck.py` (Basis `perf-baseline.json`, neu aufgenommen 2026-12-11; die vom 2026-12-03 liegt daneben als `perf-baseline-2026-12-03.json`): movie Stufe 5 CPU 0,15 → 0,12 s, Stufe 8 CPU 0,92 → 0,74 s, Stufe 8 `auto` 0,56 → 0,49 s, Stufe 11 `auto` 3,80 → 2,75 s, truehd Stufe 8 `auto` 0,40 → 0,34 s, dtsma Stufe 11 `auto` 1,33 → 1,25 s.

Threadzahl (100-min-Datei, Median aus 3): mit GPU sind etwas weniger Threads schneller (Stufe 5: 20 Threads 1,60 s gegen 32 Threads 1,80 s; Stufe 7: 24 → 2,01 gegen 2,11 s; Stufe 8: 24 → 3,05 gegen 3,12 s), der reine CPU-Pfad braucht alle (Stufe 8 movie 24 Threads 0,91 s gegen 32 Threads 0,78 s). 30 statt 32 Threads brächten auf diesem Rechner ~3 % bei Stufe 5, kosteten auf dem M4 Pro (14 Kerne, ohne SMT) aber 2 von 14 Kernen; der Standard bleibt „alle logischen CPUs“.

Verworfen (2026-12-11): 16-Bit-Upload der Samples, wenn ein Batch passt (zwei Kernelvarianten; seit der Überlappung von Upload und Kernel 0–3 %, im Rauschen); für Stufe 8 nur auf der CPU gibt es keinen billigen bytegleichen Hebel mehr (neun `rice_sums3`-Durchgänge je Kandidat, 1 176 von ~2 640 µs je Rahmen, laufen nahe Speichertempo; das Zusammenlegen von Residuum und Partitionsstatistik spart höchstens ~4 %).

Messwerte 2026-12-03 (vor den Optimierungen dieses Tages), gleiche Spalten, Zeit -5 ohne FLACCL, `flac` einfädig:

| Datei | flacgpu -5 | FLACCL -5 | flacgpu -8 | FLACCL -8 | Zeit -5 flacgpu/flac | Zeit -8 flacgpu/flac/FLACCL |
|---|---:|---:|---:|---:|---|---|
| test2.0 (17 s) | −0,60 % | −0,40 % | −0,54 % | −0,13 % | 0,04 / 0,04 s | 0,09 / 0,06 / 0,33 s |
| test5.1 (33 s) | −1,87 % | +87,06 % | −2,71 % | +1,98 % | 0,07 / 0,07 s | 0,09 / 0,08 / 0,34 s |
| testMono (120 s) | −0,21 % | +0,12 % | −0,12 % | +0,03 % | 0,06 / 0,06 s | 0,13 / 0,10 / 0,36 s |
| movie-stereo16 (300 s) | −0,20 % | +0,08 % | −0,08 % | +0,30 % | 0,16 / 0,28 s | 0,94 / 0,67 / 0,53 s |
| truehd 7.1/24 (61 s) | −0,15 % | +0,18 % | −1,53 % | +0,77 % | 0,20 / 0,22 s | 0,42 / 0,41 / 0,50 s |
| dtsma 7.1/24/96 (21 s) | −0,19 % | +3,07 % | −0,32 % | +0,65 % | 0,17 / 0,16 s | 0,31 / 0,28 / 0,46 s |

Phase-2-Gewinn gegenüber Phase 1 (gleiche Bytes, `tools/diffcheck.py`): Stufe 8 2,8–3,8×, Stufe 11 6,6–7,7×, Stufe 5 bis 1,8× (movie: 0,35 → 0,16 s), Stufe 0 0,22 → 0,14 s.

Einzelthread, 64 Stereo-Rahmen à 4096 (`cargo bench -p flac-cpu`): Stufe 8 1166 → 254 ms, Stufe 5 72 → 21 ms. Kernel: LPC-Residuum Ordnung 12 25,3 → 1,3 µs, Autokorrelation 13 Lags 29 → 10,9 µs, exakte Rice-Suche über alle Ordnungen 37 → 7,6 µs.

Skalierung Stufe 8 (movie, Stand 2026-12-03): 8 Threads 2,84 s, 16 → 1,59 s, 32 → 0,94 s; rechengebunden. Am 2026-12-11: 16 Threads 0,93 s, 24 → 0,91 s, 30 → 0,77 s, 32 → 0,78 s.

### Kosten der Suchbreite von Stufe 8 (Einzelthread, 64 Rahmen, relative Größe)

| Variante | Zeit | Größe |
|---|---:|---:|
| Stufe 8 | 100 % | 550 951 B |
| ohne exakte Partitionsordnungssuche | ~45 % | +6 B (+0,001 %) |
| ohne Präzisionssuche | ~62 % | +146 B (+0,03 %) |
| ohne beides | ~37 % | +155 B (+0,03 %) |
| nur ein Fenster | ~21 % | +583 B (+0,11 %) |
| Stereo geschätzt | ~51 % | +251 B (+0,05 %) |
| nur Fixed | ~5 % | +9,4 % |
| Stufe 5 | ~8 % | +2949 B (+0,54 %) |

Die exakte Partitionsordnungssuche kostet in Stufe 8 über die Hälfte der Zeit für 0,001 %. Selur hat am 2026-12-03 entschieden: Stufe 8 bleibt unverändert (Qualität vor Tempo). Tempo kommt aus Kerneln und Backends, nicht aus schmalerer Suche.

## Variable Blockgröße (`--variable-blocksize`, 2026-12-11)

- `EncoderConfig::variable_blocks` (CLI: 2, sonst 0): jeder volle Block wird als ein Rahmen, als zwei Hälften oder (rekursiv) als vier Viertel kodiert; Hälften gewinnen nur, wenn ihre Bytes zusammen *echt* kleiner sind (Gleichstand: ein Rahmen). Teilung nur bei vollen Blöcken, gerader Teilbarkeit und Teilblöcken ≥ 64 Samples (`split_depth`); der kurze letzte Block bleibt ungeteilt. Ungültige Kombination mit `-b` → Fehler.
- Strom: Sync `0xFFF9`, Kopfnummer = Nummer des ersten Samples; STREAMINFO am Anfang mit 1024…4096, am Ende mit den tatsächlich benutzten Größen (Minimum ohne den letzten Rahmen); Seektable unverändert über Samplepositionen.
- Auswahl (`FrameEncoder::split_candidates`, `SplitPlan::choose`; CPU- und GPU-Pfad rufen dieselben Funktionen, Bytes daher gleich): bis Stufe 3 alle 7 Knoten des Baums (Block, 2 Hälften, 4 Viertel) voll kodiert, Baumregel wie oben. Ab Stufe 4 (`split_scout` aus `split_scout_level`: ab Stufe 4 → Späher Stufe 0) kodiert ein billigerer Encoder („Späher“) alle 7 Knoten, die nach seiner Größe beste Teilung wird gewählt, und voll kodiert werden nur der ganze Block und die Rahmen dieser Teilung; geschrieben wird die Teilung nur, wenn sie voll kodiert echt kleiner ist als der ganze Block (damit nie größer als feste Blockung, abgesehen von ~2 Byte Kopf je Rahmen). Simulation über 8 Dateien × Stufe 5/8 (alle 7 Knoten mit Stufe 0/3/voll kodiert, 10 218 Blöcke): Späher Stufe 3 behält 95–97 % des Gewinns bei 1,34 vollen Kodierungen je Block statt 7 (ohne den Vergleich mit dem ganzen Block nur 71–76 % mit Späher Stufe 0, teils größer als fest; mit ihm behalten bei Stufe 4–6 die Späher 0/1/2/3 je 95–97 %, bei Stufe 8 Späher 0 94,8 % gegen 95,2 %; eine LPC-Fehlerschätzung aus der Autokorrelation sagte den Gewinn kaum voraus, 37 %).
- GPU: je Block die Pläne der gewählten Knoten in einer Jobliste, Späher auf den CPU-Threads in `analyze_batch`. CPU, OpenCL, `auto` und Metal bytegleich (8 Dateien Stufe 5/8, Rundlauftests, Golden-Korpus, Windows und M4 Pro). `--verify` prüft jeden Teilrahmen.
- Größe Stufe 8 (fest → variabel, Späher 0): test5.1 −1,20 % (voller Baum −1,32 %), truehd −0,88 % (−0,91 %), test2.0 −0,23 %, movie −0,04 %, dtsma −0,04 %, Holz/Metall −0,04 %, 100-min-Datei −0,039 % (−0,046 %), testMono +0,01 %, Bach-Klavier (24 Bit) +0,06 %: der Kopf trägt die Samplenummer (hier 4 statt 2 Byte), ~2 Byte je Rahmen, und auf gleichmäßigem Material lohnen Teilungen selten. Darum bleibt es eine Option.
- Tempo 100-min-Datei (`--no-fsync`, bestes von 2; fest → voller Baum → Späher Stufe 3): Stufe 5 `auto` 1,77 → 3,76 → 3,50 s, CPU 1,73 → 4,69 → 3,46 s; Stufe 8 `auto` 3,03 → 12,2 → 4,67 s, CPU 14,2 → 50,7 → 19,6 s.
- Späher je Stufe (2026-12-11, 100-min-Datei, `auto`, fest / Späher 0 / 1 / 2 / 3, Gewinn Späher 0 gegen 3): Stufe 4 1,72 / 2,44 / 2,65 / 3,07 / 3,39 s (−0,066 % gegen −0,070 %), Stufe 5 1,77 / 2,61 / 2,91 / 3,26 / 3,60 s (−0,066 % / −0,069 %; CPU 1,78 / 2,60 / – / – / 3,51 s), Stufe 6 1,93 / 3,00 / 3,21 / 3,58 / 3,92 s (−0,037 % / −0,039 %), Stufe 8 3,11 / 4,22 / 4,22 / 4,48 / 4,73 s (−0,039 % / −0,041 %; CPU 14,3 / 18,9 / – / – / 19,6 s). Ab Stufe 4 daher Späher 0 (Stufe 7: 4,22 → 3,16 s, −0,041 % → −0,039 %; Stufe 8 im selben Lauf 4,79 → 4,14 s, −0,041 % → −0,039 %; fest 2,09 bzw. 3,28 s). Stufe 9–11 (truehd/movie, `--lax`): Späher 0 und 3 gleich schnell (truehd Stufe 11 3,08 gegen 3,07 s, movie 4,11 gegen 4,07 s; die volle Suche überwiegt), Gewinn gleich (±0,004 %), daher dieselbe Regel.

- Tiefere Teilung bis 512 (Tiefe 3, gemessen 2026-12-11, nicht übernommen): Stufe 8 truehd −0,88 → −0,94 %, Holz/Metall −0,04 → −0,08 %, test2.0 −0,233 → −0,239 %, sonst ±0,001 %; 100-min-Datei −0,0386 → −0,0387 %, Zeit Stufe 5 2,66 → 3,01 s (+13 %), Stufe 8 4,13 → 4,22 s (+2 %). Ein 8192er-Grundblock ist bei ≤ 48 kHz nicht Subset (höchstens 4608) und daher keine Voreinstellung.

## GPU-Work-Group-Größe (2026-12-11)

256 bleibt auf allen Geräten (OpenCL: 256, sonst 128 oder 64 nach `max_work_group_size`; Metal: 256). Messung mit `FLACGPU_WORK_GROUP` (Zweierpotenz 32…1024, nur zum Messen; Ausgabe hängt nicht davon ab, geprüft byte-gleich): RTX 4080, 100-min-Datei, `--backend opencl`: Stufe 5 64/128/256/512/1024 = 1,87/1,85/1,81/1,87/1,85 s, Stufe 8 4,59/4,48/3,03/3,88/6,49 s, Stufe 11 64/128/256 = 92,5/91,7/53,9 s; AMD-iGPU (gfx1036), truehd: Stufe 5 64/128/256 = 2,03/1,49/1,56 s, Stufe 8 9,50/7,20/4,59 s; M4 Pro (Metal), truehd Stufe 8 64…1024 = 0,75/0,54/0,32/0,52/0,71 s.

## Metal: zwei Auswertungen in Flug (2026-12-11, verworfen)

`in_flight` = 2 wie bei OpenCL, mit der GPU-Zeit des Command Buffers (`GPUStartTime`/`GPUEndTime`) als Gerätezeit: `--backend metal` unverändert (truehd Stufe 8 0,33/0,33 s, movie 0,77/0,76 s; das Hochladen ist bei gemeinsamem Speicher nur eine Kopie), `auto` deutlich langsamer (truehd 0,30 → 0,42 s, movie 0,55 → 0,94 s). Die GPU-Zeit allein (eine Auswertung in Flug) ändert `auto` nicht (gleiche Bytes, Zeiten im Rauschen, Stufe 11 eher langsamer). Metal bleibt bei einer Auswertung und ohne Zeitmeldung.

## CPU-Pfad bei Stufe 8: Profil und ein verworfener Ansatz (2026-12-11)

Profil mit vorübergehenden Zeitmessern (ohne Adminrechte kein Sampling mit dem Windows Performance Toolkit), Einzelthread, `-8 --backend cpu`: movie 60 s 2,09 s, truehd 20 s 1,35 s Rahmenkodierung; davon Rice-Suche 82–83 %, Residuum 11 %, Fenster/Autokorrelation/Levinson/Quantisierung zusammen 3 %, Rest 3 %. Bei `-5` (nur die geschätzt beste Partitionsordnung exakt) Rice-Suche ~50 %. Die Rice-Suche bei `-8` (movie 60 s, 1,82 s): 9 Durchgänge `rice_sums3` (je Partitionsordnung einer) zusammen 0,82 s (SIMD über Samples, Residuum im L1), Buchhaltung je Partition (Schätzung und exakte Parameterwahl für 511 Partitionen der 9 Ordnungen je Kandidat) ~0,75 s, Falten und Statistik ~0,25 s.

Verworfen: gemeinsame Summen für alle Ordnungen (je feinster Partition `Σ(u >> k)` für die bis zu 8 Parameter, die ihre umgebenden Partitionen brauchen, in einem Durchgang mit 64-Bit-Lanes und variablen Vektor-Shifts; jede Ordnung addiert daraus). Bytes gleich, aber langsamer (Rice-Suche 1,74 → 2,66 s): der gemeinsame Durchgang (0,78 s) ist nicht schneller als die 9 SIMD-Durchgänge (0,82 s), und die Vorbereitung (Hinweise aller 511 Partitionen, `k`-Bereiche) kostet 0,71 s zusätzlich. Eine Variante mit kurzen Schleifen je feinster Partition und `k` war ebenfalls langsamer (2,23 s). Der Abstand zu `flac -8` kommt aus der Suchbreite (siehe libFLAC-Abschnitt), nicht aus langsamen Kernen.

## Doppelte Kandidaten auf der GPU zusammengelegt (2026-12-11)

Kandidaten eines Signals mit gleicher Ordnung, gleichem Shift und gleichen Koeffizienten ergeben denselben GPU-Job und dieselbe Größe; `GpuWork::gather` legt solche Kopien zu einem Job zusammen (`candidate_jobs` ordnet jedem Kandidaten seinen Job zu, `finish_batch` liest darüber), Bytes gleich. Anteil exakter Kopien (`FLACGPU_TIMING` zeigt jetzt „Kandidaten, GPU-Jobs“): Stufe 7–10 0–4,5 % (truehd 1,8–2,9 %, movie 0,1–1,5 %, test2.0 0–1 %, Bach 0,2–4,5 %), Stufe 11 19–23 % (aus der dreistufigen Präzisionssuche). Darum nur bei `precision_search >= 3` (heute Stufe 11); bei `-8` kostete das Hashen von 21 Mio. Kandidaten etwa so viel, wie es sparte. Stufe 11: 100-min-Datei 44,9 → 40,6 s, truehd 1,61 → 1,36 s, movie 2,9 → 2,45 s, dtsma 1,04–1,11 → 0,91–0,99 s (OpenCL); `-8` unverändert (2,90–3,05 gegen 2,87–3,01 s). Golden-Korpus (`-11 --lax` auf jedem GPU-Backend) und Metal = CPU bei truehd `-11` geprüft.

## libFLAC-Quelltext auf Tempo-Hinweise geprüft (2026-12-11)

`stream_encoder.c` (xiph/flac master): Stufe 8 = Mid/Side, LPC bis 12, keine Präzisionssuche (`do_qlp_coeff_prec_search` aus), keine erschöpfende Modellsuche, Partitionsordnung bis 6, Fenster `subdivide_tukey(3)`. Je Fenster schätzt libFLAC die beste Ordnung (`FLAC__lpc_compute_best_order`) und kodiert nur diese (`min_lpc_order = max = guess_lpc_order`), ebenso nur die geschätzte Fixed-Ordnung und keine, deren geschätzte Bits je Sample die Samplebreite erreichen („don't even try“); die Rice-Parameter wählt es nach einer Schätzung aus der Partitionssumme (`count_rice_bits_in_partition_`: `(1+k)·n + (Σ >> (k−1)) − n/2`, nie exakt gezählt). Dazu handgeschriebene SSE2/SSSE3/AVX2-Kerne je Ordnung und Breite und Rahmen-Threads (`-j`). Ergebnis: der Abstand bei `-8` kommt aus der Suchbreite (libFLAC kodiert je Kanal eine Handvoll Kandidaten exakt, flacgpu bei `-8` rund 300 je Rahmen), nicht aus einem bytegleich übertragbaren Kniff; `--fast` schließt ihn. Für den CPU-Pfad bleiben libFLACs spezialisierte Kerne je Ordnung ein Vorbild.

## GPU-Kernel bei Stufe 8: Messung und Warp-Shuffles auf NVIDIA (2026-12-11)

Kernelzeit der 100-min-Datei bei `-8` (`--backend opencl`, RTX 4080, OpenCL-Profiling) nach Stufen, gemessen mit vorzeitigem Ende des Kernels (Ergebnisse dabei ungültig): Residuum samt festem Aufrufaufwand 0,73 s (28 %), Partitionsstatistik +0,07 s, Rice-Hinweise +0,05 s, exakte Suche über alle Partitionsordnungen +1,80 s (68 %; davon Durchgang über das Residuum in Registern 0,59 s, je Ordnung Summen/Kosten/Barrieren 1,05 s, Wahl der besten Ordnung 0,18 s); gesamt 2,65 s. Die Statistik (jeder Thread liest seine Partition seriell) kostet trotz ungünstiger Zugriffe fast nichts.

- Gruppensummen je Ordnung in einem Schritt (erster Thread einer Gruppe addiert seriell, eine Barriere statt `l`): langsamer (2,79–2,90 s), verworfen.
- Residuum im lokalen Speicher statt im globalen Scratch (Prototyp mit `-DLOCAL_RESIDUAL=4096`, 16 KB je Work-Group zusätzlich zu ~21 KB): langsamer, Kernelzeit 2,39 → 2,94 s bei gleichen Bytes; weniger gleichzeitige Work-Groups je SM wiegen schwerer als der gesparte Speicherverkehr (der globale Scratch liegt offenbar größtenteils im 64-MB-L2 der RTX 4080). Verworfen.
- Warp-Shuffles wie auf Metal: NVIDIAs OpenCL hat keine Shuffle-Funktion, nimmt aber Inline-PTX (`shfl.sync.down.b32`); der Pfad mit `SIMD_WIDTH` = 32 wird bei NVIDIA-Geräten mit `-DNVIDIA_SHUFFLE` gebaut (lehnt ein Treiber das ab, ohne). Kernelzeit 2,69 → 2,35 s (−12,5 %), Bytes gleich (auch RTX = AMD-iGPU, die den portablen Kernel behält, = CPU). Wandzeit 100-min-Datei: `-8 --backend opencl` 3,05–3,11 → 2,80–2,96 s, `-8` (auto) 3,18–3,43 → 2,98–3,09 s, `-11 --lax --backend opencl` 54,8–55,7 → 51,3–52,4 s.

## GPU einmal für mehrere Eingaben (2026-12-11)

`flac_runtime::GpuCache` (neu, mit `encode_with_gpu_cache`; `encode` unverändert): der GPU-Thread nimmt das Gerät aus dem Cache, öffnet nur sonst eines und legt es am Ende zurück, wenn während der Datei kein GPU-Fehler auftrat (sonst öffnet die nächste neu). Bei `auto` startet eine schon offene GPU ab dem ersten Batch (sonst erst, wenn genug CPU-Arbeit absehbar ist); fand `auto` keine brauchbare GPU, merkt sich der Cache das. Die CLI gibt allen Eingaben denselben Cache. Test `several_inputs_share_the_gpu_without_changing_output` (`app/tests/check.rs`, je gefundenem GPU-Backend): drei Dateien gemeinsam kodiert = jede einzeln kodiert, bytegleich (Windows OpenCL, M4 Pro Metal).

12 Titel à 4 min (aus der 100-min-Datei), `--no-fsync`, je 3 Läufe, alle 12 Ausgaben bytegleich mit vorher: `-8` (auto) 3,80–4,48 → 2,18–2,19 s (−45 %), `-8 --backend opencl` 3,48–3,58 → 2,08 s (−41 %), `-5` 0,88–0,92 → 0,85–0,87 s, `-8 --fast` unverändert 1,24–1,27 s (dort startet `auto` bei 4-min-Titeln die GPU gar nicht, die CPU allein reicht). Erster Titel 0,47 s (öffnet die GPU, CPU-Batches bis dahin), jeder weitere 0,16–0,17 s fast ganz auf der GPU.

## MD5 mit kurzer Abhängigkeitskette (2026-12-11)

`flac-runtime/src/md5fast.rs` ersetzt `md-5` beim Kodieren und bei `-t` (`md-5` bleibt Dev-Abhängigkeit als Vergleich). MD5 ist eine lange Kette abhängiger Operationen; nach <https://github.com/animetosho/md5-optimisation> (MIT/Apache-2.0): G-Runden als `(d & b) + (!d & c)` (der Teil ohne `b` wird vorher addiert, `b` geht nur durch ein AND), Nachrichtenwort und Rundenkonstante vorab. LLVM ordnete die Summen um und schob die Konstante hinter den `b`-Term auf den kritischen Pfad zurück (im Assembler sichtbar: `and → lea → add $k → rol → add`); ein leeres `asm!` (`opaque`, kein Befehl; x86/x86-64/ARM, sonst ohne) hält den vorab berechneten Teil fest. Ohne diese Sperre nur +9 %. Geprüft: RFC-1321-Testvektoren, Vergleich mit `md-5` für alle Längen 0…299 und Blockgrenzen in Stücken von 1…200 Byte, Golden-Korpus und `flac -t` (STREAMINFO-MD5 bytegleich), auf Windows, M4 Pro (ARM64) und CachyOS.

- Durchsatz (256 MB): 7950X `md-5` 0,89 GB/s → 1,17 GB/s (+32 %; OpenSSL 4.1 1,23 GB/s; mit `target-cpu=native` `md-5` 1,03, eigenes 1,17); M4 Pro 0,92 → 0,96 GB/s. Die I-Runde als `-1 - (c ^ (!b & d))` (Konstante −1, Subtraktion) war ohne BMI langsamer (1,12 GB/s) und wurde nicht übernommen; die AVX-512-Variante des Repos hilft auf Zen 4 nicht (Vektorrotation 2 Takte).
- 100-min-Datei nach `nul`, je 4 Läufe: `-0` 1,47–1,51 → 1,17–1,18 s (−20 %), `-5` 1,66–1,71 → 1,49–1,53 s (−10 %), `-8 --fast` 1,82–1,88 → 1,75–1,86 s, `-8` unverändert (GPU-gebunden); `-t` derselben Datei 2,65–2,77 → 2,34–2,42 s.

## Schreib-Thread (2026-12-11)

Die fertigen Rahmen eines Batches gehen über einen begrenzten Kanal (höchstens 2 Batches) an einen eigenen Schreib-Thread (`FrameSink` in `scheduler.rs`), der Hauptthread kodiert derweil den nächsten Batch; die Puffer kommen zur Wiederverwendung zurück, ein Schreibfehler hat Vorrang vor dem Folgefehler. Stdout schreibt dafür über `stdout()` statt `stdout().lock()`. Bytes gleich. 100-min-Datei, `--no-fsync`, je 4 Läufe abwechselnd: `-8 --fast --backend cpu` 2,34–2,40 → 2,22–2,23 s (−6 %), GPU-Pfad im Rauschen (`-8 --fast` 1,88–1,95 → 1,82–1,96 s, `-5`, `-8`, `-0` gleich): die Schreibphase des Hauptthreads fiel von 0,23 auf 0,002 s, die Wandzeit blieb. Bei `-8 --fast` mit GPU ist nicht der Hauptthread der Engpass (seine Phasen ≈ 1,25 s bei 1,82 s Wandzeit), sondern der MD5-Thread (ohne Ausgabe 1,85 s, mit `--no-md5` 1,55 s; MD5 ist seriell; damals `md-5`, inzwischen das eigene, schnellere MD5) und der feste OpenCL-Start (9-s-Datei 0,25 s gegen 0,08 s nur CPU).

## GPU-Start parallel zum Einlesen; MD5 aus Rohbytes (2026-12-11)

- Feste GPU (`--backend opencl`/`metal`): das Gerät öffnet jetzt der GPU-Thread (`GpuSource::Fixed`), während Leser, MD5 und Hauptthread schon die ersten Batches bearbeiten (die warten im Kanal); scheitert das Öffnen, meldet der Thread den Grund, und der Hauptthread gibt genau diese Meldung aus (z. B. „OpenCL device 9 not found“, Code 1, keine Temp-Datei; auch Metal geprüft). Bytes gleich. Gewinn klein: 9-s-Datei 0,259 → 0,246 s, 100-min-Datei im Rauschen (`-8 --fast`, `-8`, `-5` nach `nul`), weil bei `--fast` der MD5-Thread ohnehin von Anfang bis Ende läuft und OpenCL einen Teil seiner festen Kosten beim Prozessende (Treiber entladen) zahlt.
- MD5 aus den Rohbytes der Eingabe (statt der Rückwandlung im Leser-Thread): nicht umgesetzt, weil die MD5-Rechnung selbst die Grenze ist, nicht der Leser; stattdessen ein schnelleres MD5 (nächster Abschnitt).
- Größerer Hebel für viele kurze Dateien: die GPU bei mehreren Eingaben nur einmal öffnen (heute je Datei ~0,17–0,25 s).

## fsync im Hintergrund während des Kodierens (2026-12-11, verworfen)

Idee: ein Thread ruft alle N MB `sync_data` auf einem zweiten Handle der Ausgabedatei auf, damit das abschließende `sync_all` vor dem Umbenennen nur den Rest schreibt (bytegleich). Windows (100-min-Datei, je 5 Läufe abwechselnd, N = 32 MB gegen ohne Zwischen-Flush): `-0` 1,73–1,93 gegen 2,07–2,10 s, `-5` 2,03–2,33 gegen 2,33–2,51 s (≈ 0,3 s schneller), aber `-8` 3,89–4,07 s mit Ausreißern 6,4 und 13,6 s gegen stabil 3,83–4,15 s, `-8 --fast` Ausreißer bis 4,68 s gegen 2,41–2,49 s (`FlushFileBuffers` scheint die laufenden Schreibzugriffe des GPU-Pfads zu blockieren); 128/256/1024 MB ohne klaren Gewinn. CachyOS (i7-3615QM, SSD, 10 min Eingabe): kein Unterschied (`-0` 0,42 s, `-5` 1,55–1,59 s, `-8` 19,0 s mit und ohne). Das fsync am Ende kostet unter Windows bei `-8` etwa 0,45–0,8 s; `--no-fsync` bleibt der Weg, es zu sparen.

## Mehrere Eingaben und `-l` (2026-12-11)

- Beliebig viele Eingaben nacheinander (Kodieren, `-t`, `--benchmark`); ein Fehler wird gemeldet und die nächste Datei folgt, am Ende „N files, M ok, K failed“ und Code 1, falls eine scheiterte. `-o` (außer `nul`), stdin `-` und `--raw` nur mit einer Eingabe. Fehlermeldungen nennen den Pfad genau einmal.
- `-l N` = `--max-lpc-order N` wie bei flac (`-l 0`: nur Fixed-Prädiktoren); FLACCLs Bereich `-l 4,12` bricht mit Hinweis ab (Code 2). Damit ist die frühere Sperre von `-l` (siehe unten) aufgehoben.
- Tempo `flac -8` gegen `flacgpu -8 --fast` (100-min-Datei, bestes von 3, 2026-12-11): `flac -8 -j16` 2,11 s, `-j32` 2,08 s (497 386 320 B); flacgpu OpenCL `--no-fsync` 1,80 s, `auto` 1,85 s, CPU 2,32 s, OpenCL mit fsync 2,37 s (497 232 060 B). flac kennt kein fsync (schreibt und schließt nur), der faire Vergleich ist daher `--no-fsync`.

## `--test` und `--benchmark` (2026-12-11)

- `-t/--test` (wie `flac -t`): dekodiert eine FLAC-Datei ganz (`flac_runtime::check`; der FLAC-Leser prüft Sync, Kopf, CRC-8/16 und Sampleanzahl gegen STREAMINFO), MD5 der PCM auf eigenem Thread gegen STREAMINFO; ohne gespeicherte MD5 „no MD5 stored, frames ok“. Fehler → Code 1 mit Rahmennummer; WAV/Raw → Fehler „needs FLAC input“. Nicht mit `-o`, `--benchmark`, `--verify`, `--copy-tags`.
- `--benchmark`: kodiert wie `-o nul` (nichts geschrieben, kein fsync) und gibt auf stdout eine Zeile mit Stufe, Zeit, Echtzeitfaktor, MB/s Eingabe, Verhältnis, Bytes und Engine aus. Tests: `app/tests/check.rs`.

## Offene Punkte (nächste Schritte)

Keine.

Erledigt und gestrichen (2026-12-11): Mehrere Eingaben, `-l` als LPC-Ordnung, Späher 0 auch für Stufe 9–11, tiefere Teilung und Metal-Überlappung gemessen (siehe oben). Billigerer Späher für Stufe 4–8 (Stufe 0, Stufe 5 `auto` 3,60 → 2,61 s, Stufe 8 4,79 → 4,14 s, siehe „Variable Blockgröße“); Variable Blockgröße schneller (Späher, siehe oben; Stufe 8 `auto` 12,2 → 4,67 s); GPU-Work-Group-Größe (256 bleibt, siehe oben); `--test` und `--benchmark` (siehe oben). Echte, frei lizenzierte Aufnahmen im Korpus: „Wood Metal Sequence“ von Phonosupf (CC0, 8,9 s Perkussion) liegt in `app/tests/data` und läuft im Golden-Korpus mit; die Bach-Aufnahme (Musopen, gemeinfrei) bleibt lokale Messdatei (`local/README.md`). CLI-Kompatibilität mit FLACCL (geprüft 2026-12-11): gleich sind `-0`…`-11`, `-o` (auch `-` und jetzt `nul` bzw. `/dev/null` zum Verwerfen; vorher Abbruch beim Umbenennen und liegengebliebene Temp-Datei), `-p`, `-q`, `--lax`, `--verify`, `--no-md5`, `--no-seektable`, `-b`. Fehlen: die Suchoptionen `-s`, `-r`, `-w`, `-l <Ordnung>`, `--max-precision` (flacgpu stellt sie über die Stufe ein, nur `--max-lpc-order`), `--cpu-threads` (flacgpu: `--threads` = Gesamtzahl), die OpenCL-Interna (`--opencl-type/-platform`, `--group-size`, `--task-size`, `--slow-gpu`, `--fast-gpu`, `--define`; flacgpu: `--backend`, `--gpu-device`); `--ignore-chunk-sizes` ist unnötig (WAV über Pipe mit Größe `0xFFFFFFFF` geht). `-l` war bei flacgpu die Stufe, bei FLACCL und flac ist es die maximale LPC-Ordnung (`-l 8` hieß still Stufe 8); seit 2026-12-11 hat `--level` keine Kurzform mehr, und `-l`, `-l12`, `-l4,12` brechen mit einem Hinweis auf `-0`…`-11`, `--level` und `--max-lpc-order` ab (Code 2; Entscheidung von Selur). Später kann `-l` die LPC-Ordnung werden. FLAC-Eingabe parallel dekodieren (spekulativ über Sync-Codes, 3,6× schneller, siehe „Stream und Ein-/Ausgabe“); Tempo gegen libFLAC und FLACCL bei Stufe 8 (mit `--fast` in der Tempoklasse von `flac -8` bei kleineren Dateien; `-8` bleibt unverändert, `--fast` bleibt Option; Zahlen unter „Messwerte (2026-12-11)“ und beim Absatz zu `--fast`); `auto` bei wenigen Batches (truehd Stufe 11 auf dem M4 Pro war mit `auto` 8,3 s gegen 6,6 s nur CPU; jetzt 4,42 s gegen 7,46 s, movie Stufe 11 9,40 s gegen 18,42 s); NEON auf dem M4 Pro geprüft, SVE nicht geplant (Apple hat kein SVE); MD5 als serieller Boden untersucht (läuft auf eigenem Thread; die damalige Einschätzung „md-5 so schnell wie `md5sum`, ein eigenes MD5 brächte ~10 %“ war zu pessimistisch, siehe „MD5 mit kurzer Abhängigkeitskette“: +32 %).
