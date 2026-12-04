# FLACCL-Quellaudit (Phase 0)

Referenz für die Portierung von FLACCL (C# + OpenCL) nach Rust. Grundlage ist ein Klon von LasmGratel/FLACCL, Commit `4fd3ef19d` (2026-11-24). Zeilenangaben beziehen sich auf diesen Stand. Wo der Code etwas offenlässt, steht es ausdrücklich dabei.

## 1. Dateiinventar

| Datei | Zeilen | Zweck |
| --- | ---: | --- |
| `FLACCLWriter.cs` | 2098 | `AudioEncoder`: Batch-Pipeline, Task-Aufbau, Kernel-Launches (`FLACCLTask`), Host-seitige Subframe-Wahl, Bitstream-Ausgabe, Metadaten, `FlakeEncodeParams` (Level-Presets) |
| `flac.cl` | 2293 | Alle OpenCL-Kernel; GPU- und `FLACCL_CPU`-Varianten; `DO_RICE`-Kernel (nie kompiliert) |
| `FlacReader.cs` | 421 | Vollständiger FLAC-Decoder für Re-Encoding (CRC-8/16- und MD5-Prüfung) |
| `OpenCl.cs` | 355 | Dünner P/Invoke-Wrapper: Geräte-Enumeration, Kontext, Queue, Buffer, Kernel, NDRange |
| `Program.cs` | 246 | CLI-Parser, Geräteauswahl, Ein-/Ausgabe (Temp-Datei, stdin/stdout) |
| `BitWriter.cs` | 243 | MSB-first-Bitwriter mit 64-Bit-Puffer, laufender CRC-16, UTF-8-Framenummer, Rice-Blockschreiber |
| `FlacPrimitives.cs` | 210 | Konstanten/Tabellen, Enums, `FlacFrame`/`FlacSubframeInfo`, CRC-8/CRC-16-Tabellen, Fensterfunktionen, Host-LPC-Residual |
| `WaveReader.cs` | 151 | RIFF/RF64-WAVE-Parser, `IPcmReader`-Interface |
| `EncoderSettings.cs` | 45 | `PcmFormat`, `EncoderSettings` (Level-abhängige Ordnungen, Validierung) |
| `README.md` | 143 | Benutzerdoku |
| `FLACCL.csproj` / `.slnx` | 21 / 3 | .NET 10, C# 14, NativeAOT, `flac.cl` als eingebettete Ressource |
| `.github/workflows/release.yml` | – | Release-Build für win/linux/osx (x64, arm64) bei Tag-Push |
| `LICENSE` | 501 | LGPL-2.1 |

## 2. Encoder-Einstellungen und Kompressionsstufen

### 2.1 `EncoderSettings` (EncoderSettings.cs)

| Feld | Default | Bedeutung |
| --- | --- | --- |
| `AllowNonSubset` | false | `--lax` (12) |
| `DoMD5` | true | MD5 in STREAMINFO (13); wirkt nur bei seekbarer Ausgabe (FLACCLWriter.cs:1480) |
| `DoSeekTable` | true | Seektable (14); nur bei seekbarer Ausgabe und bekannter Länge > 0 (FLACCLWriter.cs:1462) |
| `GpuPartitions` | true | Residual + Rice auf dem Gerät; `--cpu-rice` setzt false (15) |
| `Padding` | 4096 | PADDING-Block in Byte (16) |
| `BlockSize` | 0 | 0 = automatisch (17) |
| `MinFixedOrder` | L0: 3, L8: 0, sonst 2 | (18) |
| `MaxFixedOrder` | L8: 4, sonst 2 | (19); bei L0 ist min > max, also keine Fixed-Kandidaten |
| `MaxLPCOrder` | L0–1: 7, L2–5: 8, L6–8: 12, L9–11: 32 | (20) |
| `Min/MaxPartitionOrder` | 0 / 8 | für alle Stufen (21–22) |

`Validate()` (24–44): nur 16/24 bit, 1–8 Kanäle, Rate 1…1048575; Level 0–11; Level > 8 bei ≤ 48 kHz nur mit `--lax`; Rate > 655350 nur mit `--lax`; explizite Blockgröße 256…16384, > 4608 bei ≤ 48 kHz nur mit `--lax`; Padding ≤ 0xFFFFFF; GPU braucht `MaxWorkGroupSize ≥ 128`.

### 2.2 `FlakeEncodeParams.flake_set_defaults` (FLACCLWriter.cs:1528–1606)

Grundwerte (1532–1540): `window_function = Flattop|Tukey`, `do_midside = true`, `block_time_ms = 100`, `lpc_min/max_precision_search = 0`, `orders_per_channel = 32`, `do_wasted = true`, `do_constant = true`. Die Stufen überschreiben einzelne Werte (1543–1604). Die Kommentare dort („level 5“, „level 7“) stimmen nicht mit dem Code überein.

### 2.3 Preset-Tabelle (effektive Werte)

„Tasks/Kanal“ = `nResidualTasksPerChannel` = Fenster × min(32, orders_per_window) + Constant + Anzahl Fixed (FLACCLWriter.cs:747). „Schätz-Tasks“ = `nEstimateTasksPerChannel` für die Stereo-Entscheidung (751).

| Level | MaxLPC | Fixed-Ordnungen | Fenster | orders/window | orders/channel | Mid/Side | Constant | Wasted | Tasks/Kanal | Schätz-Tasks |
| ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| 0 | 7 | keine | Bartlett | 1 | (32) | nein | nein | nein | 1 | – |
| 1 | 7 | 2 | Bartlett | 1 | (32) | nein | nein | nein | 2 | – |
| 2 | 8 | 2 | Bartlett | 1 | (32) | nein | nein | ja | 2 | – |
| 3 | 8 | 2 | Flattop + Tukey(0.5) | 1 | 1 | ja | nein | ja | 3 | 1 |
| 4 | 8 | 2 | Flattop + Tukey(0.5) | 2 | 2 | ja | nein | ja | 5 | 2 |
| 5 | 8 | 2 | Flattop + Tukey(0.5) | 4 | 4 | ja | nein | ja | 9 | 4 |
| 6 | 12 | 2 | Flattop + Tukey(0.5) | 2 | 2 | ja | nein | ja | 5 | 2 |
| 7 | 12 | 2 | Flattop + Tukey(0.5) | 4 | 4 | ja | nein | ja | 9 | 4 |
| 8 | 12 | 0–4 | Flattop + Tukey(0.5) | 8 | 8 | ja | ja | ja | 22 | 8 |
| 9 | 32 | 2 | Flattop + Tukey(0.5) | 4 | 4 | ja | ja | ja | 10 | 4 |
| 10 | 32 | 2 | Flattop + Tukey(0.5) | 7 | 32 | ja | ja | ja | 16 | 16 |
| 11 | 32 | 2 | Flattop + Tukey(0.5) | 11 | 32 | ja | ja | ja | 24 | 24 |

Für alle Stufen gilt:

- Blockgröße automatisch: `select_blocksize(rate, 100 ms)` (1280–1291). Ziel = rate·100/1000; gewählt wird die größte Größe aus {256, 512, …, 16384} ≤ Ziel, sonst 192. Ergebnis: 44,1/48 kHz → 4096, 88,2/96 kHz → 8192, 176,4/192 kHz → 16384, 8 kHz → 512.
- Partitionsordnung 0…8.
- Präzisionssuche: `lpc_min/max_precision_search` sind bei allen Stufen 0, damit gibt es je LPC-Ordnung genau eine Quantisierung. Der Mechanismus ist vorhanden, aber ungenutzt.
- Feste Blockgröße. Variable Blockgröße existiert nicht.
- Keine Stufe ist „fixed-only“. Level 0 hat keine Fixed-Kandidaten, nur LPC.
- Es gibt höchstens zwei Fenster (`MAX_LPC_WINDOWS = 2`, 34). Sie werden in der Reihenfolge Welch, Flattop, Tukey, Hann, Bartlett belegt (732–738). Welch und Hann nutzt keine Stufe.
- Levels 4/6 und 5/7 unterscheiden sich nur in `MaxLPCOrder` (8 bzw. 12).

### 2.4 CLI (Program.cs)

| Option | Default | Semantik |
| --- | --- | --- |
| `-o`, `--output PATH` | `<input>.flac` | Pflicht bei FLAC-Eingabe oder stdin (234–236); `-` = stdout |
| `-0` … `-11`, `--level N` | 8 | Kompressionsstufe (207, 218–220) |
| `--device N` | erste GPU mit ≥ 128 Work-Items | Index aus `--list-devices`; nur GPU- oder CPU-Geräte (84–99) |
| `-b`, `--blocksize N` | 0 (auto) | 256…16384 (209) |
| `-p`, `--padding N` | 4096 | 0…0xFFFFFF (210) |
| `--lax` | aus | Nicht-Subset erlauben |
| `--cpu-rice` | aus | Residual und Rice auf dem Host (212) |
| `--no-md5`, `--no-seektable` | aus | |
| `-f`, `--force` | aus | Ziel überschreiben |
| `-q`, `--quiet` | aus | Statusausgabe auf stderr unterdrücken |
| `-h`, `--help`, `-?`, `--version`, `--list-devices` | | nur als einziges Argument (36–47) |
| `--` | | danach nur Positionsargumente |

Exitcodes: 2 bei `ArgumentException` (57), 1 bei I/O-, OpenCL- oder Datenfehlern (63). Die Eingabe wird an der Signatur erkannt: `fLaC` → `FlacReader`, sonst `WaveReader` (170). Dateiausgabe geht in `.flaccl-<guid>.tmp` und wird danach per `File.Move` umbenannt (141–150). Der Lesepuffer fasst 16384 Samples (182).

## 3. Encoding-Pipeline (FLACCLWriter.cs)

### 3.1 Initialisierung (`Initialize`, 108–150)

- `groupSize` (= `GROUP_SIZE`): CPU-Gerät 1; GPU 128 bzw. 256 bei Blockgröße > 8192 (114).
- `gpuPartitions` = Setting **und** Gerät hat `cl_khr_local_int32_extended_atomics` (117). Fehlt die Extension, fällt das Programm still auf den Host-Rice-Pfad zurück.
- `channelCount` (intern `channelsCount`) = 4 bei Stereo mit Mid/Side, sonst `channels` (118).
- **Frames pro Batch**: `framesPerTask = clamp(ComputeUnits · (8 / channels), 1, min(Frames der Eingabe, 256))`. Bei unbekannter Länge zählt die Eingabe als 256 Frames (119–121).
- Präprozessor-Präfix vor `flac.cl` (123–140): `MAX_ORDER`, `GROUP_SIZE`, `GROUP_SIZE_LOG`, `BITS_PER_SAMPLE`, `MAX_BLOCKSIZE` (nächste Zweierpotenz), `MAX_CHANNELS` (echte Kanalzahl), `VENDOR_ID`, optional `FLACCL_CPU`, `DO_PARTITIONS`, `HAVE_cl_khr_fp64`/`HAVE_cl_amd_fp64` samt Pragma. Build-Option `-cl-std=CL1.2` (OpenCl.cs:148).
- Header schreiben (`flake_encode_init`), dann zwei `FLACCLTask` mit je eigener In-Order-Queue (148–149).

### 3.2 Batch-Ablauf

```
Write(pcm)                       Host, 1 Thread
 ├─ MD5.AppendData(pcm)
 ├─ PCM roh in task1.clSamplesBytesPtr (gemappter Pinned-Buffer) kopieren
 └─ bei vollem Batch: do_output_frames(framesPerTask)
      ├─ send_to_GPU(task1)       EnqueueWriteBuffer(clSamplesBytes), nicht blockierend
      ├─ run_GPU_task(task1)      ggf. initializeSubframeTasks; EnqueueKernels(); Flush
      ├─ Drain(task2)             Finish(task2.queue) → process_result → write_result
      └─ Rest-Samples nach task2 kopieren, task1 und task2 tauschen
Complete()
 ├─ volle Frames ausgeben, dann Restframe mit m_blockSize = Rest
 ├─ Drain(task2)
 └─ seekbar: Gesamtsamples (bei unbekannter Länge), MD5 und Seektable nachtragen
```

Belege: `Write` 152–174, `do_output_frames` 176–190, `Drain` 192–200, `Complete` 202–243. Doppelpufferung: Die GPU rechnet Batch N, während der Host Batch N−1 in den Bitstream schreibt. Synchronisationspunkt ist nur `clFinish` in `Drain`. Es gibt genau ein Gerät, keinen Host-Multithreading-Pfad und keine Events.

### 3.3 Task-Aufbau (`initializeSubframeTasks`, 725–869)

Läuft beim ersten Batch und nach jeder Änderung der Blockgröße (`send_to_GPU` setzt dann `nResidualTasks = 0`, 1213–1214).

1. Fenster auf dem Host berechnen (float, je Fenster `frameSize` Werte) und hochladen (742). Das passiert nur bei `frameSize > 4`.
2. Je (Frame, Kanal) entsteht ein Block aus `nResidualTasksPerChannel` `FLACCLSubframeTask`s in dieser Reihenfolge: je Fenster `nTasksPerWindow` LPC-Tasks, dann optional ein Constant-Task (als Ordnung-1-Prädiktor mit `coefs[0] = 1`, 793–809), dann Fixed-Tasks mit fest eingetragenen Koeffizienten (811–849). `obits` = bps, für Kanal 3 (Side) bps+1. `coding_method` = 1 bei bps > 16.
3. `selectedTasks`: die ersten `nEstimateTasksPerChannel` Tasks je Kanal. Bei mehreren Fenstern werden sie verschränkt: j → Fenster j mod W, Rang j div W (760–771).
4. Upload von `clResidualTasks` und `clSelectedTasks` (866–867). Danach verändern die Kernel die Tasks auf dem Gerät von Batch zu Batch (wbits, coefs, size, residualOffs). Der Host lädt sie nicht neu hoch.

### 3.4 Kernel-Folge je Batch (`FLACCLTask.EnqueueKernels`, 1818–2095)

Kernel laufen nur bei `frameSize > MaxLPCOrder` (1232). Sonst wird alles Verbatim. Geometrie als (local, groups) gemäß OpenCl.cs:89–103; local 0 heißt, das Work-Item-Format bestimmt die Implementierung.

| # | Kernel | local × groups | Bedingung |
| ---: | --- | --- | --- |
| 0 | `max_porder = min(8, tz(bs), log2(bs/MaxLPC))`, so lange verringern, bis `bs >> max_porder ≥ 16` (1823–1825) | Host | |
| 1 | `clStereoDecorr` (4 Kanäle) bzw. `clChannelDecorr2` | 0 × ⌈n/4⌉ (16 bit, int4) bzw. 0 × n (24 bit) | Stereo |
| 1' | `clChannelDecorrX` | 0 × n | sonst |
| 2 | `clFindWastedBits` | G × (Frames·chCount) | `do_wasted` |
| 3 | `clComputeAutocor` | (G,1) × (Frames·chCount, Fenster) | |
| 4 | `clComputeLPC` | (min(G,32),1) × (Fenster, Frames·chCount) | |
| 5 | `clQuantizeLPC` | (min(G,32),1) × (Fenster, Frames·chCount) | |
| 6a | `clEstimateResidual` über `selectedTasks` | G × (Schätz-Tasks·4·Frames) | Mid/Side |
| 6b | `clSelectStereoTasks` | 0 × Frames | Mid/Side |
| 6c | `clEstimateResidual` über `selectedTasksSecondEstimate` | G × ((Tasks − Schätz-Tasks)·2·Frames) | Mid/Side, falls > 0 |
| 6d | `clChooseBestMethod` über `selectedTasksBestMethod` | 0 × (2·Frames) | Mid/Side |
| 6' | `clEstimateResidual` + `clChooseBestMethod` über alle Tasks | G × (Tasks·ch·Frames); 0 × (ch·Frames) | sonst |
| 7 | `clEncodeResidual` | G × (ch·Frames) | GPU-Partitionen |
| 8 | `clCalcPartition16` / `clCalcPartition32` / `clCalcPartition` | G × (ch·Frames) bzw. (G,1) × (1+(2^P−1)/(G/16), ch·Frames) | GPU-Partitionen, kein CPU-Gerät; Wahl nach `bs >> P` = 16 / 32 / sonst |
| 9 | `clSumPartition` | (128,1) × (maxK+1, ch·Frames); CPU-Gerät (1,1) × (1, ch·Frames) | GPU-Partitionen, P > 0 |
| 10 | `clFindRiceParameter` | G × (ch·Frames) | GPU-Partitionen |
| 11 | `clFindPartitionOrder` | G × (ch·Frames) | GPU-Partitionen |
| 12 | Read `clBestRiceParams`, `clResidual` | nicht blockierend | GPU-Partitionen |
| 13 | Read `clBestResidualTasks` | nicht blockierend | immer |

### 3.5 Host-Seite je Frame (`process_result` 1237–1270 → `encode_frame` 1180–1207 → `encode_residual` 871–992)

1. **Stereo-Modus** aus `BestResidualTasks[2f].channel` / `[2f+1].channel`: (0,1) LR, (0,3) Left/Side, (3,1) Right/Side, (2,3) Mid/Side. Danach werden die Subframe-Objekte getauscht (875–889).
2. Je Kanal startet der Subframe als Verbatim. Ist die Gerätegröße kleiner und der Typ nicht Verbatim, übernimmt der Host Typ, Ordnung, cbits, shift, wbits, porder und coding_method. Die Koeffizienten werden dabei umgedreht (918), denn auf dem Gerät steht der älteste Koeffizient vorn, im Bitstream der jüngste.
3. **GPU-Partitionspfad**: Der Host kopiert die Rice-Parameter, rechnet `measure_subframe` nach und wirft eine Exception, falls das nicht exakt die Gerätegröße ergibt (921–932). Entpackt werden nur min(bs, MaxLPC) Samples für Warm-up und Constant, bei Verbatim alle (893, 935–942).
4. **`--cpu-rice`-Pfad**: Der Host entpackt alle Samples (`unpack_samples_16/24` mit Stereo-Transform und `>> wbits`, 999–1178) und rechnet Fixed-Residual (`encode_residual_fixed`, 251–302) bzw. LPC-Residual (`Lpc.EncodeResidual`, int64, Overflow → Verbatim) sowie `calc_rice_params`. Ist das Ergebnis größer als `obits·bs`, wird Verbatim gewählt (982–990).
5. Schreiben: Frame-Header, Subframes, CRC-16 (1196–1203). Frame ≥ `max_frame_size` → Exception.
6. Seekpunkte füllen (1252–1262). Dann `write_result` → `Stream.Write` (1272–1278).

### 3.6 Buffer (je `FLACCLTask`, 1718–1797)

`F` = framesPerTask, `CS` = `MAX_CHANNELSIZE` = F · ((bs+3) & ~3), `C` = channels, `C'` = channelsCount (4 bei M/S), `T` = 192 Byte (`FLACCLSubframeTask`: 16 int + 32 int coefs, 1610–1630 bzw. flac.cl:79–103).

| Buffer | Größe | Layout | Richtung |
| --- | --- | --- | --- |
| `clSamplesBytes` (+Pinned) | BlockAlign · CS | interleaved LE-PCM wie gelesen | H→D je Batch |
| `clSamples` | 4 · CS · C' | int32, `[ch·channelSize + frame·bs + i]`; bei M/S die Kanäle L, R, M = (L+R)>>1, S = L−R | nur Gerät |
| `clWindowFunctions` (+P) | 4 · CS · 2 | float `[w·bs + i]` | H→D bei Init |
| `clResidualTasks` (+P) | T · 32 · C' · F | `[(frame·C' + ch)·Tasks + t]` | H→D bei Init |
| `clSelectedTasks` (+P), `…SecondEstimate`, `…BestMethod` | 4 · 32 · C' · F | Task-Indizes | H→D bei Init / nur Gerät |
| `clAutocorOutput` | 4 · (MAX_ORDER+1) · 2 · C' · F | `[(chf·W + w)·(MAX_ORDER+1) + lag]` | Gerät |
| `clLPCData` | autocorLen · 32 | je (w, chf): (MAX_ORDER+1) Zeilen à 32 float; Zeile o = Koeffizienten der Ordnung o+1, Zeile MAX_ORDER = Fehler | Gerät |
| `clBestResidualTasks` (+P) | T · C · F | `[frame·C + ch]` | D→H je Batch |
| `clResidual` (+P) | 4 · CS · C | int32, Ausgabekanal 0…C−1 | D→H (GPU-Partitionen) |
| `clPartitions` | 4 · ((maxK+1)·2 ≪ 8) · C · F | GPU: `[task][k][2^(P+1)]`, Ebenen gepackt (fein zuerst); CPU-Gerät: ulong `[task][2^(P+1)]` | Gerät |
| `clRiceParams` | 4 · (4 ≪ 8) · C · F | `[task][k je Partition (2≪P) | Länge (2≪P)]` | Gerät |
| `clBestRiceParams` (+P) | 4 · 256 · C · F | `[task·2^P + p]` | D→H |

Pinned-Buffer entstehen mit `ALLOC_HOST_PTR` und bleiben dauerhaft gemappt (`MapStagingBuffer`, OpenCl.cs:70–79). Kopiert wird per `clEnqueueWrite/ReadBuffer` zwischen Pinned-Mapping und Device-Buffer.

## 4. OpenCL-Kernel (flac.cl)

Allgemeines:

- Vendor (24–42): `AMD` wird nur für alte ATI/AMD-Chipnamen (Evergreen bis GCN1) definiert. Moderne AMD-GPUs laufen also über den Nicht-AMD-Pfad. `WARP_SIZE` ist 16 bei `VENDOR_ID == 0x8086` (Intel), sonst 32; bei `FLACCL_CPU` bleibt es undefiniert.
- Double (44–61): Mit fp64 ist `double` echt, sonst `#define double float`. `fastdouble` ist immer `float`, weil `FAST_DOUBLE` auskommentiert ist.
- `MAX_RICE_PARAM` 14 / `RICE_PARAM_BITS` 4 bei bps ≤ 16, sonst 30 / 5 (63–69).
- Tasks werden in Local Memory geladen, indem die ersten 16 (Daten) bzw. 48 (mit coefs) Threads je ein int kopieren. `GROUP_SIZE ≥ 48` ist damit implizit vorausgesetzt.

| Kernel (GPU / CPU-Variante) | Stufe | Ein → Aus | Geometrie | Arithmetik und Besonderheiten |
| --- | --- | --- | --- | --- |
| `clStereoDecorr` 132–146 / 174–188 | Kanalaufbereitung | Bytes → `samples` L,R,M,S | 1 Item je Sample (24 bit) bzw. je 4 Samples (16 bit, `int4`, setzt Little-Endian-Gerät voraus) | M = (L+R)>>1, S = L−R, int32 |
| `clChannelDecorr2` 148–158 / 190–200 | dito | → L,R | dito | |
| `clChannelDecorrX` 160–172 / 202–214 | dito | → MAX_CHANNELS Kanäle | 1 Item je Sample | |
| `clFindWastedBits` 257–304 / 231–255 | Wasted Bits | samples → `wbits`, `abits` in allen Tasks des Kanals | G je (Frame,Kanal), OR-Reduktion mit Barrieren | w = max(0, ffs(OR s) − 1); abits = 32 − clz(OR (s ^ s>>31)) − w |
| `clComputeAutocor` 382–450 / 314–378 | Autokorrelation | samples·Fenster → `autoc[0..MAX_ORDER]` | (G) je (chf, Fenster) | Produkte in float4; je Thread Summe in `double`; Gruppenreduktion und Ausgabe in **float**. Lags je Thread: `THREADS_FOR_ORDERS` = 8/16/32/64. CPU: Blöcke à 512, float4 → double4 |
| `clComputeLPC` 513–597 / 454–511 | LPC | autoc → Koeffizienten aller Ordnungen + Fehler | reqd 32 je (Fenster, chf) | Schur + Levinson-Durbin in `double` (bzw. float); Fehler als float |
| `clQuantizeLPC` 690–832 / 601–688 | Ordnungswahl, Quantisierung | lpcs → `coefs`, `shift`, `cbits`, `residualOrder` der LPC-Tasks | reqd 32 | Akaike-Kriterium, Bitonic-Sort mit 64 Einträgen, `atomic_or` auf Local Memory; siehe Abschnitt 5.4 |
| `clEstimateResidual` 987–1189 / 838–985 | Größenschätzung | samples, Task → `size` | G je ausgewähltem Task | float-Prädiktion; siehe Abschnitt 5.6. Nicht-AMD: warp-synchrone Reduktion ohne Barrieren (1078–1092) |
| `clSelectStereoTasks` 1192–1254 | Stereo-Entscheidung | Größen von 4 Kanälen → Modus, Listen für Zweitschätzung und Endauswahl, `residualOffs` | 1 Item je Frame | int |
| `clChooseBestMethod` 1256–1274 | Endauswahl | Tasks → `BestResidualTasks` | 1 Item je (Frame, Ausgabekanal) | kleinste `size`; bei Gleichstand gewinnt der frühere Task |
| `clEncodeResidual` 1349–1435 / 1286–1347 | Residual | samples, Best-Task → `residual` | G je Best-Task | 16 bit: int32-MAC (cbits-Grenze, Abschnitt 5.4); 24 bit: 64 bit via `upsample(mul_hi, lo)`, `convert_int_sat`. CPU-Variante summiert zusätzlich direkt die Partitionen (ulong) |
| `clCalcPartition` 1438–1494 | Rice exakt | residual → Σ(u>>k) + Länge je (k, Partition) | G je (Partitionsgruppe, Task) | `atomic_add` auf Local Memory; Kappung `min(lim, t>>k)` und `min(0x7fffff, Summe)` |
| `clCalcPartition16` / `32` 1496–1626 | dito, psize 16 / 32 | dito | G je Task | Kappung 0x07ffffff bzw. 0x03ffffff je Sample, Summe 0x7fffff |
| `clSumPartition` 1654–1685 / 1629–1652 | gröbere Ebenen | Summen der Zweierpaare | reqd 128 je (k, Task) | Bei P = 1 ist `1 << (P−2)` ein negativer Shift; der Code verlässt sich darauf, dass OpenCL Shift-Weiten maskiert (1674) |
| `clFindRiceParameter` 1739–1766 / 1688–1737 | k je Partition | Längen → bestes k + Länge | G je Task | GPU: **exakt** (Minimum über k = 0…MAX); CPU-Gerät: Schätzung k = ⌊log2(Σu / n)⌋ |
| `clFindPartitionOrder` 1838–1899 / 1769–1836 | Partitionsordnung, Endgröße | → `porder`, `headerLen`, `size`, ggf. Typ Verbatim; beste k | G je Task | exaktes Minimum über die Ordnungen 0…P; bei Gleichstand gewinnt die kleinere Ordnung |
| `clCalcOutputOffsets`, `clRiceEncoding` 1902–2291 | GPU-Bitstream | – | – | **toter Code**: `DO_RICE` wird nie definiert |
| `clWindow*` 105–129 | – | – | – | **toter Code** (`#if 0`) |

## 5. Algorithmen im Detail

### 5.1 Fensterfunktionen (Host, FlacPrimitives.cs:154–194, float-Ausgabe aus double)

| Name | Formel (L = Länge, i = 0…L−1) |
| --- | --- |
| Welch | 1 − x², x = 2i/(L−1) − 1 |
| „Bartlett“ | **Welch²**, also kein Dreieck (163–168) |
| Flattop | 1 − 1,93·cos a + 1,29·cos 2a − 0,388·cos 3a + 0,0322·cos 4a, a = 2πi/(L−1) |
| Tukey(p) | taper = ⌊p·L/2⌋ (int); d = min(i, L−i−1) + 1; d < taper ? 0,5 − 0,5·cos(π·d/taper) : 1. Verwendet wird p = 0,5 |
| Hann | 0,5 − 0,5·cos(2πi/(L−1)) |

### 5.2 Autokorrelation

R[lag] = Σₙ w[n]s[n] · w[n−lag]s[n−lag], lag 0…MAX_ORDER, über den ganzen Block mit Nullen vor dem Blockanfang. GPU: Die Samples werden als `int → float` mit dem float-Fenster multipliziert. Die Summation pro Thread läuft in double, die Gruppenreduktion in float. Das Ergebnis ist geräteabhängig, weil Reihenfolge und FMA variieren.

### 5.3 Levinson-Durbin (GPU 548–588)

```
err = R[0]; gen0[i] = gen1[i] = R[i+1]; ldr = 0
für order = 0…MAX_ORDER−1:
  reff = −gen1[0] / err;  err *= (1 − reff²)
  gen1[j] = gen1[j+1] + reff·gen0[j];  gen0[j] += gen1[j+1]·reff   (j < MAX_ORDER−1−order)
  error[order] = err
  ldr[order−1−j] += reff·ldr[j] (j < order);  ldr[order] += reff
  lpc[order][j] = −ldr[order−j]   (j ≤ order)   → Koeffizient j gehört zu s[n−(order+1)+j]
```

Bei R[0] = 0 entstehen NaN-Koeffizienten; eine Schutzabfrage fehlt. Abschnitt 8 beschreibt die Folgen.

### 5.4 Ordnungswahl und Quantisierung (GPU 716–831)

- Kriterium je Ordnung o (0-basiert): `E(o) = bs·ln(error[o]) + o·4,12·ln(bs)` (float). Die CPU-Variante nimmt `ln(1 + error)` (622). Unbenutzte Plätze bekommen `bs·64 + idx`. Bitonic-Sort aufsteigend; die ersten `nTasksPerWindow` Ordnungen werden je eine Task (`i >> precisions`; mit precisions = 0 also Rang i).
- `maxcoef` = OR über |round_rte(lpc·2¹⁵)| (Vorzeichen entfernt per `c ^ (c>>31)`).
- `cbits = min(51 − 2·clz(bs), abits) − minprecision + (i mod 2^precisions)`. Bei bps ≤ 16 zusätzlich `cbits ≤ clz(order) + 1 − obits`, damit die int32-MAC nicht überläuft (797–807). Danach `clamp(cbits, 3, 15)`. Beispiele für 51 − 2·clz(bs): 4096/4608 → 13, 2048 → 11, 1024 → 9, 8192 → 15, 16384 → 17 → 15.
- `shift = clamp(clz(maxcoef) − 18 + cbits, 0, 15)`. Es gibt nie einen negativen Shift.
- `coef = clamp(round_rte(lpc·2^shift), −(2^(cbits−1)−1), 2^(cbits−1)−1)`. Rundung: **round-half-even**, ohne Fehlerrückführung. Bei Überschreitung wird hart gekappt, nicht neu skaliert.
- Gespeichert wird `cbits` als Grenze, nicht als tatsächlich nötige Bitzahl. Die CPU-Variante rechnet die tatsächliche Bitzahl nach (682). Ihre cbits-Formel lautet `max(3, min(15 bzw. 13 − minprec + … − (bs≤2304) − (bs≤1152) − (bs≤576), abits [, clz(order)+1−obits]))` (663–665). **GPU- und CPU-Gerät liefern deshalb unterschiedliche Bitströme.**

### 5.5 Fixed-Prädiktor und Constant

Fixed-Kandidaten sind normale Tasks mit festen Koeffizienten (Ordnung 1: [1]; 2: [−1, 2]; 3: [1, −3, 3]; 4: [−1, 4, −6, 4], ältester Koeffizient zuerst) und shift 0. Ihre Größe wird wie bei LPC geschätzt; einen eigenen Fixed-Auswahlalgorithmus gibt es nicht. Constant ist ebenfalls eine Ordnung-1-Differenz. Ist die Residualsumme der Schätzung 0, gilt der Block als konstant, Größe `obits`, sonst `obits·bs` (1185). Das ist exakt, weil s[i] − s[i−1] in float für |s| ≤ 2²⁴ exakt 0 ergibt.

### 5.6 Residual-Schätzung (`clEstimateResidual`, GPU)

- Prädiktion in float: `fcoef = −coef / 2^shift`, Daten `(s >> wbits)` als float, Residual = `convert_int_sat_rte(s + Σ fcoef·s)`. Das rundet zur nächsten Zahl, das echte Residual verwendet dagegen `floor(Σ/2^shift)`.
- Zigzag u, je Sample auf 0x7ffffff gekappt, Summen je 32 Samples, je zwei zu einer 64er-Partition `pl` zusammengefasst. Dann `k = clamp(⌊log2 pl⌋ − 6, 0, MAX_RICE_PARAM)` und `bits = 64k + (pl >> k)`. Der Header wird jedoch so gezählt, als gäbe es nur **eine** Partition: Fixed `ro·obits + 6 + RICE_PARAM_BITS + Σ + (bs − ro)`; LPC zusätzlich `+ 4 + 5 + ro·cbits`. Ergebnis ist `min(obits·bs, …)` mit obits = obits − wbits (1178–1187).
- Die CPU-Variante (838–985) arbeitet anders: |Residual| in float, Partitionen à 64, `res = round(2·Σ|r|)`.

### 5.7 Stereo-Entscheidung (geschätzt)

`clSelectStereoTasks` (1192–1254): Je Kanal L, R, M, S wird die kleinste Schätzgröße über die ersten `nEstimateTasksPerChannel` Tasks (verschränkte Reihenfolge, Abschnitt 3.3) genommen. Paarkosten: MS = M+S, RS = S+R, LS = L+S, LR = L+R. Ausgewertet wird in der Reihenfolge MS → RS → LS → LR, eine spätere Variante ersetzt die bisherige nur bei echt kleinerer Größe. Bei Gleichstand gewinnt also Mid/Side. Die Entscheidung beruht **nur auf Schätzungen**, bei Level 3 sogar nur auf dem jeweils besten LPC-Kandidaten von Fenster 0. Anschließend werden für die zwei gewählten Kanäle alle übrigen Tasks nachgeschätzt (`tasksToSecondEstimate = Tasks − Schätz-Tasks`). Die Bedingung in 1250 ist deshalb immer wahr, der `best_wind`-Zweig ist wirkungslos. `residualOffs` der gewählten Kanal-Tasks wird auf Ausgabekanal 0/1 umgebogen.

### 5.8 Endauswahl des Subframes

1. Gerät: `clChooseBestMethod` nimmt die kleinste **Schätzgröße** über alle Tasks des Ausgabekanals. Diese Entscheidung ist endgültig, eine zweite exakt gerechnete Alternative gibt es nicht.
2. GPU-Partitionspfad: Für den gewählten Task werden Residual und Rice exakt berechnet. Ist `size ≥ obits·bs`, wird Verbatim gewählt (1887–1891).
3. Host: Gerätegröße < `obits·bs` (ohne wbits) und Typ ≠ Verbatim → Typ übernehmen, sonst Verbatim (906–907). Im `--cpu-rice`-Pfad entscheidet zusätzlich die exakt gemessene Größe: `> obits·bs` → Verbatim (985). Ein LPC-Overflow führt dort ebenfalls zu Verbatim.
4. Blöcke mit `bs ≤ max(4, MaxLPCOrder)` werden immer Verbatim mit LR-Kanälen geschrieben (901, 875).

Zusammenfassung: **geschätzt** sind Ordnungswahl (Akaike), Stereo-Modus und Prädiktortyp; **exakt** sind Rice-k und Partitionsordnung im GPU-Pfad sowie der Verbatim-Fallback. Im `--cpu-rice`-Pfad sind Rice-k und Partitionsordnung nur Heuristik (siehe 5.9).

### 5.9 Rice-Parameter und Partitionen

| Pfad | k je Partition | Partitionsordnung | Methode |
| --- | --- | --- | --- |
| GPU (`DO_PARTITIONS`, GPU-Gerät) | exakt: argmin_k Σ(u>>k) + n·(k+1), k = 0…MAX; bei Gleichstand kleinstes k | exakt, Ordnung 0…P, P aus 3.4 Schritt 0 (psize ≥ 16, psize ≥ MaxLPC, bs teilbar); bei Gleichstand kleinste Ordnung | bei 24 bit **immer** RICE2 (5-Bit-Parameter), sonst RICE |
| CPU-Gerät (`FLACCL_CPU`) | k = ⌊log2(Σu/n)⌋ (geschätzt) | Ordnung per Schätzung, danach Länge exakt nachgerechnet | wie GPU |
| Host `--cpu-rice` (304–489) | k = ⌊log2(Σu/n)⌋, maxK 14 bzw. 30 | Ordnung pmin…pmax mit pmax = min(8, tz(bs), log2(bs/order)), ohne psize ≥ 16; bei Gleichstand **größte** Ordnung (`<=`, 475) | RICE2 nur, wenn ein k > 14 auftritt |

Escape-Partitionen (Parameter 15 bzw. 31 + 5-Bit-Rohbreite) werden nie erzeugt, k bleibt immer ≤ 14 bzw. ≤ 30. Kappungen auf dem Gerät (0x7fffff je Partition) fallen nur bei Größen an, die ohnehin zu Verbatim führen.

### 5.10 Wasted Bits

Per Kanal und Frame auf dem Gerät (`do_wasted`, ab Level 2), auch für M und S getrennt. Alle Schätz- und Residual-Kernel arbeiten auf `s >> wbits` mit `obits − wbits`. Der Host übernimmt wbits nur für Nicht-Verbatim-Subframes (915–916), Verbatim wird ohne wasted geschrieben. Ein reiner Nullblock ergibt w = 0.

### 5.11 Constant- und Verbatim-Erkennung

Constant: Schätzsumme der Differenzen = 0 (exakt, siehe 5.5), nur ab Level 8. Ein Verbatim-Kandidat existiert nicht als Task. Verbatim entsteht ausschließlich als Fallback (5.8) oder bei kurzen Blöcken.

### 5.12 Variable Blockgröße

Nicht vorhanden. Der Header schreibt immer Blocking-Strategie 0 und die Framenummer. Nur der letzte Frame ist kürzer.

## 6. Bitstream-Ausgabe (alles auf dem Host)

- **Frame-Header** (`output_frame_header`, 499–535): Sync 0x7FFC + Bit 0, Blockgrößencode aus der Tabelle oder 6/7 mit 8/16-Bit-Wert bs−1 (`FlacFrame.InitSize`, FlacPrimitives.cs:46–52), Ratencode aus der Tabelle oder 12/13/14 (1431–1443; bei `--lax` ist 0 = aus STREAMINFO möglich), Kanalcode `channels−1` bzw. 1/8/9/10, bps-Code 4 (16) / 6 (24), UTF-8-Framenummer, CRC-8 (Poly 0x07, Init 0) über den Header.
- **Subframes** (666–701): Padding-Bit, Typcode (0, 1, 8|o, 32|(o−1)), wasted-Flag + unär (k−1 Nullen + 1). Warm-up mit `obits`, LPC: precision−1 (4 bit), shift (5 bit signed), Koeffizienten, Residual (2 bit Methode, 4 bit Ordnung, Parameter 4+Methode bit, Rice über `write_rice_block_signed`).
- **CRC-16** (Poly 0x8005, Init 0) läuft im `BitWriter` über den gesamten Batch-Puffer mit und wird **nicht** je Frame zurückgesetzt (`Reset` nur in 1245). Das funktioniert, weil die CRC über „Daten + eigene CRC“ wieder 0 ergibt. Ein Port sollte die CRC je Frame zurücksetzen.
- **STREAMINFO** (1293–1315): min = max = Blockgröße, min_frame = 0, max_frame = **berechnete obere Schranke** `32 + ⌈bs·Σbits/8⌉` (1457–1460), bei Stereo mit 2·bps+1. Gesamtsamples aus der Eingabe, bei unbekannter Länge 0 und später nachgetragen (224–227, nur seekbar).
- **MD5** über die Roh-PCM-Bytes der Eingabe (16/24 bit LE interleaved, 162). Nur bei seekbarer Ausgabe, an Offset 26 nachgetragen; auf stdout bleibt das Feld 0.
- **SEEKTABLE** (1344–1363, 1462–1473): Abstand = max(bs, rate·10, ⌈N/16384⌉), Anzahl = ⌈N/Abstand⌉. Je Frame wird höchstens ein Punkt gefüllt, mit Framestart, Byte-Offset ab dem ersten Frame und Framegröße in Samples. Die Tabelle wird am Ende neu geschrieben. Platzhalterpunkte gibt es nicht.
- **VORBIS_COMMENT** (1321–1342): Vendor `FLACCL`, optional `WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x…`.
- **PADDING**: `Padding` Byte, letzter Block. Bei Padding 0 ist VORBIS_COMMENT der letzte Block.
- Reihenfolge: `fLaC`, STREAMINFO, SEEKTABLE, VORBIS_COMMENT, PADDING (1381–1413). Die Absolut-Offsets 18/26 setzen voraus, dass die Ausgabe bei Position 0 beginnt.

## 7. Unterstützte Eingabe

- **Bittiefe** 16 oder 24 bit Integer. 8, 20 und 32 bit sowie Float werden abgelehnt (EncoderSettings.cs:26; WaveReader.cs:125). **Kanäle** 1–8. **Rate** 1…1048575 Hz; Raten > 655350 Hz und Raten außerhalb der Header-Codes nur mit `--lax`.
- **WAVE** (WaveReader.cs): RIFF und RF64 (`ds64`). Format-Tag 1 oder `WAVE_FORMAT_EXTENSIBLE` mit PCM-SubFormat, `wValidBitsPerSample == wBitsPerSample` und Kanalmaske mit passender Bitanzahl (113–122). `BlockAlign` muss `channels·bps/8` sein. Die Datengröße muss im RIFF-Container liegen (52), Streaming-WAVs mit Größe 0 oder 0xFFFFFFFF scheitern daher.
- **FLAC** (FlacReader.cs): 16/24 bit; Gesamtlänge 0 wird als unbekannt behandelt (43). Prüft CRC-8, CRC-16 und MD5 (sofern ≠ 0). Die Kanalmaske kommt aus dem Vorbis-Kommentar.
- **stdin** über `-`; die Eingabe muss dann nicht seekbar sein. **stdout** über `-o -`, dann ohne MD5 und Seektable.

## 8. Format-, Arithmetik- und Overflow-Annahmen; mögliche Fehler

### 8.1 Annahmen

- Das Gerät ist Little-Endian, denn der 16-bit-Pfad liest PCM als `int4` (flac.cl:174–200).
- 16-bit-Residual auf dem Gerät in int32. Begründung ist die cbits-Grenze in flac.cl:799–807; `obits` dort ist das Task-`obits` ohne wbits-Abzug, also konservativ.
- 24 bit: 64-bit-MAC, Ergebnis mit `convert_int_sat` auf int32 (1430).
- Host-LPC (`Lpc.EncodeResidual`) in int64, verwirft Residuen ≤ INT_MIN und > INT_MAX (FlacPrimitives.cs:204).
- Der Code setzt OpenCL-Shift-Semantik voraus: Shift-Weite wird maskiert (flac.cl:1674). C# maskiert ebenfalls, z. B. `(1 << 32) == 1` in `writebits_signed` (BitWriter.cs:50–53). Rust panikt bzw. ist hier anders und braucht explizite Behandlung.
- Fließkomma-Ergebnisse (Autokorrelation, LPC, Schätzung) hängen von Gerät und Treiber ab. Die Ausgabe ist gültig, aber **nicht bitgleich zwischen Geräten**. CPU- und GPU-Kernel haben zusätzlich andere Formeln (5.4, 5.6, 5.9).

### 8.2 Befunde

| # | Stelle | Befund | Wirkung |
| ---: | --- | --- | --- |
| 1 | FLACCLWriter.cs:523–529 mit 1437–1438 | Ratencode 13 (Rate in Hz, 16 bit) wird bei Rate < 256 mit **8 bit** geschrieben, weil die Feldbreite an `sr_code1 < 256` hängt statt am Code | Frame-Header defekt bei Raten 1…255 Hz (Validate lässt sie zu). Nicht RFC-9639-konform |
| 2 | flac.cl:1296–1299 (`FLACCL_CPU`, `ENCODE_N`) | Prädiktion auf **unverschobenen** Samples, `>> wbits` erst auf das Residual. Bei wbits > 0 und shift > 0 gilt ⌊2^w·P/2^sh⌋ ≠ 2^w·⌊P/2^sh⌋ | Falsche Residuen, **defekte Ausgabe** auf OpenCL-CPU-Geräten mit GPU-Partitionen, sobald wasted bits und LPC zusammenkommen (z. B. 16-bit-Inhalt in 24-bit-Container). Die Host-Prüfung vergleicht nur Größen und erkennt das nicht |
| 3 | flac.cl:1430, 1280 | 24 bit: `convert_int_sat` kappt still, auch auf INT_MIN | Theoretisch falsches Residual bzw. INT_MIN (RFC verbietet es). Praktisch unwahrscheinlich, weil die Schätzung solche Kandidaten verwirft |
| 4 | FLACCLWriter.cs:1306–1307 | STREAMINFO `max_frame_size` ist eine Schranke, nicht das tatsächliche Maximum. `min_frame_size` = 0 | Formal nicht konform (Feld soll tatsächlich oder 0 sein); harmlos |
| 5 | flac.cl:1078–1092, auch 2177–2187 (tot) | Warp-synchrone Reduktion ohne Barrieren (`volatile`), mit WARP_SIZE = 32 als Annahme | Data Race bei unabhängigem Thread-Scheduling (NVIDIA ab Volta) oder abweichender Warp-Größe. Betrifft nur Schätzungen, also die Kompressionsrate, nicht die Korrektheit |
| 6 | flac.cl:24–30 | `AMD` nur für Altchips | Moderne AMD-GPUs nutzen den Warp-Pfad (Wavefront 64/32, dort unkritisch) |
| 7 | flac.cl:551, 792, 819 | R[0] = 0 → NaN-Koeffizienten → `convert_int_rte(NaN)` ist undefiniert | Nur bei stillen Fenstern („Bartlett“ = Welch² hat Nullen an den Rändern). Bleibt gültig, weil Schätzung und Residual dieselben Ganzzahl-Koeffizienten nutzen |
| 8 | flac.cl:1157 | Paarsumme `psum[2t] + psum[2t+1]` in uint kann überlaufen (2·32·0x7ffffff) | Nur die Schätzung wird zu niedrig. Im `--cpu-rice`-Pfad wäre eine negative `size` denkbar → „internal error“ (903) |
| 9 | FlacPrimitives.cs:163–168 | „Bartlett“ ist Welch² | Benennung; beeinflusst nur die Kompression |
| 10 | FLACCLWriter.cs:1191 | Residual-Zeiger für Kanal 2/3 liegen außerhalb von `clResidual` (der Buffer ist nur für C Kanäle angelegt) | Wird nur überschrieben genutzt (909), latent gefährlich |
| 11 | flac.cl:1250 | Bedingung immer wahr, `best_wind`-Logik tot | – |
| 12 | FLACCLWriter.cs:117 | Fehlt `cl_khr_local_int32_extended_atomics`, wird ohne Meldung der Host-Rice-Pfad genommen | Andere (schlechtere) Ergebnisse ohne Hinweis |
| 13 | FLACCLWriter.cs:475 vs. flac.cl:1873 | Gleichstandsregel der Partitionsordnung unterschiedlich (`<=` gegenüber `<`) | Host- und Gerätepfad sind nicht bitgleich |
| 14 | FlacReader.cs:43 | Gesamtlänge 0 = unbekannt, also auch bei echter Leer-Datei | Randfall |

Das Folgende ist RFC-konform und bewusst so umgesetzt: Kanalcodes 8/9/10, Side-Kanal mit bps+1, wasted unär k−1+1, LPC-Precision ≤ 15 (Code 0b1111 wird nie geschrieben), shift 0…15, Partitionsordnung ≤ 8, Subset-Grenzen (Blockgröße ≤ 4608 und LPC ≤ 12 bei ≤ 48 kHz). Die erste Partition hat `psize − order ≥ 0` Residuen.

## 9. Migrationskarte

| Original | Ziel (Crate/Modul) | Hinweis |
| --- | --- | --- |
| `FlakeConstants`, Enums, `FlacFrame`, `FlacSubframeInfo`, `RiceContext` (FlacPrimitives.cs:7–87) | `flac-core/format/` | Tabellen, `ChannelMode`, `SubframeType`, Blockgrößen-/Ratencodes (Befund 1 beheben) |
| `Crc8`, `Crc16` (FlacPrimitives.cs:106–150) | `flac-core/bitstream/` | CRC je Frame zurücksetzen |
| `BitWriter` (BitWriter.cs) | `flac-core/bitstream/` | `write_utf8`, `write_rice_block_signed`, `writebits_signed` ohne Shift-Maskierungsfalle |
| `output_frame_header`, `output_subframes`, `output_residual`, `output_frame_footer` (499–709) | `flac-core/bitstream/` | |
| `write_streaminfo`, `write_vorbis_comment`, `write_seekpoints`, `write_padding`, `write_headers`, `flake_encode_init` (1293–1484) | `flac-core/format/` | max_frame_size tatsächlich messen oder 0 |
| `Lpc.window_*` (FlacPrimitives.cs:154–194) | `flac-core/encoding/lpc.rs` | Fenster bitgleich in f32 aus f64 |
| `clComputeAutocor`, `clComputeLPC`, `clQuantizeLPC` | `flac-core/encoding/lpc.rs` (Referenz) + `flac-gpu/kernels/opencl/` | Quantisierung round-half-even, Akaike-Kriterium, cbits/shift-Formeln aus 5.4 |
| `encode_residual_fixed` (251–302), Fixed-Tasks (811–849) | `flac-core/encoding/fixed.rs` | |
| `Lpc.EncodeResidual` (FlacPrimitives.cs:196–209), `clEncodeResidual` | `flac-core/encoding/residual.rs`; SIMD in `flac-cpu/x86/`, `flac-cpu/arm/`, Skalar in `flac-cpu/scalar/` | Overflow-Prüfung wie Host; Befunde 2 und 3 nicht übernehmen |
| `calc_rice_params`, `calc_sums*`, `calc_optimal_rice_params`, `get_max_p_order`, `measure_*` (304–662) | `flac-core/encoding/rice.rs` | exakte Suche wie GPU-Pfad als Referenz |
| `clCalcPartition*`, `clSumPartition`, `clFindRiceParameter`, `clFindPartitionOrder` | `flac-gpu/kernels/opencl/` + `flac-core/encoding/rice.rs` (CPU-Referenz) | |
| `clStereoDecorr`, `clChannelDecorr2/X`, `unpack_samples_16/24` (999–1178) | `flac-core/encoding/stereo.rs`; Entpacken in `flac-io/pcm.rs` | |
| `clSelectStereoTasks` | `flac-core/encoding/stereo.rs` (Policy) + Kernel | Gleichstand → Mid/Side |
| `clEstimateResidual`, `clChooseBestMethod`, `encode_residual` (871–992) | `flac-core/encoding/predictor.rs` | Kandidatenmodell (Task-Liste) und Auswahlregeln aus 5.8 |
| `clFindWastedBits` | `flac-core/encoding/predictor.rs` (oder eigene Funktion) + Kernel | |
| `FlakeEncodeParams.flake_set_defaults`, `EncoderSettings` | `flac-runtime/configuration.rs` | Tabelle 2.3 |
| `select_blocksize` (1280–1291) | `flac-runtime/configuration.rs` | |
| `FLACCLTask` (Buffer, Kernel-Handles, `EnqueueKernels`) | `flac-gpu/opencl/` + `flac-gpu/buffers.rs` | Layouts aus 3.6 |
| `initializeSubframeTasks`, `FLACCLSubframeTask` | `flac-gpu/buffers.rs` | `#[repr(C)]`, 192 Byte |
| `do_output_frames`, `Drain`, `send_to_GPU`, `run_GPU_task`, `process_result`, `write_result`, `framesPerTask` | `flac-gpu/scheduler.rs` (Gerät) und `flac-runtime/scheduler.rs` (Batching, Doppelpuffer) | |
| `OpenCl.cs` (`Cl`, `CLProgram`, `CommandQueue`, `Kernel`, `Device`) | `flac-gpu/opencl/` | |
| Geräteauswahl, `Device.Supports`, `MaxWorkGroupSize`-Check | `flac-runtime/hardware.rs`, `flac-runtime/capabilities.rs` | fp64, Atomics, Work-Group-Größe, Vendor/Warp-Größe |
| CPU/GPU-Pfadwahl (`GpuPartitions`, `FLACCL_CPU`) | `flac-cpu/dispatch.rs`, `flac-runtime/capabilities.rs` | Befund 12 sichtbar machen |
| `WaveReader` | `flac-io/wav.rs` | RIFF/RF64/EXTENSIBLE |
| `FlacReader` | `flac-io/` (eigenes Modul, im Zielschema nicht vorgesehen) | Decoder für Re-Encoding und Tests |
| Rohdaten-Eingabe | `flac-io/raw.rs` | in FLACCL nicht vorhanden |
| `Program.cs` | `app` | Optionen aus 2.4, Exitcodes 1/2, Temp-Datei + Rename |
| `DO_RICE`-Kernel, `#if 0`-Fenster, `DEBUGPRINT1` | – | nicht portieren |
