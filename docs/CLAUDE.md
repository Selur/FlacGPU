# CLAUDE.md — Arbeitsanweisung für FlacGPU

`/docs` ist der Wissensspeicher **für Claude**; Menschen lesen [../README.md](../README.md). Alles hier beschreibt den Ist-Zustand, so knapp wie möglich. Nicht den ganzen Ordner lesen: erst dieses Dokument, dann die Dateien des Bereichs, den die Aufgabe berührt.

## Grundregeln

- **Nur `/docs` ist deutsch.** Quelltext, Kommentare, CLI-Texte, README und Commit-Nachrichten sind englisch.
- **`master` gehört Selur**: nicht taggen, nicht pushen, keine Zweige ohne Auftrag. Commits nur auf Auftrag; für die Plan-Phasen hat Selur am 2026-12-03 je Phase einen lokalen Commit auf `master` freigegeben (kein Push). Sonst Arbeit uncommittet lassen und die Nachricht als Textblock anbieten. Format immer: englisch, Betreffzeile, **Leerzeile**, kurze Stichpunkte, keine `Co-Authored-By`-Zeilen; nach dem Commit `git log -1 --format=%s` prüfen.
- **Lizenz LGPL-2.1-or-later.** Kernel aus `flac.cl` (LGPL-2.1+) dürfen portiert werden; die C#-Dateien des Forks tragen `LGPL-2.1-only` — von dort nur Algorithmen übernehmen, nicht Code wörtlich übertragen. Encoder-Logik nach RFC 9639 neu schreiben.
- **Korrektheit vor Tempo.** Der skalare Kern in `flac-core` ist das Orakel. Jeder optimierte Pfad (SIMD, GPU) muss dieselben Encoding-Entscheidungen treffen; die Endauswahl jedes Subframes beruht auf exakter Bitzahl (`Subframe::write` prüft in Debug-Builds, dass geschriebene und berechnete Bits übereinstimmen).
- **Kommentare beschreiben den Ist-Zustand**: kein „früher“, keine Commit-Hashes, keine Verweise auf `docs/`.
- Abnahme: `cargo test --workspace` (Rundlauf gegen die Referenz-`flac.exe`, Kernel-Differenztests), bei Optimierungen `tools/diffcheck.py` gegen das Basis-Binary (Bytes müssen gleich bleiben), für Kompression/Tempo `tools/bench.py`. Ein grüner Build beweist nichts über den Bitstrom.

## Umgebung

Rechnerspezifisches (Toolchain-Ort, Referenzdecoder, GPUs, Testrechner, Korpus, Basis-Binaries) steht in `local/README.md`; der Ordner `local/` ist gitignored und nur auf dem Entwicklungsrechner vorhanden. `local/env.ps1` setzt dort die Variablen unten. Das Repo selbst enthält keine festen Pfade.

| Variable | Zweck | Ohne Variable |
|---|---|---|
| `FLACGPU_REF_FLAC` | Referenz-`flac` (libFLAC) für Rundläufe und `bench.py` | `flac` im PATH; fehlt er, werden Rundläufe übersprungen |
| `FLACGPU_TEST_TMP` | Arbeitsordner der Tests | System-Temp |
| `FLACGPU_FLACCL` | CUETools-FLACCL für `bench.py` | kein FLACCL-Vergleich |
| `FLACGPU_BIN` | zu prüfendes Binary in `bench.py`/`perfcheck.py` | `target/release/flacgpu[.exe]` |
| `FLACGPU_BENCH_DIR` | Benchmark-Korpus für `perfcheck.py` | Pflicht |
| `FLACGPU_BENCH_TMP` | Ausgaben von `bench.py`/`diffcheck.py` | `target/bench-work` |
| `FLACGPU_BENCH_WAV` | Eingabe von `cargo bench` | synthetisches Stereosignal |
| `FLACGPU_PERF_BASELINE` | Zeitbasis von `perfcheck.py` | `target/perf-baseline.json` |

Original-Quelltext zum Nachlesen: Klon von [LasmGratel/FLACCL](https://github.com/LasmGratel/FLACCL), Ort siehe `local/README.md`.

## Lesen nach Bereich

| Bereich | Datei |
|---|---|
| Ziele, Architektur, Phasenplan (Vorgabe von Selur, englisch) | [01-technical-plan.md](01-technical-plan.md) |
| Original-FLACCL: Presets, Kernel, Pipeline, Fehler, Migrationskarte | [02-flaccl-audit.md](02-flaccl-audit.md) |
| Bauen, Testen, Benchmarks, Toolchain | [03-build-und-test.md](03-build-und-test.md) |
| Stand der Umsetzung, Messwerte, offene Punkte | [04-stand.md](04-stand.md) |
