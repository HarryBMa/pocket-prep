# NEEDLE001: package manifest (15 Nov 2026)

NEEDLE001 is the first production Needle model: the DECK001 stem separator (training run `n2_h`; file names in
the Needle repo still use the run name). It splits a stereo 44.1 kHz track into **drums, bass, other, vocals**.
This package carries the same engine three ways:

| Where | What | Files |
|---|---|---|
| DECK001 firmware (Pi 4, CPU) | C++17 engine, no libraries, float16 weights | `native/needle/needle.h`, `needle.cpp`, `needle001.nwt` (already in firmware patch **2.2.134h3**) |
| DKPRP (Rust, desktop CPU) | the same C++ behind a C ABI, plus a Rust wrapper | `native/needle/needle_ffi.cpp`, `src/needle.rs` |
| RA8P1 deck (Ethos-U55 NPU) | int8 TFLite, Vela-compiled, 0 CPU operators | `ra8p1/` |

**Rule: never edit the files in `native/needle/`.** `needle.h`, `needle.cpp` and `needle001.nwt` are
byte-identical to the firmware's, so DKPRP's stems are the deck's stems for the same audio. A new model or engine
comes as a new package: replace the files, check the MD5s below.

## Files and MD5s

| File | Bytes | MD5 |
|---|---:|---|
| `native/needle/needle.h` | 2,714 | 70289920f0710f4d881212cf3e17aa8b |
| `native/needle/needle.cpp` | 28,663 | e71a0349f0eee561213899409fd62207 |
| `native/needle/needle_ffi.cpp` | 3,335 | 8015ec33c05cf589a8ecfe57c9ceb75a |
| `native/needle/needle001.nwt` | 8,765,020 | 1bb21d4da7dbb80802e33a9e65a88eaa |
| `src/needle.rs` | 7,956 | 972e2e642f8bb74b51121b2f0176fc65 |
| `tests/fixtures/needle/mix.f32` | 1,411,200 | 2df53ce482731d1da405bf6cffbb5bfc |
| `tests/fixtures/needle/stems.f16` | 2,822,400 | 7279f7e8495f5f2ea3b113fc9cd80e1b |
| `firmware_tools/test_needle.cpp` | 6,511 | 2c4fc6fab0b0fdde9599c56f43b02fbb |
| `firmware_tools/needle_cli.cpp` | 5,733 | 5b8232ebb310924d8bd15fc249b363ce |
| `ra8p1/needle001_int8.tflite` | 4,471,032 | 88870085029c016ef45bf045e30a289b |
| `ra8p1/needle001_int8_vela_sdram.tflite` | 4,006,816 | 8f388520a2b28c0ae946ccbfbc376394 |
| `ra8p1/needle001_int8_vela_sram.tflite` | 4,007,856 | dc7712658eb6c7ae8923ed5c4ed541ad |

`export_report.json` is the exporter's own record (checkpoint, config, self-check numbers).
Fixtures: `mix.f32` is 4 s of a MUSDB18-HQ test song, interleaved stereo float32 (no private music);
`stems.f16` is PyTorch's output for it, planar float16, order drums L, drums R, bass L, bass R, other L, other R,
vocals L, vocals R.

## Build flags (these matter: without them it is several times slower)
C++17. MSVC: `/O2 /fp:fast`. GCC / Clang: `-O3 -ffast-math`. Link `pthread` on Linux.
Rust `build.rs` (cc crate):
```rust
let mut b = cc::Build::new();
b.cpp(true).std("c++17").include("native/needle");
for f in ["native/needle/needle.cpp", "native/needle/needle_ffi.cpp"] { b.file(f); println!("cargo:rerun-if-changed={f}"); }
println!("cargo:rerun-if-changed=native/needle/needle.h");
if b.get_compiler().is_like_msvc() { b.flag("/O2").flag("/fp:fast"); } else { b.opt_level(3).flag("-ffast-math"); }
b.compile("needle");
```

## C ABI (needle_ffi.cpp, ABI 1)
- `int needle_abi_version()` -> 1
- `void* needle_open_memory(const void* data, size_t bytes, char* err, int err_len)`, `needle_open_file(path, err, len)`, `needle_close(h)`
- `int needle_info(h, NeedleInfoC*)`: model name (16 chars), rate, n_fft, hop, bins, frames, overlap, taps, sources, channels, params
- `int needle_separate(h, const float* left, const float* right, size_t n, float* out /* 8*n, planar */, int threads, int (*progress)(double, void*), void* user, char* err, int err_len)`:
  returns 1 done, 0 cancelled (progress callback returned 0), -1 error (text in `err`).
  Output order: drums L, drums R, bass L, bass R, other L, other R, vocals L, vocals R. The four stems add up to the
  mix exactly ("other" is the remainder).
- Input must be 44.1 kHz. Memory is bounded (well under 100 MB) whatever the track length.

Rust (`src/needle.rs`): `Needle::open()` (weights compiled in with `include_bytes!`), `info()`,
`separate(&mut self, left, right, threads, progress) -> Result<Option<Stems>, String>` (`None` = cancelled),
`MODEL = "NEEDLE001"`. Its tests: `opens_needle001`, `matches_pytorch` (> 50 dB on every stem against the
fixtures; measured 73 dB, which is the float16 rounding of the fixture), `cancel_returns_none`.

## Numbers (measured)
Quality, SDR averaged over the four stems (drums / bass / other / vocals), same scoring for every model:

| Model | MUSDB18-HQ test (50 songs) | MoisesDB test (30 songs) | Size |
|---|---:|---:|---:|
| NEEDLE001 | 5.76 (7.00 / 5.06 / 4.48 / 6.52) | 6.97 (7.98 / 7.96 / 4.66 / 7.27) | 4.38 M params, 8.8 MB |
| NEEDLE001 int8 (RA8P1) | - | 6.95 | 4.0 MB |
| Needle 1 (previous) | 4.52 | 5.47 | |
| htdemucs_ft (DKPRP's big model) | 8.98 (10.04 / 10.39 / 6.28 / 9.21) | - | about 4 x 80 MB |

So htdemucs is still clearly better (about 3 dB); NEEDLE001 is the one that fits the deck, and in DKPRP it is the
fast, no-download, deck-identical option.

Weak spot: fast hi-hats. On house tracks 2.7 % of hat hits lose their attack (Needle 1: 1.2 %). Kick and bass are
the strongest stems.

Speed (whole pipeline, CPU): Windows desktop 4 threads RTF 0.15-0.21 (5-7x real time); Apple M1 4 threads 0.146,
1 thread 0.455; Pi 4 estimated 0.6-0.8 on 3 threads (to be measured with `needle-cli`). RA8P1 NPU: 269 ms per
128-frame chunk (RTF 0.090), arena 7.3 MiB, 0 CPU operators (Vela, both memory modes).

Checks done: C++ network vs PyTorch max diff 5.9e-5; full stems > 100 dB against full-precision PyTorch.
Compiled and tested on MinGW g++, MSVC (Rust cc), Apple clang arm64 (`-Wall -Wextra`, no warnings) and g++ 15
(`-Wpedantic -Werror`).

## Firmware
Already applied in `DECK001_2.2.134h3.zip` (see its PATCH_NOTE.md): `make needle-cli`, then
`./needle-cli models/needle001.nwt track.wav /tmp/t 3 60 30` (3 threads, start at 60 s, 30 s) writes
`/tmp/t_drums.wav` etc. and prints the time. `tests/run_fast_v22134h3.sh` builds and runs `test_needle`.
`firmware_tools/` here holds the same test and CLI sources, for reference.
