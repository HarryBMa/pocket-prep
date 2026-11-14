# CLAMP // 001 for Rust (crate `deck-stretch`)

CLAMP // 001 is DECK001's time-stretch (keylock) and key-shift engine, formerly called deck-stretch; the repository,
this crate and the C API (`ds_*`) keep that name. This crate is the engine for Rust: the C library of this repository
(`src/ds_stretch.c`) built with `cc`, plus a small safe wrapper. A host that plays through it hears what the deck plays
with CLAMP // 001 as its keylock engine, including the pitch-exact key shift (a steady tone within 1 cent at any shift
from −12 to +12 semitones).

```rust
use deck_stretch::DeckStretch;

let mut s = DeckStretch::new();          // one stereo stream, ~1 MB, allocates only here
s.set_semitones(3.0);                    // key shift, tempo unchanged
// Start at input frame `f` with sound from the first output frame:
let plan = DeckStretch::plan_start(f as f64, rate);
s.start(&input[plan.first as usize * 2..(plan.first as usize + plan.len) * 2], &plan, rate);
// Then stream: rate = input frames / output frames per call (0.5 to 2), interleaved stereo.
s.process_interleaved(&input_chunk, &mut output_chunk);
```

- **Rate** 0.5x to 2x (the engine clamps outside). **Key shift** clamped to ±24 semitones; best within about ±7, the
  deck offers ±12. Mono, formant correction and other channel counts are not offered.
- **Latency** after a bare `seek`: 2048 input frames + 3072 output frames (107 ms at 48 kHz). `plan_start` + `start`
  render that away, as the deck does, so playback starts at the requested frame with sound in the first output frame.
- **Threads**: built with `DS_THREAD_LOCAL`, so instances may run on different threads; real-time safe (no allocation
  after `new`).
- **Build**: MSVC, GCC or Clang through `cc`; nothing else to install. On MSVC `csrc/ds_msvc.h` maps the three
  GCC spellings the engine uses (alignment, inline hints, `__thread`). x86-64 runs the scalar reference build;
  aarch64 (Apple silicon) the NEON flavour the engine selects itself.
- **Same numbers as the C build**: on Windows the MSVC build of this crate gives output bit-identical to the GCC build
  of `pc/stretch_cli` (20 renders: 4 clips × rates 0.84 / 1.08 / 1.4 and key shifts +3 / −5 at 1.0 / 1.16).
  The Pi's NEON build differs from x86 only by rounding.

`cargo test --release` checks pitch (within 1 cent, 55 Hz to 1 kHz, −12 to +12, rates 0.9 to 1.1), level, that
`start` puts the requested frame first with no silent lead-in, threads, and interleaved = planar.
`cargo run --release --example stretch_wav in.wav out.wav rate [semitones]` streams a WAV exactly like
`pc/stretch_cli`, for comparisons.

## Where the files come from

`csrc/ds_stretch.c`, `ds_stretch.h`, `ds_prof.h`: this repository (`src/`, `include/`), copied by `../sync.py`, which
also checks that they are unchanged. `csrc/cmsis-dsp/`: the six CMSIS-DSP source files the engine uses and their
headers, from `third_party/CMSIS-DSP` (Apache-2.0, `csrc/cmsis-dsp/LICENSE`). `SOURCES.txt` records the commits.
`csrc/ds_ffi.c` (size and alignment of the struct) and `csrc/ds_msvc.h` belong to the crate.

Licence: MIT (`LICENSE`); CMSIS-DSP Apache-2.0.
