# Pulse package, PULSE001 (14 Nov 2026; grid sidecar v2 added 16 Nov 2026; phrase labels of contract 0.1 draft 3 + R7, 17 Nov 2026)

**PULSE001** is the first production Pulse model (training run `p13_w24_l6_p4bal`; the earlier shipped weights,
`p4_w24_l6`, never had a production name).

Pulse is the DECK001's beat / downbeat tracker: 81 k-parameter network + straight-line grid fit + bar-line fit,
self-contained C++17 (no libraries). This package is what DKPRP compiles into the app, so a prepared stick carries
the grid the deck would compute. The three Pulse files are **byte-identical to firmware patch 2.2.134h2**.

## Files
| File | MD5 | What | Same as |
|---|---|---|---|
| `pulse_beat.h` | 8d87b704478f464110b1e36463dd29f0 | API (`PulseBeat::analyze`, `Options`, `Result`) | firmware 2.2.134h2 |
| `pulse_beat.cpp` | b7f15d683baa9a19b579ec41f215b4bf | resampler, FFT, log-mel, network, grid + bar fit, double-time rule, phase stage, threads | firmware 2.2.134h2 |
| `pulse_weights.h` | 4d4b88308fef5d66469deceec5535b82 | PULSE001 (training run `p13_w24_l6_p4bal`, step 20000), BatchNorm folded, 1.2 MB float header | firmware 2.2.134h2 |
| `pulse_grid.h` | 8110922ddbd5d80b893d3726453ea666 | grid sidecar v2 API (contract 0.1): maths, file, history, `makeGrid` (tempo maps, task 1.1) | firmware (from the next patch) |
| `pulse_grid.cpp` | 0cf4d5317bd547632911acb15dcce71b | its implementation (C++17, no libraries; small JSON reader / writer for this schema) | firmware (from the next patch) |
| `pulse_ffi.cpp` | 4b4853029d928577aae3cbd826bfc667 | C ABI for Rust: `pulse_abi_version()` = **3**: `pulse_analyze2` (ABI 2), old `pulse_analyze` (ABI 1), and the `pulse_grid_*` functions (ABI 3) | DKPRP only |
| `pulse.rs` | 95c62ed35b67c37da541789a8453392c | reference Rust wrapper (`MODEL` = "PULSE001", `analyse`, `analyse_with`, `PulseGrid::tempo_doubt` / `bar_doubt`) + tests; accepts ABI >= 2 | DKPRP only |
| `pulse_grid.rs` | a9abdb004c093c74bd72aa90e69a7870 | reference Rust wrapper for the sidecar: `check`, `beat_times`, `warp_anchors`, `push_history`, `undo`, `fallback` + tests | DKPRP only |
| `test_pulse_beat.cpp` | 534b7bc89d53ce491bcd1f838cf7a51a | C++ vs PyTorch (fixtures), grid, double-time rule, phase stage | tools |
| `pulse_cli.cpp` | 7904b400cb4c15a8a5e3eecebf488b9c | `pulse_cli in.f32 rate [threads] [maxSeconds] [doubleTimeRule] [refinePhase]` (interleaved stereo f32) | tools |
| `fixtures/fixture_mel.f32` | fb249d069c857a46107ec6d3d6ea94c9 | test signal's log-mel (PyTorch) | firmware |
| `fixtures/fixture_logits.f32` | 655b26f833b70acb76bc18dadc4cc905 | PULSE001's logits for it (PyTorch) | firmware 2.2.134h2 |
| `test_pulse_grid.cpp` | fd6d7e62b6eaadad057ebcd312293d3b | sidecar maths, file rules, PQTZ match, history, 64 KB, fallback, tempo-map fit on synthetic beats, C ABI, phrase labels (draft 3 + R7) | tools |
| `grid_eval.cpp` | 8fa300f6739f8adca611b35173d855a8 | `grid_eval list.txt [nomaps\|open]`: the v2 grid per track from saved logits (used by `tools/needle/pulse_grid_eval.py`) | tools |

Never edit `pulse_beat.*` or `pulse_weights.h` in DKPRP: replace them from the next package, so DKPRP and the
deck stay identical. Check with the MD5s above.

## Build
C++17. Optimised build matters (about 10x): MSVC `/O2 /fp:fast`, GCC / Clang `-O3 -ffast-math`. Threads:
`std::thread` (link pthread on Linux). Tested 14 Nov: g++ 13 (Linux x86-64), via the Rust `cc` crate
(`cargo test --release`: 5 tests pass with `pulse.rs` as the crate's module); MinGW (PC) and clang arm64 (Mac)
for the same `pulse_beat.cpp` on 13 Nov.

    c++ -O3 -ffast-math -std=c++17 -pthread -I. test_pulse_beat.cpp pulse_beat.cpp -o test_pulse_beat
    ./test_pulse_beat fixtures        # must end "ALL PASSED" (log-mel 4e-4, logits 1e-5 vs PyTorch)
    c++ -O3 -ffast-math -std=c++17 -pthread -I. test_pulse_grid.cpp pulse_grid.cpp pulse_beat.cpp pulse_ffi.cpp -o test_pulse_grid
    ./test_pulse_grid                 # must end "ALL PASSED"

DKPRP's crate compiles `pulse_beat.cpp`, `pulse_grid.cpp` and `pulse_ffi.cpp` (cc crate). `pulse_grid.cpp` is safe
under `-ffast-math` (it tests null / NaN by bits). Tested 16 Nov: g++ 13 and clang 18 (Linux x86-64), also with
AddressSanitizer + UBSan; `cargo test --release` with `pulse.rs` and `pulse_grid.rs` as modules: 8 tests pass.

## Defaults = the deck
`PulseOptions::default()` / `PulseBeat::Options{}`: threads 0 (cores - 1, at most 3), double-time rule ON
(PULSE001 relies on it), phase stage OFF (the deck's `DECK001_PULSE_PHASE` switch is off by default), whole-BPM snap
0.02. Keep these for anything written to a stick; otherwise the stick's grid differs from the deck's own.

## Grid sidecar v2 (contract 0.1, draft 3 + R7 agreed 17 Nov 2026; ABI 3)
The sidecar `POCKETDECK/grid/<id>.json` and DKPRP's own copy are read and written only through this code, so the
app and the deck agree to the bit (contract 0.1 §8, `claude/DECK001_contracts_v2.md`).

**Freeing: every string the library returns is freed with `pulse_grid_free`, and only with it.** That is the JSON
results of `pulse_grid_check`, `pulse_grid_push_history`, `pulse_grid_undo`, `pulse_grid_fallback` and
`pulse_grid_analyze`, **and the `*error` string of `pulse_grid_check`**. `pulse_grid_free(NULL)` does nothing;
`error` may be NULL when the caller does not want the message. (`pulse_grid.rs` does all of this.)

| C function | What |
|---|---|
| `char* pulse_grid_check(json, char** error)` | normalised JSON (§4.6 checked, §6 order, compact, unknown fields kept) or NULL + `*error`. Write the stick copy from this output |
| `int pulse_grid_beat_times(json, double* out, n)` | t(i) for i < n; returns beats written; `out` NULL: returns `beat_count`; -1 = not a valid grid. PQTZ ms = `floor(1000 t + 0.5)` (R3) |
| `int pulse_grid_warp_anchors(json, sample_rate, double* out, n)` | CLAMP001's anchors as triples {source_frame, beat, hard}; `out` NULL: the count |
| `char* pulse_grid_push_history(json, by, what)` | call before changing the grid (§7.1); NULL for words outside the contract |
| `char* pulse_grid_undo(json)` | history[0] made current; NULL when there is nothing to undo. Confidence of the restored grid is null (history keeps none) except `max_stretch`; `made_by` / `made_at` stay |
| `char* pulse_grid_fallback(json)` | D1: the old reader's constant grid for a tempo-map grid (warp off), or NULL (analyse as before) |
| `char* pulse_grid_analyze(pcm, frames, channels, rate, options, tempo_maps)` | Pulse + the v2 grid (task 1.1): constant grid or tempo map; `file_*` null, `made_*` unset, no history; NULL = no steady grid. Tempo maps need the whole track (`max_seconds` 0) |

### Tempo maps (task 1.1), measured 16 Nov on PULSE001's saved logits (`tools/needle/pulse_grid_eval.py`)
A track gets a tempo map only when the straight grid fails (no steady grid, or the peaks sit more than 15 ms rms
off it) and the map passes: residual <= 13 ms, >= 85 % of its peaks within 35 ms, `max_stretch` <= 0.08,
`tempo_doubt` <= 0.35. A track that has a steady grid keeps it unless the map really drifts (`max_stretch` >= 1 %),
and a map that stretches under 0.2 % is written as a constant grid.
- **Raveform test (200 DJ tracks): no grid changes** (tempo right 193 / 195 either way).
- **Unseen set (591 tracks): 24 grids change, all to the right tempo**: 21 tracks that had no grid get one (10
  tempo maps, 11 constant), 3 drifting tracks with a straight grid get a tempo map. Share of reference beats within
  35 ms of a grid beat on the changed tracks: 0.78 / 0.81 / 0.73 -> 0.97 / 0.89 / 0.98 on the three that had a
  grid; 0.88-1.00 on the new ones.
- **Mixed set (459): 14 change**: 12 that had no grid get one (10 right tempo, **1 half time** (150 BPM reference
  -> 75), 1 other), one double-time grid becomes right, one right stays right as a tempo map.
- Real drift on the drifting unseen tracks whose map fits well: `max_stretch` median 0.4 %, 90th percentile 2.7 %,
  largest 7.8 %; so 0.08 stays.
- Not done yet: tempo steps (hard anchors). A track that switches tempo gets no tempo map (the continuous fit
  misses the step and fails the residual limit), so it stays as today.

### Changed 17 Nov 2026 (this package replaces the 16 Nov one; source commit a2bf899 on `pulse-grid`)
Only `pulse_grid.cpp`, `pulse_grid.h` and `test_pulse_grid.cpp` changed; the beat model, its weights
(MD5 4d4b8830...), `pulse_ffi.cpp`, `pulse.rs`, `pulse_grid.rs` and the ABI (3, no signature change) are the same.
Phrase labels now follow contract 0.1 draft 3 + R7:
- Known labels: `intro`, `build`, `drop`, `breakdown`, `bridge`, `cooldown`, `outro`, `other` (`cooldown` is new).
- A label is a non-empty string of at most 32 bytes. Any such label, known or not, is kept exactly as written by
  `parse`, `write`, `pulse_grid_check`, `pulse_grid_push_history` and `pulse_grid_undo`.
- Where a label is used (display, cue rules), call `const char* PulseGrid::phraseLabel(const std::string& label)`:
  the label if it is one of the eight, else `"other"`. Rust: do the same match on the string (no C function).
- A bad label (not a string, empty, longer than 32 bytes) drops that phrase only; other faults in a phrase
  (`beat`, `bars`, `confidence`, order) still drop the whole phrase list. The grid is used either way.
The 16 Nov package dropped the whole phrase list on any label outside its seven. Tested 17 Nov: `test_pulse_grid`
ALL PASSED (g++ MinGW x86-64), Rust wrapper tests 8 of 8 (MSVC). Not run this time: Linux, sanitizers, arm64.

## What PULSE001 measures (PC, this C++)
- 200 hand-labelled DJ tracks never trained on (Raveform test): tempo right 193 / 195, beat F 0.990, bar line on
  beat 1 87 %, drum & bass 22 / 23 (p4, the previous model: 192 / 0.989 / 87 % / 22).
- 283 tracks no Pulse model trained on (MUSDB18-HQ, MoisesDB, NI, Luke Traxx; steady tempo): slow tracks under
  105 BPM 83 of 132 right (p4 61); from 105 BPM 140 of 151 (p4 144; the 4 lost have no steady grid, none wrong).
- Grid placement: within 3 / 5 / 10 ms of the hand labels 52 / 69 / 83 % (phase stage on: 65 / 74 / 80 %).

## Two confidence numbers that predict faults (fitted for PULSE001; refit if the weights change)
| Number | Fault | Chance | Evidence |
|---|---|---|---|
| `grid_activation` | tempo wrong (mostly double / half time) | 1 / (1 + exp(-(7.578 - 11.368 x act))) | fitted on 416 mixed tracks, tested on 241 unseen tracks: AUC 0.90; predicted under 10 % -> 0.7 % wrong (146 tracks) |
| `bar_vote_margin` | bar line (beat 1) wrong | 1 / (1 + exp(-(0.757 - 3.781 x margin))) | 193 Raveform test tracks, 5-fold cross-fitted: AUC 0.78 (raw 0.84) |

`on_grid` (share of beat peaks on the grid, the firmware's own confidence) does NOT predict either (AUC 0.43-0.53):
do not use it as a quality light. Nothing Pulse measures predicts a grid a few ms off.

Details: project doc `claude/DECK001_pulse_retrain_phase_confidence.md` (sections 2b and 4).
Source of truth: `F:\needle\pocket-prep\tools\needle\pulse_c` + `F:\needle\pulse_passfail\p13_w24_l6_p4bal`.
