# Pulse package, PULSE001 (14 Nov 2026)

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
| `pulse_ffi.cpp` | 7ec1e9e8bac6adf8c115c2f76d15af4c | C ABI for Rust: `pulse_abi_version()` = 2, `pulse_analyze2`; old `pulse_analyze` (ABI 1) kept | DKPRP only |
| `pulse.rs` | e6e586408fd3733e16ddb83d49e3771e | reference Rust wrapper (`MODEL` = "PULSE001", `analyse`, `analyse_with`, `PulseGrid::tempo_doubt` / `bar_doubt`) + tests | DKPRP only |
| `test_pulse_beat.cpp` | 534b7bc89d53ce491bcd1f838cf7a51a | C++ vs PyTorch (fixtures), grid, double-time rule, phase stage | tools |
| `pulse_cli.cpp` | 7904b400cb4c15a8a5e3eecebf488b9c | `pulse_cli in.f32 rate [threads] [maxSeconds] [doubleTimeRule] [refinePhase]` (interleaved stereo f32) | tools |
| `fixtures/fixture_mel.f32` | fb249d069c857a46107ec6d3d6ea94c9 | test signal's log-mel (PyTorch) | firmware |
| `fixtures/fixture_logits.f32` | 655b26f833b70acb76bc18dadc4cc905 | PULSE001's logits for it (PyTorch) | firmware 2.2.134h2 |

Never edit `pulse_beat.*` or `pulse_weights.h` in DKPRP: replace them from the next package, so DKPRP and the
deck stay identical. Check with the MD5s above.

## Build
C++17. Optimised build matters (about 10x): MSVC `/O2 /fp:fast`, GCC / Clang `-O3 -ffast-math`. Threads:
`std::thread` (link pthread on Linux). Tested 14 Nov: g++ 13 (Linux x86-64), via the Rust `cc` crate
(`cargo test --release`: 5 tests pass with `pulse.rs` as the crate's module); MinGW (PC) and clang arm64 (Mac)
for the same `pulse_beat.cpp` on 13 Nov.

    c++ -O3 -ffast-math -std=c++17 -pthread -I. test_pulse_beat.cpp pulse_beat.cpp -o test_pulse_beat
    ./test_pulse_beat fixtures        # must end "ALL PASSED" (log-mel 4e-4, logits 1e-5 vs PyTorch)

## Defaults = the deck
`PulseOptions::default()` / `PulseBeat::Options{}`: threads 0 (cores - 1, at most 3), double-time rule ON
(PULSE001 relies on it), phase stage OFF (the deck's `DECK001_PULSE_PHASE` switch is off by default), whole-BPM snap
0.02. Keep these for anything written to a stick; otherwise the stick's grid differs from the deck's own.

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
