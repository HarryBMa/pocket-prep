# Pulse package, PULSE001 (14 Nov 2026; grid sidecar v2 added 16 Nov 2026; phrase labels of contract 0.1 draft 3 + R7 and the MAP001 phrase model, 17 Nov 2026; MAP001 weights of 18 Nov 2026; cancel option in `pulse_beat`, 21 Nov 2026; bar_doubt v2 and the bar-line alternative, 23 Nov 2026)

**PULSE001** is the first production Pulse model (training run `p13_w24_l6_p4bal`; the earlier shipped weights,
`p4_w24_l6`, never had a production name).

Pulse is the DECK001's beat / downbeat tracker: 81 k-parameter network + straight-line grid fit + bar-line fit,
self-contained C++17 (no libraries). This package is what DKPRP compiles into the app, so a prepared stick carries
the grid the deck would compute. Of the three Pulse files, `pulse_weights.h` is **byte-identical to firmware patch 2.2.134h2**; `pulse_beat.h` / `.cpp` are that patch's files plus the cancel option of 21 Nov 2026 (see "Stopping an analysis"); with no flag set they compute exactly the same.

## Files
| File | MD5 | What | Same as |
|---|---|---|---|
| `pulse_beat.h` | 150cb8178d1d7268f3d359aae28f2f4a | API (`PulseBeat::analyze`, `Options`, `Result`) | firmware 2.2.134h2 + `Options::cancel`, `Result::cancelled` (for the next firmware patch) |
| `pulse_beat.cpp` | 2bbc24cacc97571514c449bb52c76ab2 | resampler, FFT, log-mel, network, grid + bar fit, double-time rule, phase stage, threads, cancel checks | firmware 2.2.134h2 + the cancel checks (for the next firmware patch) |
| `pulse_weights.h` | 4d4b88308fef5d66469deceec5535b82 | PULSE001 (training run `p13_w24_l6_p4bal`, step 20000), BatchNorm folded, 1.2 MB float header | firmware 2.2.134h2 |
| `pulse_grid.h` | eb66c9db116eb508e15f8c260d6a8b82 | grid sidecar v2 API (contract 0.1): maths, file, history, `makeGrid` (tempo maps, task 1.1) | firmware (from the next patch) |
| `pulse_grid.cpp` | 1f82ba3dacd6f387032637e68345f8d5 | its implementation (C++17, no libraries; small JSON reader / writer for this schema) | firmware (from the next patch) |
| `pulse_ffi.cpp` | 9078f510be573e45981f57eeac3a628c | C ABI for Rust: `pulse_abi_version()` = **5**: `pulse_analyze2` (ABI 2), old `pulse_analyze` (ABI 1), the `pulse_grid_*` functions (ABI 3) and `pulse_map_*` (ABI 4) | DKPRP only |
| `pulse.rs` | 95c62ed35b67c37da541789a8453392c | reference Rust wrapper (`MODEL` = "PULSE001", `analyse`, `analyse_with`, `PulseGrid::tempo_doubt` / `bar_doubt`) + tests; accepts ABI >= 2 | DKPRP only |
| `pulse_grid.rs` | 76a4367676356275eb13053a875ae98f | reference Rust wrapper for the sidecar: `check`, `beat_times`, `warp_anchors`, `push_history`, `undo`, `fallback` + tests | DKPRP only |
| `test_pulse_beat.cpp` | 534b7bc89d53ce491bcd1f838cf7a51a | C++ vs PyTorch (fixtures), grid, double-time rule, phase stage | tools |
| `test_pulse_cancel.cpp` | cceddca5cbcc2d30b1058bb131473699 | `Options::cancel`: same bits without a flag, stop before and during the run, stop times | tools |
| `pulse_cli.cpp` | 7904b400cb4c15a8a5e3eecebf488b9c | `pulse_cli in.f32 rate [threads] [maxSeconds] [doubleTimeRule] [refinePhase]` (interleaved stereo f32) | tools |
| `fixtures/fixture_mel.f32` | fb249d069c857a46107ec6d3d6ea94c9 | test signal's log-mel (PyTorch) | firmware |
| `fixtures/fixture_logits.f32` | 655b26f833b70acb76bc18dadc4cc905 | PULSE001's logits for it (PyTorch) | firmware 2.2.134h2 |
| `test_pulse_grid.cpp` | 82af03401c5338d2ac3c38f39bc9304e | sidecar maths, file rules, PQTZ match, history, 64 KB, fallback, tempo-map fit on synthetic beats, C ABI, phrase labels (draft 3 + R7) | tools |
| `grid_eval.cpp` | 375e6be9feb7a6f8b66dbc83531cd299 | `grid_eval list.txt [nomaps\|open]`: the v2 grid per track from saved logits (used by `tools/needle/pulse_grid_eval.py`) | tools |
| `pulse_map.h` | 28309dc5642ebf53046ed9e4fab81c4b | MAP001 phrase model API (`PulseMap::load`, `phrases`, `phrasesFromAudio`, `shownLabel`) | firmware (from the next patch) |
| `pulse_map.cpp` | b5578f2015750109b1bfef9a135c38f7 | its implementation: per-bar features, conv net, phrase list (C++17, no libraries) | firmware (from the next patch) |
| `map001.pmw` | 3e9cfe1be822d2c45d094d3c622e22a2 | MAP001's weights (188 KB, 46,856 parameters, 8 labels); loaded from the file at run time | firmware + DKPRP (ship the file) |
| `pulse_map.rs` | 4b1956a8341f84256fec0dc0e0f6350f | reference Rust wrapper: `analyze`, `shown_label` + tests | DKPRP only |
| `test_pulse_map.cpp` | 50115da76c4c0b449e0ca30247cac593 | weights reader, phrase list rules, shown-label rule, audio path, C ABI | tools |
| `map_cli.cpp` | 3c45f81cdccf637b21886cfc49e17b99 | `map_cli [audio] weights file frames [channels rate] bpm firstBeat downbeatBeat beatCount`: from a stored log-mel, or from audio (used by `tools/needle/map001_cvalidate.py` and `map001_audio_validate.py`) | tools |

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

## MAP001 phrase model (task 1.2; added 17 Nov 2026; ABI 4)
Phrases (intro, build, drop, breakdown, bridge, cooldown, outro, other) for a track that has a grid, written in
contract 0.1's `phrases` format (`beat`, `bars`, `label`, `confidence`; `phrases_source` "pulse"). One C++
implementation for the deck and DKPRP. **Off the audio thread only** (it allocates; `load` reads a file).

    c++ -O3 -ffast-math -std=c++17 -pthread -I. test_pulse_map.cpp pulse_map.cpp pulse_grid.cpp pulse_beat.cpp pulse_ffi.cpp -o test_pulse_map
    ./test_pulse_map map001.pmw       # must end "ALL PASSED"

DKPRP's crate now also compiles `pulse_map.cpp` (`pulse_ffi.cpp` includes `pulse_map.h`) and ships `map001.pmw`.

| Call | What |
|---|---|
| `PulseMap::load(path, model, &why)` | read the weights file once (a later MAP model with the same architecture is a file swap) |
| `PulseMap::phrases(model, mel, frames, grid)` | from a log-mel (`PulseBeat::logMel` layout) and a `PulseGrid::Grid`: the phrase list, one phrase per run of bars, every bar covered, runs of fewer than 4 bars joined to a neighbour |
| `PulseMap::phrasesFromAudio(model, pcm, frames, channels, rate, grid, threads)` | the same from audio (one more resample + log-mel pass than the beat analysis did) |
| `PulseMap::shownLabel(label, confidence, threshold = 0.5)` | what a use site shows: `phraseLabel(label)`, or `other` when the confidence is known and below the threshold |
| `char* pulse_map_analyze(grid_json, pcm, frames, channels, rate, weights_path, threads)` | C ABI: the grid JSON with MAP001's phrases (replaces phrases it had); NULL = no valid grid, no weights, or under 2 bars; free with `pulse_grid_free` |
| `const char* pulse_map_shown_label(label, confidence, threshold)` | C ABI for `shownLabel`; confidence NaN = unknown; threshold < 0 = the default; a constant, do NOT free |

- **Bars** run from the grid's first beat 1 (`downbeat_beat`) in steps of `beats_per_bar`; a phrase's `beat` is the
  grid beat index of its first bar line. `confidence` = the mean probability of the phrase's label over its bars.
- **Stored vs shown:** the file keeps the model's label and confidence. The low-confidence rule (Harry, 17 Nov) is
  applied where the label is shown, with `shownLabel`. Threshold 0.5 was picked on 60 check tracks of the training
  split, not on the test set, and re-checked for the 18 Nov weights: it still stands. It changes little: 1.8 % of
  bars become `other`; on the test set cooldown precision 0.49 -> 0.51, bridge 0.36 -> 0.40, bar accuracy 0.789 ->
  0.784. A threshold of 0.75 would lift cooldown precision to 0.85 on the check set but hide 23 % of all bars.
- **MAP001 weights of 18 Nov 2026** (Harry's decision: they replace the 17 Nov weights and keep the name). Same
  network and file format; trained on log-mels from this C++ front end (so training matches the deck), with dropout
  0.2 and feature noise 0.1 in training; recipe picked on the check tracks out of 5 recipes x 3 seeds. The 17 Nov
  weights (MD5 643507ff...) are kept in the project as `map001_2026-11-17.pmw`, not in this package.
- **Accuracy (199 Raveform test tracks never trained on; this C++ runtime, this front end, PULSE001's own grids):**
  bar accuracy 0.790, macro F1 0.672, phrase boundaries within 1 bar F 0.595 (17 Nov weights, same measurement:
  0.767 / 0.645 / 0.580; seed-to-seed spread about 0.006). Per label F1: intro 0.83, build 0.54, drop 0.86,
  breakdown 0.86, bridge 0.37, cooldown 0.51, outro 0.79, other 0.62.
- **C++ vs the Python model** (`tools/needle/map001_cvalidate.py`, 199 test tracks, PULSE001 grids, stored
  log-mels, 44,583 bars): the same label on every bar, max probability difference 3.1e-6, identical phrase lists
  on 199 / 199 tracks, max confidence difference 1.4e-6.
- **From real audio** (`tools/needle/map001_audio_validate.py`, the first 24 Raveform test tracks by id, 5,702
  bars, 44.1 and 48 kHz files): against a Python pipeline from the same file with another front end (soxr
  resampler, Beat This! log-mel, PyTorch model) the label is the same on 5,686 of 5,702 bars and the phrase list
  on 21 of 24 tracks; a bar's probability differs by up to 0.08. The difference is the front end, not the runtime:
  the two log-mels agree to about 0.002 below mel band 119; above it PulseBeat's resampler differs from soxr near
  11 kHz (0.05-0.35 lower in bands 119-125, about 1.1 higher in band 127; measured on 40 tracks). The weights are
  trained on this C++ front end, which is the one the deck and DKPRP run.
- **Cost (PC, one thread):** `phrases()` 2.4-2.7 ms per track (max 4.3 ms); `phrasesFromAudio` 35 ms per minute of
  audio (245 ms for a 7-minute track). **Memory, measured (Linux, peak RSS, 6 minutes of 48 kHz stereo):** 233 MB
  for the whole process, of which 138 MB is the caller's own PCM buffer, so the audio path adds about 95 MB (a
  mono copy at the file's rate, the 22.05 kHz signal, the log-mel). `phrases()` on a ready log-mel adds about 4 MB.
  Not measured on a Pi.
- The deck already computes the log-mel inside `PulseBeat::analyze` and throws it away; keeping it would save the
  second pass and the 95 MB. That needs a further change to `pulse_beat.*` (not made).
- Tested 17 Nov: `test_pulse_map` and `test_pulse_grid` ALL PASSED with g++ MinGW (x86-64, -O3 -ffast-math) and
  with g++ 16.2.1 on Linux (WSL Arch) under AddressSanitizer + UBSan, no sanitizer report; `map_cli` under the
  sanitizers on 3 real tracks (same phrases as the optimised build) and on 11 broken or missing weights files (cut off, too
  long, empty, random, wrong sizes, bad string lengths: all refused with a message). The new files compile with
  `-Wall -Wextra -Werror`. Rust tests 10 of 10 (MSVC). Not run: arm64 / Pi.
- Compiler note (not changed, the file is the firmware's): g++ 16 warns in `pulse_beat.cpp` line 782, column 59
  (`std::vector<double> a(grid.size()), s(grid.size(), 0.0);` in `fitGrid`), `-Wstringop-overflow` on MinGW and
  `-Warray-bounds` on Linux, both from the inlined `std::vector` fill. The sanitizer runs report nothing there.

## Stopping an analysis: `PulseBeat::Options::cancel` (21 Nov 2026; wishlist 25, background pre-analysis)
`pulse_beat.h` / `pulse_beat.cpp` are no longer byte-identical to firmware patch 2.2.134h2: they add one option.
The weights (`pulse_weights.h`, MD5 4d4b8830...), the model and every grid are unchanged. The firmware takes these two
files as they are (a firmware patch, reviewed like any other); DKPRP takes the same two files.

    std::atomic<bool> stop{false};          // owned by the caller, must outlive the call
    PulseBeat::Options options;
    options.cancel = &stop;                 // nullptr (the default): never checked, exactly as before
    PulseBeat::Result r = PulseBeat::analyze(pcm, frames, 2, rate, snap, options);
    if (r.cancelled) { /* stopped early: nothing else in r is filled. Do not fit, show or cache anything. */ }

- **What a cancelled call returns:** `cancelled` = true, `ok` = false, no logits, every other field at its default.
  Never a partial result. A flag that turns true after the last check has no effect: the result is then complete,
  identical to an uncancelled run, and `cancelled` is false.
- **The check** is a relaxed atomic load: no lock, no allocation. It sits before the start; in the mono mix every
  2^20 frames; per 16,384-sample resampler block; per 256-frame log-mel block; before each 10.24-s network chunk;
  after every stage; and before the grid fit. The grid fit (and the phase stage's solve) are not interrupted.
- **How long it takes to stop** (6 minutes of 44.1 kHz stereo, flag set at 200 moments spread over the run):
  host PC, optimised build: 17 ms with one thread, 20 ms with three (one network chunk); a flag that arrives during
  the grid fit waits for it to end, 28 ms, and gets the complete result. **Pi 4: estimate, not measured:** one
  network chunk is the longest gap, about 0.15-0.3 s of CPU time on a Cortex-A72 core (10-15 times the PC's 15 ms),
  the grid fit about 0.3-0.4 s. That is CPU time: a job in the idle scheduling class that competes with a deck load
  gets its turns late, so the wall-clock wait can be longer. Do not block the load on it.
- **Threads:** the flag is read once by `analyze()` and handed to its worker threads; workers stop taking new
  blocks or chunks when it is true and are joined before `analyze()` returns, so nothing of the analysis is still
  running when it returns. The building blocks (`resampleTo22050`, `logMel`, `network`, `fitGrid`, `phaseFit`) called
  on their own never look at a flag.
- **DKPRP:** the C ABI is unchanged (ABI 4); `pulse_ffi.cpp` leaves `cancel` null. Exposing it would need a new C
  function and a flag owned on the Rust side: not done, say if it is wanted.
- **Tests (21 Nov):** `test_pulse_cancel` (in this package) ALL PASSED on the PC (g++ MinGW, -O3 -ffast-math) and on
  Linux (g++ 16.2.1) under AddressSanitizer + UBSan with leak detection (no report) and under ThreadSanitizer (no
  data race): a flag that stays false gives the same Result bit for bit; a flag set before the call returns in under
  0.01 ms; a flag set mid-run gives either the empty cancelled result or the complete one, never anything between.
  **No flag = no change**, old `pulse_beat.cpp` (MD5 b7f15d68...) against the new one, same compiler and flags: network
  output byte-identical on the 200 Raveform test log-mels; grid fit identical on the Raveform 200, mixed 459 and
  unseen 591 logits (rule on and off); whole analysis from audio identical on 24 test tracks (phase stage off and
  on). `test_pulse_beat`, `test_pulse_grid`, `test_pulse_map` ALL PASSED; Rust tests 10 of 10. Not run: arm64 / Pi.

    c++ -O3 -ffast-math -std=c++17 -pthread -I. test_pulse_cancel.cpp pulse_beat.cpp -o test_pulse_cancel
    ./test_pulse_cancel               # must end "ALL PASSED"; prints the stop times

## What PULSE001 measures (PC, this C++)
- 200 hand-labelled DJ tracks never trained on (Raveform test): tempo right 193 / 195, beat F 0.990, bar line on
  beat 1 87 %, drum & bass 22 / 23 (p4, the previous model: 192 / 0.989 / 87 % / 22).
- 283 tracks no Pulse model trained on (MUSDB18-HQ, MoisesDB, NI, Luke Traxx; steady tempo): slow tracks under
  105 BPM 83 of 132 right (p4 61); from 105 BPM 140 of 151 (p4 144; the 4 lost have no steady grid, none wrong).
- Grid placement: within 3 / 5 / 10 ms of the hand labels 52 / 69 / 83 % (phase stage on: 65 / 74 / 80 %).

## One-press choices and the bar-line alternative (0.1 §6 addition, agreed 23 Nov 2026; ABI 5)
Explicit user choices, never automatic; both go through the grid history and are undone like any edit.
- `makeGrid` writes three keys inside `confidence`: `downbeat_alt` (the second-best `downbeat_beat`: the bar phase with
  the most downbeat evidence after beat 1), `downbeat_alt_gap` (beat 1's downbeat evidence minus the alternative's,
  -1..1; near 0 = close call, negative = the alternative is stronger) and `downbeat_alt_for` (`[beat_count,
  beats_per_bar]` it was made for). Written only when set, so older files round-trip unchanged; `parse` reads a value
  out of range, equal to `downbeat_beat`, a gap outside -1..1 or a fingerprint for another grid as null.
- `PulseGrid::otherOctave(grid)`: 2, 0.5 or 0 (none), inside 60-200 BPM. Apply as a "bpm" edit; that voids the
  alternative through the fingerprint.
- `PulseGrid::takeDownbeatAlt(file)`: history entry, swap, gap negated; refused when the gap is null.
  `PulseGrid::setDownbeat(file, d)`: any `downbeat_beat` edit with the contract's rules (landing on the alternative with
  the gap known = taking it; with the gap null = the three keys nulled; otherwise the gap is nulled).
- C ABI 5: `double pulse_grid_other_octave(json)` (-1 = not a grid), `char* pulse_grid_take_downbeat_alt(json, by)`,
  `char* pulse_grid_set_downbeat(json, downbeat_beat, by)` (free with `pulse_grid_free`); Rust: `other_octave`,
  `take_downbeat_alt`, `set_downbeat` in `pulse_grid.rs`. Nudges stay the caller's: a nudge that renumbers the beats
  moves `downbeat_alt` with `downbeat_beat` and rewrites `downbeat_alt_for`, or nulls the three (contract K-C6).
- On 3,030 tracks of five sets the grids are unchanged outside `confidence`; 2,505 carry an alternative.

## Two confidence numbers that predict faults (fitted for PULSE001; refit if the weights change)
| Number | Fault | Chance | Evidence |
|---|---|---|---|
| `grid_activation` | tempo wrong (mostly double / half time) | 1 / (1 + exp(-(7.578 - 11.368 x act))) | fitted on 416 mixed tracks, tested on 241 unseen tracks: AUC 0.90; predicted under 10 % -> 0.7 % wrong (146 tracks) |
| `bar_doubt` (v2, written by `makeGrid` since 23 Nov 2026) | bar line (beat 1) wrong | 1 / (1 + exp(-(3.3789 + 0.1061 x margin - 5.1486 x gap - 5.6548 x peak))), from `PulseGrid::barEvidence` on the finished grid | fitted on 2,174 tempo-right tracks of five sets (Raveform test, HJDB, Harmonix, Ballroom, GTZAN), each set weighted equally; each set scored by a fit without it: AUC Raveform 0.82, HJDB 0.99, Harmonix 0.87, Ballroom 0.90, GTZAN 0.75 |
| `bar_vote_margin` alone (v1, written before 23 Nov 2026; `barDoubtV1`) | bar line wrong | 1 / (1 + exp(-(0.757 - 3.781 x margin))) | 193 Raveform test tracks: AUC 0.78-0.83; outside Raveform it carries almost no information (AUC 0.50 HJDB, 0.69 Harmonix, 0.58 Ballroom, 0.50 GTZAN) |

**What `bar_doubt` v2 means:** a number from 0 to 1; higher = the bar line is more likely wrong. As a ranking it is good on every set tested. As a probability it is right on average over mixed music (stated 0.05 / 0.17 / 0.36 / 0.26 against real 0.03 / 0.16 / 0.36 / 0.36 on HJDB / Harmonix / Ballroom / GTZAN) but **overstates on club music: on the Raveform test set it says 0.20 on average where 0.13 of bar lines are wrong.** Use it as a rank or with a threshold, not as a percentage to show. A sidecar written before 23 Nov carries the v1 value; nothing in the file tells the two apart (see contract 0.1).

`on_grid` (share of beat peaks on the grid, the firmware's own confidence) does NOT predict either (AUC 0.43-0.53):
do not use it as a quality light. Nothing Pulse measures predicts a grid a few ms off.

Details: project doc `claude/DECK001_pulse_retrain_phase_confidence.md` (sections 2b and 4).
Source of truth: `F:\needle\pocket-prep\tools\needle\pulse_c` + `F:\needle\pulse_passfail\p13_w24_l6_p4bal`.
