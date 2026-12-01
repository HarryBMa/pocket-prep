# DKPRP (formerly Pocket Prep): handover

Preparation app for the DECK001 (formerly "Pocket Deck"): library, analysis, Demucs stems, rekordbox-format
export to SD/USB, deck firmware updates. Rewritten from Python to Rust + Tauri on 2026-11-04
so it ships as a normal app on Windows and macOS. Keep the code readable and commented,
and explain choices.

## Run it
    cargo run --release                 # desktop window (Tauri)
    cargo run --release -- --browser    # same UI in the browser, http://127.0.0.1:8765
    cargo test --release                # unit tests + full export read back with rekordcrate
    POCKET_PREP_KNOWN_TRACKS=<dir> cargo test --release -- --ignored known_tracks   # real tracks
    tests/e2e.sh <export dir> <audio files...>    # import, analyse, stems, export, verify card
    npx @tauri-apps/cli@2 build         # installers (CI: .github/workflows/build.yml, Win + both Macs)
                                        # Windows: NSIS, per-user (no admin), English/Swedish, Start menu "DKPRP",
                                        # DirectML + VC++ runtime next to the exe (tools/prepare-windows-runtime.ps1).
                                        # C: full? set CARGO_TARGET_DIR (and TMP/TEMP) to another drive.

One-time: the Demucs model isn't in git (174 MB). Make it with uv (see the script's docstring):
`uv run --with ... tools/export_demucs_onnx.py models` -> models/htdemucs.onnx + htdemucs.json.
Installed apps don't carry it on Windows/Linux: CI's `model` job exports it, pins its SHA-256 in
models/manifest.json (built into the app) and publishes it as a release asset; Settings > System
fetches it once into <data>/models (src/models.rs). Publish the draft release or the fetch 404s.
Building needs cmake (ClubCraft's decoder builds libopus). The repo is in git: commit after every change.
Data lives in %APPDATA%\PocketPrep or ~/Library/Application Support/PocketPrep (override with
POCKET_PREP_DATA). The database and analysis JSON are the same format as the Python version, so an
existing library carries over. Old MP3 stems are marked "not made" and need remaking (new format).

## Layout (src/)
- `server.rs`: axum routes, same /api/* as before, so `ui/` (vanilla JS) barely changed. Listens on
  127.0.0.1 only and rejects foreign Host headers (DNS rebinding).
- `main.rs`: starts the server, opens the Tauri window. `--browser`, `--headless`.
- `library.rs`, `db.rs`: import (lofty tags, artwork), playlists, cues, undo history.
- `analysis.rs`: ClubCraft's `clubcraft-analysis` (MIT/Apache, pinned commit) at the file's own rate:
  beat grid, key (EDM profiles), loudness, energy, sections. We add the rekordbox waveforms and our
  auto cues (A start, B first drop, C breakdown, D outro; phrase lines, <= 1 per 16-bar phrase).
  Analysis VERSION 7 (see "Beat grid: PULSE001" below); older analyses are redone at startup.
- `pulse.rs` + `native/pulse/`: PULSE001 (formerly Pulse; the code, files, JSON field `pulse` and the value
  `grid_source: "pulse"` keep the old name), the DECK001 firmware's own beat / downbeat tracker (model PULSE001, training run p13), compiled by
  `build.rs` with the `cc` crate (MSVC `/O2 /fp:fast`, else `-O3 -ffast-math`: about 10x faster than unoptimised).
- `stems.rs`: ClubCraft's `clubcraft-stems` (htdemucs, Quality::Fast): CoreML on Mac if the
  .mlmodelc exists, DirectML on Windows only if its self-check vs CPU passes, else CPU (~41 s per
  4:38 track). We write one 8-channel 16-bit 44.1 kHz FLAC per track (docs/STEMS_FORMAT.md v3).
  Three engines (Settings > Stems > Engine, `stems::Engine`), see "Stems engines" below.
- `needle.rs` + `native/needle/`: NEEDLE001, the deck's own stem separator, compiled by `build.rs` like Pulse.
- `export/`: pdb.rs, anlz.rs (our writers; rekordcrate can't create a PDB yet, but the tests parse
  our output with it), usb.rs (card layout; removable drives only unless "Show all"; never the
  system drive; FAT32/exFAT only; deck-decodability warnings).
- `ui/`: vanilla JS; waveform = wavesurfer.js 7 (vendored, BSD-3). Redesigned as DKPRP on
  2026-11-05: see docs/DKPRP_REDESIGN.md for the DOM ids app.js relies on and what kept its old name
  (crate, bundle id, data folder, env vars, and the `"app": "Pocket Prep"` marker in export.json).
- `midi.rs` + `ui/midi.js`: MIDI learn (DECK001 view, beside Firmware). A controller plugged into this computer (`midir`, MIT) is learned
  into the DECK001 firmware's own map format (`config/*.map`: `note|cc channel number action mode`, firmware
  `midi_input.cpp`). Actions and value modes are the firmware's (v2.2.134: 12 actions, deck 1 only, no LED output);
  lines are checked as the firmware checks them. Maps live in `<data>/midi/`, the export copies them to
  `POCKETDECK/midi/` (the firmware does not read them from there yet), "Export .map" saves one for `DECK001_MIDI_MAP`.
  The firmware is not Mixxx-derived (its docs say no Mixxx source); learning on the deck itself stays in the firmware.
- `firmware.rs` + `deck_link.rs`: DECK001 firmware for the Raspberry Pi 4 deck (DECK001 view).
  `firmware.rs` keeps full SOURCE releases `DECK001_vX.Y.Z.zip` in `<data>/firmware/`; `check()` repeats the deck's
  own checks exactly (firmware `tools/dev_source_update.py`: name, 16 MB, 15-1400 members, safe paths, no links,
  RELEASE_MANIFEST.json with size + SHA-256 per file, essential build files, version in firmware_version.cpp).
  Patches (`DECK001_2.2.134h3.zip`) are refused: diffs for review. Dropping a `DECK001_*.zip` on the window adds it.
  **Install** (`deck_link.rs`, DKPRP LINK, deck firmware 2.2.135+ `dkprp_link.cpp`): TCP to the deck's USB-C cable
  link only (USB Ethernet `usb0`, 10.12.194.1:47011, setting `deck_link`). Pair once: a random key, the deck shows a
  6-digit code on Settings > UPDATES (the Mac updater's pairing card), PAIR on the deck keeps it; our copy is
  `<data>/deck_link.key`. Upload + install are HMAC-SHA256 over a per-connection nonce. The deck stages the ZIP with
  its own dev_source_update/boot_release_state (same as a USB stick), installs only when playback is stopped, builds
  (make -j1), test-boots and rolls back on failure; the job (own `deck` lane) waits up to 45 min for the deck to
  come back on the new version and reports a rollback with the deck's reason. Needs DEV SOURCE UPDATES and
  INSTALL FROM DKPRP on the deck (Settings > UPDATES; INSTALL FROM DKPRP is off by default, set only at the deck).
  First install of 2.2.135 itself: "Put on stick" + BUILD & INSTALL on the deck. The firmware patch
  (DECK001_v2.2.135_dkprp_link.patch: dkprp_link.{h,cpp}, a hook in deck_application.cpp, tests) is for the
  firmware's owner to review. The deck's other update paths (DKUP/1 serial, Ethernet peer OTA) need packages
  signed on the brother's Mac and are not used. Tested: deck_link unit test + the Rust client against the C++
  deck service (pair, upload, staging, install, restart, rollback) on the host; not yet on a real Pi.
- `jobs.rs`: cpu / gpu / io / deck worker lanes.
- `osc.rs`: show automation (docs/OSC.md section 1): OSC lanes per track (table `osc_lanes`, one JSON list per track,
  undo kind `osc_lanes_restore`), the draft from the analysis, audition and a hand-written OSC encoder (i, f, s only).
  Audition is a server thread, off by default (setting `osc_audition`): it reads the practice engine's position
  directly (`player::playhead`), or, with the browser player, follows the page's reports. The export writes
  `POCKETDECK/osc.json` (before `remove_stale`, which keeps only the lane files it names) and `POCKETDECK/osc/<id>.json`.
  `oscpilot.rs` writes the OSC/PILOT tablet layout (Settings → Tablet control) for the `osc_deck_address` setting.
- `sampler.rs` + `ui/sampler.js`: sampler kits. DECK001 plays kits through a sampler accessory: a pad box plugged into a
  deck, or a stand-alone sampler (Sampler view, Alt+5; card format = contract
  0.4 draft 2 in deck001-orchestra `docs/contracts_v2.md`). Table `sampler_kits` (one JSON kit per row: 8 lanes, 8 patterns
  of 8 × 16 velocities, swing, `left_off`), undo kind `sampler_kit_restore` (the whole kit as it was). A lane's sound comes
  from any audio file or a stretch of a library track (section, saved loop, hot cue, selection; mix or one stem), dragged
  onto the lane with the pointer; it is cut from the source (`decode_native`, or the stems file) and converted as a job (io
  lane) to 16-bit 44.1 kHz WAV (plain 16-byte `fmt `, no other chunks), ≤ 15 s (3 ms fade at a cut), mono when L = R, and
  kept by SHA-1 in `<data>/samples/`. A 16-bit 44.1 kHz source is written bit for bit (no dither); anything else is
  resampled and dithered once. The lane keeps its source, so ←/→ step to the neighbouring file in the folder or the stretch
  before / after. Audition is Web Audio in the page, with the deck's rules from SamplerDsp (swing on odd ticks in time,
  A/H/R with the release curve `k = 2^(5|c|) − 1`, MONO 3 ms cut, POLY 8 voices). The export writes the kits the DJ ticks
  in Export (default all; at most 64, oldest first): `POCKETDECK/samplers/index.json`, `<id>.json` (`min_reader: 1`),
  `samples/<sha1>.wav`, empty lane `"sample": ""`, each through a temporary file and a rename, before `remove_stale`, whose
  sweep removes only kit-id- and SHA-1-named files it didn't write. NOT verified: the deck reading a real card (its reader
  is being written), audition by ear against the deck.

## Beat grid: PULSE001 with a ClubCraft cross-check (analysis VERSION 7, 14 Nov 2026)
- **Why:** the deck reads the grid from the stick's PQTZ instead of analysing a prepared track, so the stick should carry
  the grid the deck would compute. PULSE001's beats sit about 3 ms from the kicks (ClubCraft's 15-20 ms).
- **Choice** (`analysis::choose_grid`): PULSE001's grid when its tempo agrees with ClubCraft's within 1.5 % at 1:1, 2:1 or
  1:2, folded into the BPM range by halving / doubling (the bar line stays the bar line). Otherwise (3:2, 3:4,
  unrelated) ClubCraft's grid, with the disagreement recorded and logged (`eprintln!`). No ClubCraft grid: PULSE001's.
  No steady PULSE001 grid: ClubCraft's. PULSE001 runs with the deck's defaults (double-time rule on, phase stage off,
  whole-BPM snap 0.02): do not change them for anything written to a stick.
- **Analysis JSON:** `grid_source` ("pulse" | "clubcraft"), `grid_disagreement` (null or `{pulse_bpm, clubcraft_bpm,
  ratio}`), `pulse` (null when PULSE001 found no steady grid, else `{bpm, raw_bpm, on_grid, bar_share, beat_peaks, halved,
  grid_activation, bar_vote_margin, tempo_doubt, bar_doubt, ms}`). The track row has `grid_source`,
  `grid_disagreement`, `tempo_doubt`, `bar_doubt` (db.rs columns, in `TRACK_COLUMNS`).
- **Flags** (`ui/app.js` `gridDoubts`, constant `GRID_DOUBT`): `tempo_doubt >= 0.35` (tempo may be double or half;
  flags about 1 track in 25, catches about a quarter of the wrong tempos, half of the flagged are wrong),
  `bar_doubt >= 0.35` (beat 1 may be wrong; about 1 in 9, catches almost half of the wrong bar lines), and a recorded
  disagreement. They appear in needs-attention and in the ready ring's grid segment, only while the grid is neither
  confirmed by ear nor nudged, and the doubts only when PULSE001's grid is the one used. `on_grid` does not predict
  faults: never use it as a quality light. The two formulas were fitted for PULSE001 (p13): new weights, refit them. The analysis records
  `pulse.model` (`crate::pulse::MODEL`, "PULSE001") so grids made by a later model can be found.
- **native/pulse is copied from the PULSE001 package; replace, never edit; check the MD5s** in `native/pulse/MANIFEST.md`.
  `.gitattributes` marks the three firmware files `-text` so git keeps their bytes (pulse_weights.h has CRLF).
- **Same as the deck's C++** (14 Nov, `dump_library_for_pulse_cli` with the snap off, then the deck build
  `F:\needle\pulse_passfail\p13_w24_l6_p4bal\pulse_cli.exe <id>.f32 44100 3 0 1 0`):

  | Track id | DKPRP BPM | pulse_cli BPM | DKPRP first downbeat (s) | pulse_cli (s) | Same? |
  |---|---|---|---|---|---|
  | 1 | 174.0041 | 174.004068 | 0.0067 | 0.006666 | yes |
  | 2 | 128.0002 | 128.000210 | 0.0107 | 0.010680 | yes |
  | 7 | 125.9994 | 125.999435 | 0.0260 | 0.026044 | yes |
  | 40 | 115.9909 | 115.990887 | 0.0437 | 0.043720 | yes |
  | 41 | 119.9989 | 119.998918 | 0.0056 | 0.005615 | yes |

  BPM within 0.0001 and the first downbeat within 0.1 ms on all five (the brief allowed 0.01 BPM / 2 ms). The dumps
  are in `C:\Users\Harry\pulse_dump` (decoded music: never commit them).
- **Harry's library after the VERSION 7 re-analysis** (14 Nov, 28 tracks): grid_source pulse 28, clubcraft 0,
  disagreements 0; tempo flag 0, bar-line flag 2 (#58 I See You 35 %, #51 Coming Back For More 47 %).
- **174 BPM synthetic (24 Nov):** `pulse_cross_check_chooses_the_grid` used to expect PULSE001 to lock 3:4 on the 174 BPM
  synthetic signal and record a disagreement. PULSE001 finds no steady grid there (pulse_cli agrees: raw 180.6 BPM,
  on_grid 0.25), so the test now expects ClubCraft's grid and tempo with no Pulse diagnostics and no disagreement. The
  3:4 rule itself is covered by `choose_grid_cross_check_rules` (made-up PULSE001 results).

## Models (1 Dec 2026)
- `src/models.rs`: each bundled file is looked for in every bundle folder (next to the exe, the app's Resources, the checkout's `models/`).
  `models/manifest.json` in git pins `htdemucs.onnx` as published in release `models-htdemucs-1` (URL, size, SHA-256); CI rewrites it
  for its own export. The download goes through `<name>.part`, continues a part file with an HTTP Range request, and renames only
  when the hash matches. `cargo test the_pinned_stems_model -- --ignored` fetches the real file (174 MB).
- `src/modelcheck.rs` (Settings > Models > Check, `/api/models/diagnostics`): runs htdemucs, the mood embedding, NEEDLE001, PULSE001,
  MAP001 and RoFormer on 20 s of generated music through the job code, with no fallback, and keeps the backend, the time and the
  full error. A model counts as working only after this.
- `tests/fixtures/needle/mix.f32` and `stems.f16` (4 s of a MUSDB18-HQ song) are not in git: copy them from the NEEDLE001 package;
  `needle::tests::matches_pytorch` says it was skipped without them.

## Card format decisions
- Audio goes on the card as **16-bit PCM**: WAV by default, AIFF as a setting (`export_audio`), at 44.1 or
  48 kHz (other rates resampled), made from the same decode the analysis used (src/pcm.rs; task 1.9, 21 Nov:
  the deck's engine plays PCM only). The PDB path, file size, rate and bit depth are those of that file, and so
  are the paths in the ANLZ files, the hints and stems.json. A 16-bit source is written bit for bit; anything
  else is dithered to 16 bit. The originals in the library are never touched.
- Only a track too long for a 4 GB WAV / AIFF (about 6 h 45 min at 44.1 kHz) is copied as it is, with a note
  in the export plan. The old "Convert for the deck" FLAC copies are gone (copies already made stay in
  `converted/` in the data folder, unused).
- Stems: see docs/STEMS_FORMAT.md (8-ch interleaved, data at byte 4096, timed in seconds).

## Not verified / known gaps (priority order)
1. **Keys unconfirmed** on real tracks: tests/known_tracks.json holds ClubCraft's keys; confirm them.
2. **Signing set up, not yet used**: CI signs Windows (Artifact Signing) and macOS (Developer ID +
   notarisation) as soon as the secrets exist (docs/RELEASING.md); until then SmartScreen and Gatekeeper warn.
3. **CI only partly proven**: every GitHub run so far was cancelled. The last one (2026-11-10, run
   42814706215) passed tests and built installers on Windows and Linux; the Intel Mac failed making
   CoreML (no PyTorch for Intel Macs) and macos-14 never started (retired). Both are fixed in
   build.yml (a `coreml` job on Apple Silicon, macos-15), along with signing and a draft release
   on tags; that version is actionlint-clean but hasn't run. Windows was also verified locally and
   in Windows Sandbox; macOS on `brain` over SSH (window never opened by a person).
4. **"Add to the existing library"** (merging into a rekordbox export we didn't write) isn't built;
   such drives are refused (src/export/usb.rs foreign_library, test with a real rekordbox export).
5. **Done**: files and folders dragged from Explorer/Finder onto the window are imported (main.rs
   DragDrop -> ui/app.js dkprpDrop); tracks are dragged onto playlists with the pointer instead.
6. CDJ compatibility of export.pdb untested on hardware (data pages only). rekordcrate and the deck firmware's parser read it.
7. Stems are hard-clipped at 16-bit (~0.01 % of drum samples on brickwalled masters).
8. **Done**: export removes what an earlier export left on the drive that this one no longer has.
9. Deck side not built: POCKETDECK/ reading, file upload (docs/SYNC_OPTIONS.md), cue import
   (docs/DECK_CUE_IMPORT.md: re-exports orphan cues edited on the deck until that exists).

Stems speed: Windows DirectML ~10 s per 4:38 track (vendored ClubCraft fix, see
vendor/clubcraft/README-VENDORED.md), Mac CoreML ~29 s, CPU fallback ~41 s (PC) / ~100 s (M-series).
Practice player: the app plays through Watershed's engine (vendor/watershed, see its README-VENDORED.md) in the
server process: `src/player.rs` (one thread owns the audio stream), `/api/player/*`, `ui/player.js` (an object that looks
like an `<audio>` element, so WaveSurfer is unchanged) and `ui/practice.js` (the panel). When no output device opens the
page's own `<audio>` is used. Tempo and pitch run on CLAMP001, DECK001's own engine (formerly deck-stretch; `vendor/deck-stretch`,
a Rust crate around the C engine, from the deck-stretch repository's `rust/deck-stretch`), so the key shift is heard as the deck
plays it; the engine falls back to Signalsmith below 50 % tempo, beyond ±12 semitones and with the vocal options on
(`engine` in `/api/player/set`, "deck" or "signalsmith"; README-VENDORED.md change 6). `POCKET_PREP_NULL_AUDIO=1` runs
the engine with no sound card (tests, CI). Needs ALSA dev
headers (`libasound2-dev`) and libclang to build on Linux. NOT verified with a real sound card or on Windows / macOS:
the audio path is tested with the null driver only.
## Stems engines (15 Nov 2026)
| Engine | Setting | When to use | Runs on |
|---|---|---|---|
| htdemucs (default) | `demucs` | best quality for the deck's four stems | DirectML (GPU) / CoreML / CPU; 174 MB model, downloaded once |
| BS-RoFormer SW | `roformer` | six stems for the practice mixer; falls back to htdemucs if it can't start | GPU (Vulkan / Metal); 350 MB, optional download |
| NEEDLE001 | `needle` | fast stems with nothing to download, and exactly the stems the deck makes (same C++, same weights) | CPU, built in (8.8 MB) |

- **NEEDLE001's numbers (package MANIFEST):** SDR over the four stems, MUSDB18-HQ test 5.76 dB (drums 7.00 / bass 5.06 /
  other 4.48 / vocals 6.52) against htdemucs_ft 8.98 dB, so about 3 dB less clean; MoisesDB test 6.97 dB. Weak spot: fast
  hi-hats (2.7 % of hat hits on house tracks lose their attack). Kick and bass are its strongest stems.
- **Which model made a track's stems:** `tracks.stems_model` (htdemucs, BS-RoFormer SW, NEEDLE001; htdemucs when RoFormer
  fell back; NULL for stems made before 15 Nov). Shown in the ready ring ("made with NEEDLE001"). Not written into the FLAC
  (the deck doesn't read it); the stems file format is unchanged.
- **native/needle is copied from the Needle package; replace, never edit; check the MD5s** in `native/needle/MANIFEST.md`.
  `.gitattributes` keeps the firmware files' bytes.
- **Measured on this PC (15 Nov, `needle_vs_demucs_on_library`, in memory, nothing written):**

  | Track id | Style (mood) | Length | NEEDLE001 time | speed | htdemucs time | speed | DKPRP stem check (both) |
  |---|---|---|---|---|---|---|---|
  | 1 | pop | 4:14 | 25.2 s | 10.1x | 14.0 s | 18.2x | good / good |
  | 7 | deep | 4:38 | 26.2 s | 10.6x | 9.9 s | 28.1x | good / good |
  | 46 | melodic | 9:14 | 51.6 s | 10.7x | 19.5 s | 28.4x | good / good |

  NEEDLE001 runs about 10x real time on the CPU (faster than the package's 5-7x estimate; 4 threads there, cores - 1
  here). htdemucs is faster still on this PC because DirectML runs it on the GPU (3080 Ti); on a CPU-only machine it
  is about 6x (41 s for 4:38). DKPRP's own stem check grades all six "good": it catches broken separations (clipping,
  silent or leaking stems), not the 3 dB quality gap, so judge Needle by ear.

RoFormer stems engine (optional, Settings -> Stems -> Engine): Watershed's BS-RoFormer SW on burn + wgpu
(vendor/watershed `roformer` + `separation`), `src/roformer.rs`, cargo feature `roformer` (default on; `--no-default-features`
drops it). 6 stems; the deck's file folds guitar and piano into "other" and `<id>.extra.flac` keeps other / guitar / piano apart
for the practice mixer. Needs a GPU with Vulkan (Windows, Linux) or Metal (macOS); the 700 MB checkpoint (no licence declared,
never bundled) is fetched from Hugging Face by Settings, hash-checked and converted to a 350 MB f16 file. Cost: the release
binary is about 87 MB instead of 39 MB (burn + wgpu + unwinding, see Cargo.toml: `panic = "abort"` had to go because GPU
failures arrive as panics). VERIFIED here: download, SHA-256, conversion, the tiny model through the Vulkan path (software
device), fallback to htdemucs, the app surviving a GPU failure. VERIFIED on a real GPU (1 Dec 2026, Windows, this PC's NVIDIA card through Vulkan): the 700 MB download, hash check and conversion, the model check (20 s in 8.3 s with loading), and a whole 4:38 track in 36 s with DKPRP's stem check "good" and the six-stem `.extra.flac` written. NOT verified: macOS (Metal).
Windows installer: was ~301 MB (215 MB offline WebView2 runtime + 174 MB model); 0.6 ships the 2 MB
WebView2 bootstrapper and fetches the model on request, with fat LTO and stripped symbols (see
docs/DECK001_PRODUCT_SPEC.md §6 for the plan and what each step saved).

## Format notes worth keeping
- PDB: little-endian, 4096-byte pages, 0x28-byte page header. Row slots grow backwards from the page
  end in groups of 16: [offsets...][present bitmask u16][u16 0]. Track row: 0x5E fixed bytes + 21
  string offsets (14 anlz path, 17 title, 19 filename, 20 file path). Artist row: subtype 0x60, name
  offset byte at +9. Album: subtype 0x80, name offset byte at +21. Key row: id, id, name.
- DeviceSQL strings: short ASCII = ((len+1)<<1)|1, then the bytes; long ASCII = 0x40 + u16 len + pad;
  UTF-16LE = 0x90 + u16 len + pad.
- ANLZ: big-endian. PMAI header size 28, and its segment size = whole file. The deck firmware walks sections and
  rejects any trailing bytes. PWV3 needs entry size 1, count = data length, marker 0x00960000.
  PWV4 = 6-byte entries; the firmware reads [0] as height and [3..5] as colour.
- Demucs ONNX: inputs/outputs are normalised outside the graph (DirectML bug, and it keeps the graph
  simple). Segment 343980 samples, 25 % overlap, triangular weights, no random shift.

## Conventions
Follow Harry's design notes: utilitarian (gov.uk-like), Tallgeese greys, Hot Coral accent only,
#ff5454 for alerts only, destructive actions in outlined oxblood, light and dark modes, actions
appear in context, undo instead of confirmation dialogs (except flashing firmware), every job shows
queued, then running, then done, and the app must work offline.
