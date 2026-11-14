# CLAMP // 001 in the practice player

The practice player plays tempo and key through **CLAMP // 001**, DECK001's own time-stretch engine (formerly called
deck-stretch; the code, the crate and the API keep that name), so the key shift you set for a track (and any practice
transposition) sounds here the way the deck will play it with CLAMP // 001 as its keylock engine. Signalsmith Stretch, the engine the player had before, stays in as a fallback and as a choice.

## How it behaves

- **Engine** (Practice, Tempo and key): "CLAMP // 001" by default, or "Signalsmith". `POST /api/player/set` takes
  `{"engine": "deck"}` or `{"engine": "signalsmith"}`; the snapshot has `engine` (asked for) and `deck_engine_active`
  (playing now). The choice lasts until the app quits.
- **Fallback**: CLAMP // 001 runs at 50-200 % tempo and up to ±12 semitones (key shift plus practice transposition),
  with no formant correction or tonality limit. Outside that, or with "Vocal keeps its formants" on, the audio callback
  switches to Signalsmith by itself, and back when the settings return to the deck's range. The panel says so.
- **Switching** re-seeks the new engine at the position being heard. Into CLAMP // 001 there is no dip (its start
  renders the latency away, as the deck does); into Signalsmith there is the same short dip as any Signalsmith seek
  (about 30 ms). No allocation in the audio callback: three instances of each engine exist from the start.
- **Pitch**: a steady tone lands within 1 cent at any shift from −12 to +12 (Signalsmith's default preset is up to
  about 30 cents off on low notes). Tempo, loops, the click and the reported position work as before (the stretch
  tests run once per engine).
- **Cost**: CLAMP // 001 is the cheaper engine (0.57 % of one PC core per stereo stream at DJ rates, Signalsmith
  0.90 %; measured in the deck-stretch repository's shootout). Memory: about 1 MB per instance, three instances.
- **Window**: CLAMP // 001 uses a fixed 4096-sample window (85 ms at 48 kHz, 93 ms at 44.1 kHz): at the device's
  sample rate it is the same window, in samples, as on the deck.

## Where the code is

| path | what |
|---|---|
| `vendor/deck-stretch/` | the engine as a Rust crate: the C engine (`csrc/`, from the deck-stretch repository) built with `cc`, and a safe wrapper (`src/lib.rs`). See its README. |
| `vendor/watershed/crates/audio/src/stretch.rs` | `StretchEngine`, both engines per bus, `set_engine`, the deck seek (`plan_start` + `start`) |
| `vendor/watershed/crates/audio/src/engine.rs` | `Engine::set_stretch_engine`, `deck_engine_active`; the per-callback choice and fallback |
| `src/player.rs`, `src/server.rs` | the `engine` setting and snapshot fields |
| `ui/practice.js` | the Engine row and the fallback note |

## Updating the engine

The crate's copy of the engine comes from the deck-stretch repository (`rust/deck-stretch`; `rust/sync.py` there copies
and checks it, `SOURCES.txt` names the commit). To update: copy that folder over `vendor/deck-stretch`, then run
`cargo test --release` in `vendor/deck-stretch` and in `vendor/watershed/crates/audio`.
