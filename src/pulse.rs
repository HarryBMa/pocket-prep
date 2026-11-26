//! Pulse: the beat and downbeat tracker that the DECK001 firmware runs (model PULSE001, firmware patch 2.2.134h2).
//!
//! The C++ lives in `native/pulse/` (copies of the firmware's files, which must stay byte-identical to it:
//! see `native/pulse/MANIFEST.md`), and `pulse_ffi.cpp` gives it a plain C ABI. This module is the safe
//! wrapper: it interleaves the stereo audio, calls Pulse, and returns a grid only when Pulse says the tempo is
//! steady. Because the grid comes from the same code and weights as the deck, a prepared stick carries the grid
//! the deck would compute for the same track.
//!
//! Two numbers Pulse measures predict a fault on tracks it was never trained on, so they are turned into
//! chances here (`tempo_doubt`, `bar_doubt` v1); the UI shows the tempo one. DKPRP's `bar_doubt` is v2 from the shared
//! code (`grid_v2`, contract 0.1 §6), not `PulseGrid::bar_doubt` below, which stays for comparisons. Their formulas were
//! fitted for PULSE001 (see `claude/DECK001_pulse_retrain_phase_confidence.md`, section 2b): change the weights,
//! refit the formulas.
use std::os::raw::{c_double, c_int};

/// The Pulse model in `native/pulse/pulse_weights.h` (the first production model; training run p13_w24_l6_p4bal).
/// Record it with every analysis so a later model change can find the grids made with this one.
pub const MODEL: &str = "PULSE001";

/// Snap a fitted tempo to a whole BPM when it is within this distance (same as the firmware).
pub const INTEGER_SNAP_BPM: f64 = 0.02;

/// Mirror of `PulseOptionsC` in `native/pulse/pulse_ffi.cpp`. Field order and types must match exactly.
#[repr(C)]
struct PulseOptionsC {
    threads: c_int,
    double_time_rule: c_int,
    refine_phase: c_int,
    reserved: c_int,
    snap_bpm: c_double,
    max_seconds: c_double,
}

/// Mirror of `PulseGridC2` in `native/pulse/pulse_ffi.cpp`. Field order and types must match exactly.
#[repr(C)]
#[derive(Default)]
struct PulseGridC2 {
    ok: c_int,
    steady: c_int,
    integer_tempo: c_int,
    beat_peaks: c_int,
    halved: c_int,
    phase_beats: c_int,
    phase_moved: c_int,
    reserved: c_int,
    bpm: c_double,
    raw_bpm: c_double,
    first_downbeat_s: c_double,
    bar_share: c_double,
    on_grid: c_double,
    analysed_s: c_double,
    beat_parity: c_double,
    grid_activation: c_double,
    bar_vote_margin: c_double,
    phase_offset_s: c_double,
    phase_spread_s: c_double,
    phase_shift_s: c_double,
}

extern "C" {
    fn pulse_grid_analyze(interleaved: *const f32, frames: usize, channels: c_int, rate: c_int,
                          options: *const PulseOptionsC, tempo_maps: c_int) -> *mut std::os::raw::c_char;
    fn pulse_grid_free(s: *mut std::os::raw::c_char);
    fn pulse_abi_version() -> c_int;
    fn pulse_analyze2(
        interleaved: *const f32,
        frames: usize,
        channels: c_int,
        rate: c_int,
        options: *const PulseOptionsC,
        out: *mut PulseGridC2,
    ) -> c_int;
}

/// How to run Pulse. `Default` is exactly what the deck does (firmware 2.2.134h2 with its defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseOptions {
    /// Worker threads; 0 = cores - 1, at most 3. Pass 1 when several analyses already run at once.
    pub threads: i32,
    /// Halve a grid whose every other beat is weak (the deck's double-time rule). Keep it on: PULSE001 relies on it.
    pub double_time_rule: bool,
    /// Move the grid a few ms onto the drum hits (the deck's DECK001_PULSE_PHASE switch, off by default there).
    pub refine_phase: bool,
    /// Whole-BPM snap window (0.0 = off).
    pub snap_bpm: f64,
}

impl Default for PulseOptions {
    fn default() -> Self {
        Self { threads: 0, double_time_rule: true, refine_phase: false, snap_bpm: INTEGER_SNAP_BPM }
    }
}

/// A grid found by Pulse. `bpm` is a whole number when the tempo snapped to one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseGrid {
    /// Grid tempo in BPM (whole when `integer_tempo`).
    pub bpm: f64,
    /// The fitted tempo before any snap.
    pub raw_bpm: f64,
    /// A beat on the grid, in seconds from the start. It is the bar line (beat 1) when downbeats are clear.
    pub first_downbeat_s: f64,
    /// Share of detected downbeats that fall on the chosen bar position (0..1).
    pub bar_share: f64,
    /// Share of beat peaks within 35 ms of the grid (0..1). The firmware's confidence; it does NOT predict faults.
    pub on_grid: f64,
    pub beat_peaks: i32,
    pub analysed_s: f64,
    pub integer_tempo: bool,
    /// The double-time rule halved this grid (Pulse first saw twice this tempo).
    pub halved: bool,
    /// Weaker half of the grid beats / stronger half (the double-time rule's number).
    pub beat_parity: f64,
    /// Mean beat activation at the grid beats (0..1). Low means the tempo may be wrong (see `tempo_doubt`).
    pub grid_activation: f64,
    /// Bar-vote margin (0..1). Low means the bar line may be wrong (see `bar_doubt`).
    pub bar_vote_margin: f64,
    /// Phase stage (only with `refine_phase`): drum hits against the grid, s (+ = later), their spread, s,
    /// beats measured, and what was added to `first_downbeat_s` (0 when the track was left alone).
    pub phase_offset_s: f64,
    pub phase_spread_s: f64,
    pub phase_beats: i32,
    pub phase_shift_s: f64,
}

impl PulseGrid {
    /// Chance (0..1) that the tempo is wrong (usually double or half time), from `grid_activation`.
    /// PULSE001, fitted on 416 mixed-genre tracks, tested on 241 tracks no Pulse model trained on: AUC 0.90.
    /// Reliability there: predicted 0-10 % -> 0.7 % wrong, 10-20 % -> 11.5 %, 20-35 % -> 20.8 %, 50-70 % -> 75 %.
    pub fn tempo_doubt(&self) -> f64 {
        logistic(7.578 - 11.368 * self.grid_activation)
    }

    /// Chance (0..1) that the bar line (beat 1) is wrong, from `bar_vote_margin`.
    /// PULSE001, 193 hand-labelled DJ tracks (Raveform test), 5-fold cross-fitted: AUC 0.78 (raw margin 0.84).
    pub fn bar_doubt(&self) -> f64 {
        logistic(0.757 - 3.781 * self.bar_vote_margin)
    }
}

fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// The C++ side's ABI version (5 for this package: 2, the grid sidecar functions, MAP001, the one-press choices).
/// `analyse` needs at least 2.
pub fn abi_version() -> i32 {
    // SAFETY: no arguments, returns a plain int.
    unsafe { pulse_abi_version() }
}

/// Run Pulse on stereo audio at `rate` Hz with the deck's settings. `threads` 0 means "cores - 1" (at most 3);
/// the caller passes 1 when several analyses already run at once.
///
/// Returns `None` unless Pulse found a grid and the tempo is steady, so the caller can fall back to another grid.
pub fn analyse(left: &[f32], right: &[f32], rate: u32, threads: i32) -> Option<PulseGrid> {
    analyse_with(left, right, rate, PulseOptions { threads, ..PulseOptions::default() })
}

/// Pulse on the audio, then the shared code's grid (contract 0.1 sidecar, `pulse_grid_analyze`, constant grids only,
/// as DKPRP writes them): the source of `bar_doubt` v2 and of the bar-line alternative (`downbeat_alt`,
/// `downbeat_alt_gap`, `downbeat_alt_for`), which the shared code computes from the downbeat evidence on the
/// finished grid. The deck's settings, as `analyse`. None: no steady grid.
pub fn grid_v2(left: &[f32], right: &[f32], rate: u32, threads: i32) -> Option<serde_json::Value> {
    if left.is_empty() || left.len() != right.len() || rate == 0 || abi_version() < 3 {
        return None;
    }
    let o = PulseOptions { threads, ..PulseOptions::default() };
    let mut interleaved = Vec::with_capacity(left.len() * 2);
    for (l, r) in left.iter().zip(right) {
        interleaved.push(*l);
        interleaved.push(*r);
    }
    let opts = PulseOptionsC { threads: o.threads, double_time_rule: o.double_time_rule as c_int, refine_phase: o.refine_phase as c_int,
                               reserved: 0, snap_bpm: o.snap_bpm, max_seconds: 0.0 };
    // SAFETY: `interleaved` holds `frames * 2` samples and outlives the call; the result is NUL-terminated or null
    // and freed once with the library's own free.
    let p = unsafe { pulse_grid_analyze(interleaved.as_ptr(), left.len(), 2, rate as c_int, &opts, 0) };
    if p.is_null() {
        return None;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { pulse_grid_free(p) };
    serde_json::from_str(&s).ok()
}

/// As `analyse`, with every option given.
pub fn analyse_with(left: &[f32], right: &[f32], rate: u32, o: PulseOptions) -> Option<PulseGrid> {
    if left.is_empty() || left.len() != right.len() || rate == 0 || abi_version() < 2 {
        return None;
    }
    let mut interleaved = Vec::with_capacity(left.len() * 2);
    for (l, r) in left.iter().zip(right) {
        interleaved.push(*l);
        interleaved.push(*r);
    }
    let opts = PulseOptionsC {
        threads: o.threads,
        double_time_rule: o.double_time_rule as c_int,
        refine_phase: o.refine_phase as c_int,
        reserved: 0,
        snap_bpm: o.snap_bpm,
        max_seconds: 0.0,
    };
    let mut out = PulseGridC2::default();
    // SAFETY: `interleaved` holds `frames * 2` samples and outlives the call; `opts` and `out` are valid
    // structs with the layout the C side expects. The C side catches all exceptions.
    let steady = unsafe { pulse_analyze2(interleaved.as_ptr(), left.len(), 2, rate as c_int, &opts, &mut out) };
    if steady != 1 || out.ok != 1 || out.steady != 1 {
        return None;
    }
    Some(PulseGrid {
        bpm: out.bpm,
        raw_bpm: out.raw_bpm,
        first_downbeat_s: out.first_downbeat_s,
        bar_share: out.bar_share,
        on_grid: out.on_grid,
        beat_peaks: out.beat_peaks,
        analysed_s: out.analysed_s,
        integer_tempo: out.integer_tempo == 1,
        halved: out.halved == 1,
        beat_parity: out.beat_parity,
        grid_activation: out.grid_activation,
        bar_vote_margin: out.bar_vote_margin,
        phase_offset_s: out.phase_offset_s,
        phase_spread_s: out.phase_spread_s,
        phase_beats: out.phase_beats,
        phase_shift_s: out.phase_shift_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// A 128 BPM click track at 22.05 kHz, 20 s, with beat 1 louder, a hi-hat-like tick off the beat and a bass
    /// line that changes every bar (the same formula as the firmware's and the tools' test signal).
    fn synthetic_128_bpm() -> Vec<f32> {
        let rate = 22050.0;
        let beat = 60.0 / 128.0;
        let n = (rate * 20.0) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / rate;
                let tb = t % beat;
                let one = ((t / beat).floor() as i64).rem_euclid(4) == 0;
                let off = (t + beat / 2.0) % beat;
                let bar = ((t / (4.0 * beat)).floor() as i64).rem_euclid(4);
                let x = (2.0 * PI * 55.0 * tb).sin() * (-tb / 0.12).exp() * if one { 0.8 } else { 0.55 }
                    + 0.15 * (2.0 * PI * 8000.0 * off).sin() * (-off / 0.015).exp()
                    + 0.25 * (2.0 * PI * 55.0 * 2f64.powf(bar as f64 * 3.0 / 12.0) * t).sin();
                x as f32
            })
            .collect()
    }

    #[test]
    fn abi_is_2() {
        assert!(abi_version() >= 2);
        assert_eq!(MODEL, "PULSE001");
    }

    #[test]
    fn finds_128_bpm_and_the_bar_line_on_the_synthetic_signal() {
        let x = synthetic_128_bpm();
        let g = analyse(&x, &x, 22050, 1).expect("Pulse should find a steady grid");
        assert!((g.bpm - 128.0).abs() < 0.05, "bpm {}", g.bpm);
        let bar = 4.0 * 60.0 / 128.0;
        let r = g.first_downbeat_s.rem_euclid(bar);
        let off = r.min(bar - r);
        assert!(off <= 0.020, "first downbeat {} s is {} s off a bar line", g.first_downbeat_s, off);
        assert!(!g.halved, "a clean 128 BPM click track is not double time");
        assert!(g.grid_activation > 0.5 && g.bar_vote_margin > 0.3, "{g:?}");
        assert!(g.tempo_doubt() < 0.2 && g.bar_doubt() < 0.2, "tempo {} bar {}", g.tempo_doubt(), g.bar_doubt());
        assert_eq!(g.phase_beats, 0, "the phase stage is off by default");
    }

    #[test]
    fn phase_stage_runs_when_asked() {
        let x = synthetic_128_bpm();
        let o = PulseOptions { threads: 1, refine_phase: true, ..PulseOptions::default() };
        let g = analyse_with(&x, &x, 22050, o).expect("steady grid");
        assert!(g.phase_beats >= 8, "{g:?}");
        assert!(g.phase_shift_s.abs() < 0.010, "moved {} s", g.phase_shift_s);
    }

    #[test]
    fn doubts_follow_their_numbers() {
        let mut g = analyse(&synthetic_128_bpm(), &synthetic_128_bpm(), 22050, 1).unwrap();
        g.grid_activation = 0.3;
        g.bar_vote_margin = 0.0;
        assert!(g.tempo_doubt() > 0.9 && g.bar_doubt() > 0.6, "tempo {} bar {}", g.tempo_doubt(), g.bar_doubt());
    }

    #[test]
    fn rejects_empty_and_mismatched_input() {
        assert!(analyse(&[], &[], 22050, 1).is_none());
        assert!(analyse(&[0.0; 10], &[0.0; 9], 22050, 1).is_none());
        assert!(analyse(&[0.0; 10], &[0.0; 10], 0, 1).is_none());
    }

    /// Real library tracks for the comparison with the deck's `pulse_cli` (DKPRP only: needs the library database and
    /// the decoder; the dumps are decoded music, never commit them). Writes each track as interleaved float32 (what
    /// `pulse_cli` reads) and prints DKPRP's Pulse result with the whole-BPM snap off, because `pulse_cli` does not snap:
    ///   PULSE_DUMP_DIR=<folder> PULSE_DUMP_N=5 cargo test --release -- --ignored dump_library_for_pulse_cli --nocapture
    /// Then per file: pulse_cli.exe <id>.f32 <rate> 3 0 1 0
    #[test]
    #[ignore]
    fn dump_library_for_pulse_cli() {
        let dir = std::path::PathBuf::from(std::env::var("PULSE_DUMP_DIR").expect("set PULSE_DUMP_DIR"));
        let n: i64 = std::env::var("PULSE_DUMP_N").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        std::fs::create_dir_all(&dir).unwrap();
        // The analysis test's 174 BPM synthetic track (no copyright): what does the deck's Pulse make of it?
        let y = crate::testaudio::music(44100, 60.0, 174.0, 0.1, crate::testaudio::A_MINOR);
        let synth: Vec<u8> = y.iter().flat_map(|v| { let b = v.to_le_bytes(); [b, b].concat() }).collect();
        std::fs::write(dir.join("synthetic_174.f32"), synth).unwrap();
        let rows = crate::db::query(
            "SELECT id, title, path FROM tracks WHERE deleted=0 AND analysed_at IS NOT NULL ORDER BY id LIMIT ?",
            &[serde_json::json!(n)],
        )
        .unwrap();
        for r in rows {
            let id = r["id"].as_i64().unwrap();
            let path = r["path"].as_str().unwrap_or("");
            let audio = match clubcraft_audio::decode::decode_native(std::path::Path::new(path)) {
                Ok(a) => a,
                Err(e) => {
                    println!("{id}\tSKIP\t{e:?}");
                    continue;
                }
            };
            let mut bytes = Vec::with_capacity(audio.left.len() * 8);
            for (l, rr) in audio.left.iter().zip(&audio.right) {
                bytes.extend_from_slice(&l.to_le_bytes());
                bytes.extend_from_slice(&rr.to_le_bytes());
            }
            let file = dir.join(format!("{id}.f32"));
            std::fs::write(&file, &bytes).unwrap_or_else(|e| panic!("write {}: {e}", file.display()));
            let t = std::time::Instant::now();
            let g = analyse_with(&audio.left, &audio.right, audio.sample_rate, PulseOptions { snap_bpm: 0.0, ..PulseOptions::default() });
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            match g {
                Some(g) => println!("DUMP\t{id}\t{}\t{}\t{:.4}\t{:.4}\t{ms:.0}\t{}", audio.sample_rate, file.display(), g.bpm, g.first_downbeat_s,
                                    r["title"].as_str().unwrap_or("")),
                None => println!("DUMP\t{id}\t{}\t{}\tnone\tnone\t{ms:.0}\t{}", audio.sample_rate, file.display(), r["title"].as_str().unwrap_or("")),
            }
        }
    }
}
