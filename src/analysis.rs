//! Track analysis: tempo and beat grid, key, energy, sections, auto cues and waveforms.
//!
//! Everything a player needs so it doesn't have to analyse the track itself.
//! Results are saved as JSON per track in the analysis folder (same format as
//! the old Python app, plus sections and loudness); the export step turns them
//! into rekordbox ANLZ files.
//!
//! The musical analysis is ClubCraft's `clubcraft-analysis` crate (MIT OR Apache-2.0):
//! beat grid within 0.05 BPM / 5 ms on its 135-track reference set, EDM-tuned key
//! profiles, EBU R128 loudness, energy, sections and beat-snapped hot cues. When the
//! track has stems they are passed in, which makes beats, key and sections more robust.
//! This file keeps only what is specific to the deck: the rekordbox waveform formats,
//! and mapping ClubCraft's results to our analysis JSON and cue slots.
//!
//! The audio is analysed at its own sample rate, never resampled. Every result is
//! in real time (ms, or 150 waveform columns per second).

use anyhow::{anyhow, Result};
use base64::Engine;
use clubcraft_analysis::{AnalyzeOptions, StemsRef};
use clubcraft_audio::AudioBuffer;
use clubcraft_core::SectionKind;
use rusqlite::params;
use serde_json::{json, Value};

use crate::{config, db, mood, stems};

pub const COLS_PER_S: f64 = 150.0;
/// Bump when results change; older analyses are redone at startup (3 = ClubCraft + phrase cues,
/// 4 = mood features, 5 = mix-in / mix-out points, 6 = stem activity per section for the transition check,
/// 7 = Pulse grid (p13) with the ClubCraft cross-check).
pub const VERSION: i64 = 7;

pub fn load_analysis(track_id: i64) -> Option<Value> {
    let text = std::fs::read_to_string(config::analysis_dir().join(format!("{track_id}.json"))).ok()?;
    serde_json::from_str(&text).ok()
}

/// Seconds of near silence at the start and at the end of a track: 100 ms windows of the mono mix, "near silence" being
/// more than 30 dB under the track's loud level (its 95th percentile). A club track starts and ends with sound; a long
/// stretch of nothing is dead air that the deck would play, and an autopilot mix would wait for.
pub fn quiet_edges(audio: &clubcraft_audio::decode::AudioBuffer) -> (f64, f64) {
    let win = (audio.sample_rate as usize / 10).max(1);
    let n = audio.left.len().min(audio.right.len()) / win;
    if n < 20 {
        return (0.0, 0.0);
    }
    let rms: Vec<f64> = (0..n).map(|i| {
        let e: f64 = (i * win..(i + 1) * win).map(|j| { let m = (audio.left[j] as f64 + audio.right[j] as f64) * 0.5; m * m }).sum();
        (e / win as f64).sqrt()
    }).collect();
    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let reference = sorted[n * 95 / 100];
    if reference < 1e-4 {
        return (0.0, 0.0);
    }
    let thr = reference * 0.0316;
    let first = rms.iter().position(|&v| v >= thr).unwrap_or(0);
    let last = rms.iter().rposition(|&v| v >= thr).unwrap_or(n - 1);
    (first as f64 * 0.1, (n - 1 - last) as f64 * 0.1)
}

/// Share of samples at full scale (|x| >= 0.999), as a percentage: a mastering that clips crackles on a club system,
/// and the deck's gain only makes it louder. 0.1 % is audible on peaks; 1 % is a brick.
pub fn clip_pct(audio: &clubcraft_audio::decode::AudioBuffer) -> f64 {
    let n = audio.left.len() + audio.right.len();
    if n == 0 { return 0.0; }
    let over = audio.left.iter().chain(&audio.right).filter(|x| x.abs() >= 0.999).count();
    (over as f64 * 100.0 / n as f64 * 1000.0).round() / 1000.0
}

/// Loudness, the near-silent start and end, and clipping for tracks analysed before they were measured (reads the
/// files again).
pub fn backfill_levels(h: &crate::jobs::Handle) -> Result<Value> {
    let ids: Vec<i64> = db::query("SELECT id FROM tracks WHERE deleted=0 AND analysed_at IS NOT NULL AND (lead_s IS NULL OR clip_pct IS NULL OR beats_per_bar IS NULL) ORDER BY id", &[])?
        .iter().filter_map(|r| r["id"].as_i64()).collect();
    let (mut done, mut failed) = (0, 0);
    for (i, id) in ids.iter().enumerate() {
        if h.cancelled() {
            break;
        }
        h.progress(i as f64 / ids.len().max(1) as f64, &format!("{} of {}", i + 1, ids.len()));
        let res = (|| -> Result<()> {
            let t = db::track(*id)?.ok_or_else(|| anyhow!("unknown track"))?;
            let audio = clubcraft_audio::decode::decode_native(std::path::Path::new(t["path"].as_str().unwrap_or("")))?;
            let (lead, tail) = quiet_edges(&audio);
            let lufs = load_analysis(*id).and_then(|a| a["loudness_lufs"].as_f64());
            let clip = clip_pct(&audio);
            // Beats per bar for analyses made before the meter check: measured now, written into the analysis too.
            let mut bpb: Option<i64> = t.get("beats_per_bar").and_then(Value::as_i64);
            if bpb.is_none() {
                if let Some(mut a) = load_analysis(*id) {
                    if a["beats_per_bar"].is_null() {
                        let mono: Vec<f32> = audio.left.iter().zip(&audio.right).map(|(l, r)| (l + r) / 2.0).collect();
                        let [_, lo, mid, hi] = band_envelopes(&mono, audio.sample_rate);
                        let m = crate::meter::detect(&lo, &mid, &hi, a["first_beat_ms"].as_f64().unwrap_or(0.0) / 1000.0, a["period_ms"].as_f64().unwrap_or(0.0) / 1000.0);
                        a["beats_per_bar"] = json!(m.beats_per_bar);
                        if m.beats_per_bar != 4 {
                            a["downbeat_index"] = json!(m.downbeat_index);
                            a["phrases"]["first_downbeat_ms"] = json!(a["first_beat_ms"].as_f64().unwrap_or(0.0) + m.downbeat_index as f64 * a["period_ms"].as_f64().unwrap_or(0.0));
                        }
                        std::fs::write(config::analysis_dir().join(format!("{id}.json")), a.to_string())?;
                    }
                    bpb = a["beats_per_bar"].as_i64();
                }
            }
            db::tx(|c| Ok(c.execute("UPDATE tracks SET lufs=?, lead_s=?, tail_s=?, clip_pct=?, beats_per_bar=COALESCE(beats_per_bar, ?) WHERE id=?", params![lufs, lead, tail, clip, bpb, id])?))?;
            Ok(())
        })();
        match res { Ok(()) => done += 1, Err(e) => { failed += 1; eprintln!("levels for track {id}: {e:#}"); } }
    }
    Ok(json!({"measured": done, "failed": failed}))
}

/// Edits of the analysed numbers (tempo, key, energy) from the library list or the track panel. The key is a Camelot
/// code ("8A") and its name follows from it; energy is 1 to 10; tempo is above 0. A value of null puts the analysed
/// value back. Every number you set is remembered in `edited`, so a re-analysis keeps it. Other fields are not touched.
pub fn apply_user_edits(track_id: i64, fields: &mut db::Row) -> Result<()> {
    let touched = ["bpm", "camelot", "energy", "beats_per_bar"].iter().any(|k| fields.contains_key(*k));
    if !touched {
        return Ok(());
    }
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("unknown track"))?;
    let mut edited: Vec<String> = t.get("edited").and_then(Value::as_str).and_then(|s| serde_json::from_str(s).ok()).unwrap_or_default();
    let analysed = load_analysis(track_id);
    let mut mark = |name: &str, on: bool| {
        edited.retain(|e| e != name);
        if on {
            edited.push(name.to_string());
        }
    };
    if let Some(v) = fields.get("energy").cloned() {
        match v.as_i64() {
            Some(n) if (1..=10).contains(&n) => { fields.insert("energy".into(), json!(n)); mark("energy", true); }
            _ if v.is_null() => { fields.insert("energy".into(), analysed.as_ref().map(|a| a["energy"].clone()).unwrap_or(Value::Null)); mark("energy", false); }
            _ => return Err(anyhow!("Energy is a whole number from 1 to 10")),
        }
    }
    if let Some(v) = fields.get("beats_per_bar").cloned() {
        match v.as_i64() {
            Some(n) if (2..=12).contains(&n) => { mark("beats_per_bar", true); }
            _ if v.is_null() => { fields.insert("beats_per_bar".into(), analysed.as_ref().map(|a| a["beats_per_bar"].clone()).unwrap_or(json!(4))); mark("beats_per_bar", false); }
            _ => return Err(anyhow!("Beats per bar is a whole number from 2 to 12")),
        }
    }
    if let Some(v) = fields.get("bpm").cloned() {
        match v.as_f64() {
            Some(b) if b > 0.0 && b < 400.0 => { fields.insert("bpm".into(), json!((b * 100.0).round() / 100.0)); mark("bpm", true); }
            _ if v.is_null() => { fields.insert("bpm".into(), analysed.as_ref().map(|a| a["bpm"].clone()).unwrap_or(Value::Null)); mark("bpm", false); }
            _ => return Err(anyhow!("Tempo is a number of BPM above 0")),
        }
    }
    if let Some(v) = fields.get("camelot").cloned() {
        if v.is_null() {
            fields.insert("camelot".into(), analysed.as_ref().map(|a| a["camelot"].clone()).unwrap_or(Value::Null));
            fields.insert("musical_key".into(), analysed.as_ref().map(|a| a["key"].clone()).unwrap_or(Value::Null));
            mark("key", false);
        } else {
            let k = v.as_str().and_then(clubcraft_core::Key::from_camelot).ok_or_else(|| anyhow!("Key is a Camelot code such as 8A or 5B"))?;
            fields.insert("camelot".into(), json!(k.camelot()));
            fields.insert("musical_key".into(), json!(k.name()));
            mark("key", true);
        }
    }
    fields.insert("edited".into(), json!(serde_json::to_string(&edited)?));
    Ok(())
}

pub fn waveform_bytes(a: &Value, name: &str) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD.decode(a["waveforms"][name].as_str().unwrap_or("")).unwrap_or_default()
}

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

/// numpy-style rounding (half to even), so results match the Python version.
fn rnd(x: f64) -> f64 {
    x.round_ties_even()
}

fn percentile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, f) = (pos.floor() as usize, pos.fract());
    if i + 1 < s.len() { s[i] * (1.0 - f) + s[i + 1] * f } else { s[i] }
}

fn mean(x: &[f64]) -> f64 {
    if x.is_empty() { 0.0 } else { x.iter().sum::<f64>() / x.len() as f64 }
}

// ── Band levels for the waveforms ────────────────────────────────────────────

/// One biquad section, direct form II transposed (as scipy's sosfilt).
struct Biquad { b: [f64; 3], a: [f64; 2], z: [f64; 2] }

impl Biquad {
    /// RBJ cookbook low/high-pass; two of these with the right Qs make a
    /// 4th-order Butterworth identical to scipy's butter(4, ..., output="sos").
    fn new(high: bool, f0: f64, q: f64, sr: f64) -> Self {
        let w = 2.0 * std::f64::consts::PI * f0 / sr;
        let (cw, alpha) = (w.cos(), w.sin() / (2.0 * q));
        let a0 = 1.0 + alpha;
        let b = if high { [(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0] } else { [(1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0] };
        Biquad { b: b.map(|v| v / a0), a: [-2.0 * cw / a0, (1.0 - alpha) / a0], z: [0.0; 2] }
    }

    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

fn butter4(x: &[f32], high: bool, f0: f64, sr: f64) -> Vec<f64> {
    let mut s = [Biquad::new(high, f0, 0.541_196_100_146_197, sr), Biquad::new(high, f0, 1.306_562_964_876_376_7, sr)];
    x.iter().map(|&v| { let a = s[0].run(v as f64); s[1].run(a) }).collect()
}

/// Sample index where waveform column i starts (columns are exactly 1/150 s).
fn col_start(i: usize, sr: u32) -> usize {
    (i as u64 * sr as u64 / COLS_PER_S as u64) as usize
}

/// Peak level and low/mid/high RMS for every 1/150 s column.
#[cfg(test)]
pub fn band_envelopes_pub(y: &[f32], sr: u32) -> [Vec<f64>; 4] { band_envelopes(y, sr) }
fn band_envelopes(y: &[f32], sr: u32) -> [Vec<f64>; 4] {
    let lo = butter4(y, false, 200.0, sr as f64);
    let hi = butter4(y, true, 2500.0, sr as f64);
    let n = (y.len() as u64 * 150 / sr as u64) as usize;
    let mut out: [Vec<f64>; 4] = Default::default();
    for i in 0..n {
        let (a, b) = (col_start(i, sr), col_start(i + 1, sr).min(y.len()));
        let len = (b - a).max(1) as f64;
        let (mut pk, mut sl, mut sm, mut sh) = (0.0f64, 0.0, 0.0, 0.0);
        for j in a..b {
            let v = y[j] as f64;
            let m = v - lo[j] - hi[j];
            pk = pk.max(v.abs());
            sl += lo[j] * lo[j];
            sm += m * m;
            sh += hi[j] * hi[j];
        }
        out[0].push(pk);
        out[1].push((sl / len).sqrt());
        out[2].push((sm / len).sqrt());
        out[3].push((sh / len).sqrt());
    }
    out
}

// ── Where the beat starts ────────────────────────────────────────────────────

/// Where the kick drum comes in, for the first-kick marker (suggest.rs): `{first_kick_ms, kicks_before, ticks_before}`.
///
/// A beat of the grid "carries a kick" when the low band (under 200 Hz) rises on it: the loudest 60 ms from the beat
/// are at least twice the mean level of the 70 ms before it, and at least 30 % of the track's usual on-beat level.
/// `first_kick_ms` is the first beat of the first run of eight such beats in a row (null: no such run).
/// `kicks_before` and `ticks_before` are the share of the beats before it that carry a kick, or the same kind of
/// rise in the high band (hats, percussion): the marker needs few kicks before it; the high band says whether the
/// intro is led by percussion or has no beat at all. `kicks_after`: the share of the 64 beats from it that carry a
/// kick (a kick that keeps going, or one that stops again). (Against the mean, not the quietest moment before the beat: a steady noisy band always has
/// a quiet moment, and would count as a beat.) `lo` and `hi` are the 150-per-second envelopes; the grid is the
/// analysis' own.
pub fn first_kick(lo: &[f64], hi: &[f64], first_beat_ms: f64, period_ms: f64) -> Value {
    if period_ms <= 0.0 || lo.len() < 30 {
        return json!({"first_kick_ms": null});
    }
    let col = |ms: f64| (ms / 1000.0 * COLS_PER_S as f64).round() as i64;
    let onset = |x: &[f64], ms: f64| -> (f64, bool) {
        let c = col(ms);
        let at = |a: i64, b: i64| -> &[f64] { &x[a.clamp(0, x.len() as i64) as usize..b.clamp(0, x.len() as i64) as usize] };
        let after = at(c - 1, c + 9).iter().cloned().fold(0.0, f64::max);
        let before = at(c - 12, c - 2);
        // Right at the start of the file there is nothing before the beat to rise from: the level decides.
        (after, before.is_empty() || after >= 2.0 * (before.iter().sum::<f64>() / before.len() as f64).max(1e-9))
    };
    let n = ((lo.len() as f64 / COLS_PER_S as f64 * 1000.0 - first_beat_ms) / period_ms).floor().max(0.0) as usize;
    let on_beats = |x: &[f64]| -> Vec<bool> {
        let b: Vec<(f64, bool)> = (0..n).map(|i| onset(x, first_beat_ms + i as f64 * period_ms)).collect();
        let usual = percentile(&b.iter().map(|b| b.0).collect::<Vec<_>>(), 75.0);
        b.iter().map(|b| b.1 && b.0 >= 0.3 * usual).collect()
    };
    let (kick, tick) = (on_beats(lo), on_beats(hi));
    let Some(i) = (0..n.saturating_sub(7)).find(|&i| kick[i..i + 8].iter().all(|k| *k)) else { return json!({"first_kick_ms": null}) };
    let share = |f: &dyn Fn(usize) -> bool| if i == 0 { 0.0 } else { (0..i).filter(|k| f(*k)).count() as f64 / i as f64 };
    // How steadily the kick keeps going once it is in: the share of the 64 beats from there that carry one.
    let after = &kick[i..(i + 64).min(n)];
    json!({"first_kick_ms": first_beat_ms + i as f64 * period_ms, "beats_before": i,
           "kicks_before": share(&|k| kick[k]), "ticks_before": share(&|k| tick[k]),
           "kicks_after": after.iter().filter(|k| **k).count() as f64 / after.len().max(1) as f64})
}

// ── Waveforms in rekordbox's formats ─────────────────────────────────────────

fn waveforms(peak: &[f64], lo: &[f64], mid: &[f64], hi: &[f64]) -> Value {
    if peak.is_empty() {
        return json!({"pwav": "", "pwv2": "", "pwv3": "", "pwv4": "", "pwv5": ""});
    }
    let r = percentile(peak, 99.5);
    let r = if r > 0.0 { r } else { 1.0 };
    let h: Vec<f64> = peak.iter().map(|p| (p / r).clamp(0.0, 1.0)).collect();
    let white: Vec<f64> = (0..h.len()).map(|i| (hi[i] / (lo[i] + mid[i] + hi[i] + 1e-9) * 2.0).clamp(0.0, 1.0)).collect();

    // PWV3: 1 byte per column, height 0-31, whiteness 0-7.
    let pwv3: Vec<u8> = (0..h.len()).map(|i| ((rnd(white[i] * 7.0) as u8) << 5) | rnd(h[i] * 31.0) as u8).collect();

    // PWV5: 2 bytes per column, RGB 3 bits each (bass=red, mids=green, highs=blue), height 5 bits.
    let mut pwv5 = Vec::with_capacity(h.len() * 2);
    for i in 0..h.len() {
        let m = lo[i].max(mid[i]).max(hi[i]) + 1e-9;
        let c = |x: f64| rnd(x / m * 7.0) as u16;
        let v = (c(lo[i]) << 13) | (c(mid[i]) << 10) | (c(hi[i]) << 7) | ((rnd(h[i] * 31.0) as u16) << 2);
        pwv5.extend_from_slice(&v.to_be_bytes());
    }

    // Column i of n covers [i·len/n, (i+1)·len/n), at least one value.
    let columns = |n: usize| -> Vec<std::ops::Range<usize>> {
        (0..n).map(|i| {
            let a = (i * h.len() / n).min(h.len() - 1);
            a..((i + 1) * h.len() / n).clamp(a + 1, h.len())
        }).collect()
    };
    let max_of = |x: &[f64], s: &std::ops::Range<usize>| x[s.clone()].iter().cloned().fold(0.0, f64::max);
    let pwav: Vec<u8> = columns(400).iter().map(|s| ((rnd(mean(&white[s.clone()]) * 7.0) as u8) << 5) | rnd(max_of(&h, s) * 31.0) as u8).collect();
    let pwv2: Vec<u8> = columns(100).iter().map(|s| rnd(max_of(&h, s) * 15.0) as u8).collect();

    // PWV4: 1200 columns × 6 bytes: height, height, 0, bass, mids, highs (0-127).
    let refs: Vec<f64> = [lo, mid, hi].iter().map(|x| { let p = percentile(x, 99.5); if p > 0.0 { p } else { 1.0 } }).collect();
    let mut pwv4 = vec![];
    for s in columns(1200) {
        let hh = rnd(max_of(&h, &s) * 127.0) as u8;
        pwv4.extend_from_slice(&[hh, hh, 0]);
        for (j, x) in [lo, mid, hi].iter().enumerate() {
            pwv4.push(rnd(max_of(x, &s) / refs[j] * 127.0).clamp(0.0, 127.0) as u8);
        }
    }
    json!({"pwav": b64(&pwav), "pwv2": b64(&pwv2), "pwv3": b64(&pwv3), "pwv4": b64(&pwv4), "pwv5": b64(&pwv5)})
}

/// The key after the track's `key_shift` (semitones): Camelot and name, e.g. ("8B", "Ab"). None when
/// there is no shift or no key. The deck plays the track shifted; the file and the rekordbox key stay as analysed.
pub fn shifted_key(camelot: Option<&str>, shift: i64) -> Option<(String, String)> {
    let k = clubcraft_core::Key::from_camelot(camelot?)?;
    if shift == 0 {
        return None;
    }
    let s = clubcraft_core::Key::new((k.tonic as i64 + shift).rem_euclid(12) as u8, k.minor);
    Some((s.camelot(), s.name()))
}

/// Adds `shifted_camelot` and `shifted_key` to a track row (null without a shift).
pub fn add_shifted_key(t: &mut crate::db::Row) {
    let s = shifted_key(t.get("camelot").and_then(Value::as_str), t.get("key_shift").and_then(Value::as_i64).unwrap_or(0));
    t.insert("shifted_camelot".into(), json!(s.as_ref().map(|s| &s.0)));
    t.insert("shifted_key".into(), json!(s.as_ref().map(|s| &s.1)));
}

/// The analysis grid with the user's nudge from the track row applied: `grid_offset_ms` moves
/// every beat (positive = later), `downbeat_shift` moves the bar start by whole beats (positive =
/// later). The result is normalised the way the analysis writes it: the first beat in
/// [0, period), and `downbeat_index` (0-3) the index of the first downbeat. Without a nudge the
/// analysis comes back unchanged.
///
/// A track with a grid file (grid.rs: a half / double / bar line fix was used) takes its grid from that file, and
/// the nudge counts from the values it had when the file was written.
pub fn user_grid(a: &Value, track: &db::Row) -> Value {
    let off = track.get("grid_offset_ms").and_then(Value::as_f64).unwrap_or(0.0);
    let shift = track.get("downbeat_shift").and_then(Value::as_i64).unwrap_or(0);
    let fixed = track.get("id").and_then(Value::as_i64).and_then(|id| crate::grid::onto(a, id));
    let (fixed, off, shift) = match fixed {
        Some((g, off0, shift0)) => (Some(g), off - off0, shift - shift0),
        None => (None, off, shift),
    };
    let a = fixed.as_ref().unwrap_or(a);
    let period = a["period_ms"].as_f64().unwrap_or(0.0);
    // Beats per bar: the track row has the DJ's choice (or the analysed one, copied there); the analysis has its own.
    let bpb = if fixed.is_some() { a["beats_per_bar"].as_i64() } else { track.get("beats_per_bar").and_then(Value::as_i64).or(a["beats_per_bar"].as_i64()) }
        .filter(|b| (2..=12).contains(b)).unwrap_or(4);
    let mut out = a.clone();
    out["beats_per_bar"] = json!(bpb);
    if (off == 0.0 && shift == 0) || period <= 0.0 {
        out["downbeat_index"] = json!(a["downbeat_index"].as_i64().unwrap_or(0).rem_euclid(bpb));
        return out;
    }
    // A nudge moves the grid off the analysis': the bar-line alternative is not renumbered here, so it is dropped
    // (contract 0.1 §6 P-b, K-C6). bar_doubt stays: the bar line it describes is the analysis' one.
    if out["grid_confidence"].is_object() {
        for k in ["downbeat_alt", "downbeat_alt_gap", "downbeat_alt_for"] {
            out["grid_confidence"][k] = Value::Null;
        }
    }
    let moved = a["first_beat_ms"].as_f64().unwrap_or(0.0) + off;
    let k = (moved / period).floor();                  // whole beats the first beat moved past 0
    out["first_beat_ms"] = json!(moved - k * period);
    out["downbeat_index"] = json!((a["downbeat_index"].as_i64().unwrap_or(0) + k as i64 + shift).rem_euclid(bpb));
    out
}

/// Every beat as (beat number 1-4, time in ms, bpm) for the ANLZ PQTZ section.
pub fn beats_from_grid(a: &Value) -> Vec<(u16, u32, f64)> {
    let (mut t, period, dur) = (a["first_beat_ms"].as_f64().unwrap_or(0.0), a["period_ms"].as_f64().unwrap_or(500.0), a["duration_ms"].as_f64().unwrap_or(0.0));
    let (down, bpm) = (a["downbeat_index"].as_i64().unwrap_or(0), a["bpm"].as_f64().unwrap_or(0.0));
    let bpb = a["beats_per_bar"].as_i64().filter(|b| *b >= 2).unwrap_or(4);
    let mut out = vec![];
    let mut i = 0i64;
    while t < dur && period > 0.0 {
        out.push(((i - down).rem_euclid(bpb) as u16 + 1, rnd(t) as u32, bpm));
        t += period;
        i += 1;
    }
    out
}

// ── ClubCraft analysis, mapped to our JSON ───────────────────────────────────

/// Automatic hot cues: A start, B first drop, C first breakdown after it, D outro.
/// Each sits on a phrase line (every 8 bars from the grid anchor, where ClubCraft's
/// sections start), and there is at most one per 16-bar phrase. When two land in
/// the same phrase the musical event beats "Start" (e.g. a drop at bar 8), otherwise
/// the earlier one in the list wins. Returns (slot 1-4, time in s, label).
pub fn auto_cues(sections: &[clubcraft_core::Section], g: &clubcraft_core::BeatGrid) -> Vec<(i64, f64, &'static str)> {
    let first_drop = sections.iter().find(|s| s.kind == SectionKind::Drop);
    let breakdown = first_drop.and_then(|d| sections.iter().find(|s| s.kind == SectionKind::Breakdown && s.start > d.start));
    let outro = sections.iter().find(|s| s.kind == SectionKind::Outro);
    let wanted = [(1, Some(g.downbeat), "Start"), (2, first_drop.map(|s| s.start), "Drop"),
                  (3, breakdown.map(|s| s.start), "Breakdown"), (4, outro.map(|s| s.start), "Outro")];
    let bar_of = |t: f64| (g.bar_at(t) / 8.0).round() as i64 * 8;          // nearest phrase line
    let mut taken: Vec<(i64, i64)> = vec![];                                   // (16-bar phrase, slot)
    // Musical events first, then Start, so Start gives way when it shares a phrase.
    for &(slot, t, _) in wanted[1..].iter().chain(&wanted[..1]) {
        let Some(t) = t else { continue };
        let phrase = bar_of(t).div_euclid(16);
        if !taken.iter().any(|&(p, _)| p == phrase) {
            taken.push((phrase, slot));
        }
    }
    taken.sort_by_key(|&(_, slot)| slot);
    taken.iter().map(|&(_, slot)| {
        let (_, t, label) = wanted[slot as usize - 1];
        (slot, g.time_of_bar(bar_of(t.unwrap()) as f64).max(0.0), label)
    }).collect()
}

/// Analyse decoded audio (and stems, if any) into our analysis JSON. No database access.
#[cfg(test)]
pub fn analyse_audio(audio: &AudioBuffer, stems: Option<&StemsRef>, bpm_range: (f64, f64)) -> Value {
    analyse_audio_with(audio, stems, bpm_range, None)
}

/// NEEDLE001's drum stem of the whole track (left, right, rate), asked for only when Pulse found no grid on the mix.
pub type DrumSource<'a> = &'a dyn Fn() -> Option<(Vec<f32>, Vec<f32>, u32)>;

/// The model name on a grid PULSE001 made from the drum stem (PULSE001 status, 26 Nov: `source` stays pulse).
pub const DRUMS_MODEL: &str = "PULSE001/drums";

/// PULSE001's drum-stem fallback (PULSE001 status, "Drum-stem fallback", 26 Nov): Pulse on the drum stem with the mix
/// run's options and constant grids only. Some((bpm, first downbeat s)) when it finds a steady grid; no octave applied.
fn drum_grid(drums: DrumSource) -> Option<(f64, f64)> {
    let (l, r, rate) = drums()?;
    let g = crate::pulse::grid_v2(&l, &r, rate, 0)?;
    let g: Value = serde_json::from_str(&crate::pulse_grid::check(&g.to_string()).ok()?).ok()?;
    let seg = g["segments"].get(0)?;
    let (bpm, t0) = (seg["bpm0"].as_f64()?, seg["t"].as_f64()?);
    (g["kind"] == "constant" && bpm > 0.0).then(|| (bpm, t0 + g["downbeat_beat"].as_f64().unwrap_or(0.0) * 60.0 / bpm))
}

/// As `analyse_audio`; `drums` gives the drum stem for PULSE001's fallback when the mix has no Pulse grid.
pub fn analyse_audio_with(audio: &AudioBuffer, stems: Option<&StemsRef>, bpm_range: (f64, f64), drums: Option<DrumSource>) -> Value {
    let mut opts = AnalyzeOptions::default();
    (opts.beat.fold_min, opts.beat.fold_max) = bpm_range;
    let r = clubcraft_analysis::analyze(audio, stems, &opts);

    let sr = audio.sample_rate;
    let mono: Vec<f32> = audio.left.iter().zip(&audio.right).map(|(l, r)| (l + r) / 2.0).collect();
    let duration_ms = mono.len() as f64 / sr as f64 * 1000.0;
    let [peak, lo, mid, hi] = band_envelopes(&mono, sr);

    // Grid: Pulse (the tracker the DECK001 firmware runs, same code and weights) on the mix, when it finds a steady
    // grid, so a prepared stick carries the grid the deck would compute. Otherwise ClubCraft's grid. Ours is the first
    // beat at or after 0 plus which beat (0-3) of the bar that is, as rekordbox's PQTZ counts.
    // threads 0 = cores - 1 (at most 3): the cpu job lane runs one analysis at a time.
    let t_pulse = std::time::Instant::now();
    let pulse = crate::pulse::analyse(&audio.left, &audio.right, sr, 0);
    // The shared code's grid for the same audio: bar_doubt v2 and the bar-line alternative (contract 0.1 §6).
    let shared = pulse.as_ref().and_then(|_| crate::pulse::grid_v2(&audio.left, &audio.right, sr, 0));
    let pulse_ms = t_pulse.elapsed().as_secs_f64() * 1000.0;
    // No steady grid on the mix (the rule pulse_grid_analyze uses too): PULSE001's grid from the drum stem, if any.
    // A mix grid is never re-checked or replaced; no grid on the stem either stays "no Pulse grid".
    let t_drums = std::time::Instant::now();
    let from_drums = if pulse.is_none() { drums.and_then(drum_grid) } else { None };
    let drums_ms = t_drums.elapsed().as_secs_f64() * 1000.0;
    let mix_or_drums = pulse.as_ref().map(|p| (p.bpm, p.first_downbeat_s)).or(from_drums);
    let (g, grid_source, grid_disagreement) = choose_grid(mix_or_drums, r.grid.as_ref(), bpm_range);
    let round3 = |x: f64| (x * 1000.0).round() / 1000.0;
    let pulse_diag = pulse.map(|p| json!({"model": crate::pulse::MODEL, "bpm": p.bpm, "raw_bpm": p.raw_bpm, "on_grid": p.on_grid, "bar_share": p.bar_share,
        "beat_peaks": p.beat_peaks, "halved": p.halved, "grid_activation": p.grid_activation, "bar_vote_margin": p.bar_vote_margin,
        "tempo_doubt": round3(p.tempo_doubt()), "bar_doubt": Value::Null, "ms": pulse_ms.round()}));
    let beat = 60.0 / g.bpm;
    let n = (g.downbeat / beat).floor();
    let first = g.downbeat - n * beat;
    let ms = |s: f64| (s * 1000.0).max(0.0);
    let start_of = |k: SectionKind| r.sections.iter().find(|s| s.kind == k).map(|s| ms(s.start));
    // Intro end = where the first non-intro section starts (only when the track has an intro).
    let intro_end = r.sections.first().filter(|s| s.kind == SectionKind::Intro).map(|s| ms(s.end));
    let drops: Vec<f64> = r.sections.iter().filter(|s| s.kind == SectionKind::Drop).map(|s| ms(s.start)).collect();
    // Beats per bar from the accents (meter.rs): ClubCraft's grid assumes 4; a clear 3/4 gets its own downbeat phase.
    let m = crate::meter::detect(&lo, &mid, &hi, first, beat);
    let (bpb, downbeat_index) = if m.beats_per_bar == 4 { (4, (n as i64).rem_euclid(4)) } else { (m.beats_per_bar as i64, m.downbeat_index as i64) };
    let first_downbeat = if bpb == 4 { ms(g.downbeat) } else { ms(first + downbeat_index as f64 * beat) };
    // bar_doubt (v2) and the alternative come from the shared grid only when it is the grid used here (same tempo, first
    // beat, bar line and 4/4); otherwise null (contract 0.1 §6 P-a: never the v1 value).
    let grid_confidence = shared.as_ref().filter(|s| {
        let seg = &s["segments"][0];
        grid_source == "pulse" && bpb == 4 && s["kind"] == "constant" && s["downbeat_beat"].as_i64() == Some(downbeat_index)
            && seg["bpm0"].as_f64().is_some_and(|b| (b - g.bpm).abs() < 0.01)
            && seg["t"].as_f64().is_some_and(|t| (t - first).abs() < 0.001)
    }).map(|s| json!({"bar_doubt": s["confidence"]["bar_doubt"], "downbeat_alt": s["confidence"]["downbeat_alt"],
                      "downbeat_alt_gap": s["confidence"]["downbeat_alt_gap"], "downbeat_alt_for": s["confidence"]["downbeat_alt_for"]}));
    let mut pulse_diag = pulse_diag.or_else(|| from_drums.map(|(bpm, _)| {
        // Confidence formulas are fitted on mixes, untested on stems: unknown (null), no bar-line alternative.
        json!({"model": DRUMS_MODEL, "bpm": bpm, "tempo_doubt": null, "bar_doubt": null, "ms": (pulse_ms + drums_ms).round()})
    }));
    if let (Some(p), Some(c)) = (pulse_diag.as_mut(), grid_confidence.as_ref()) {
        p["bar_doubt"] = c["bar_doubt"].as_f64().map(round3).map(Value::from).unwrap_or(Value::Null);
    }
    json!({
        // The shared grid's bar-line numbers (contract 0.1 §6, v2): null when that grid is not the one used here.
        "grid_confidence": grid_confidence,
        "version": VERSION,
        // Where the grid came from ("pulse" | "clubcraft"), the tempos when the two disagreed (ClubCraft's grid was
        // then used), and Pulse's own numbers (null when it found no steady grid).
        "grid_source": grid_source, "grid_disagreement": grid_disagreement, "pulse": pulse_diag,
        "bpm": g.bpm, "period_ms": beat * 1000.0, "first_beat_ms": first * 1000.0,
        "downbeat_index": downbeat_index, "beats_per_bar": bpb, "duration_ms": duration_ms,
        "key": r.key.map(|k| k.name()), "camelot": r.key.map(|k| k.camelot()),
        "energy": r.energy, "loudness_lufs": r.loudness_lufs, "gain_db": r.gain_db,
        "phrases": {"first_downbeat_ms": first_downbeat, "intro_end_ms": intro_end,
                    "outro_start_ms": start_of(SectionKind::Outro), "drops": drops},
        // Where to mix in (the first full-groove phrase) and out (before the energy falls for good): ClubCraft's
        // planner, from the sections and the grid. The DJ can move them per track (tracks.mix_in_ms / mix_out_ms).
        "mix_in_ms": ms(clubcraft_core::planner::default_mix_in(&r)),
        "mix_out_ms": ms(clubcraft_core::planner::default_mix_out(&r)),
        // Where the kick comes in (the first-kick marker, suggest.rs).
        "kick_in": first_kick(&lo, &hi, first * 1000.0, beat * 1000.0),
        "sections": r.sections.iter().map(|s| json!({
            "kind": s.kind.label(), "start_ms": ms(s.start), "end_ms": ms(s.end), "bars": s.bars, "energy": s.energy,
            // Mean activity of drums, bass, other, vocals (0-1): the transition check reads clashes from it.
            "stems": s.stems})).collect::<Vec<_>>(),
        // The analysis' own cue points, offered as suggestions (rules `section:start` ... `section:outro`).
        "auto_cues": auto_cues(&r.sections, &g).iter().map(|&(slot, t, label)| json!({
            "slot": slot, "start_ms": ms(t), "label": label})).collect::<Vec<_>>(),
        "mood_features": mood::features_json(&mood_features(&r, &lo, &mid, &hi, stems.is_some())),
        "waveforms": waveforms(&peak, &lo, &mid, &hi),
    })
}

/// Which grid the track gets. Pulse's when its tempo agrees with ClubCraft's within 1.5 % at the same tempo, half or
/// double time (its beats sit about 3 ms from the kicks, ClubCraft's 15-20 ms). Otherwise (3:2, 3:4 or unrelated:
/// Pulse's rare 3:4 lock) ClubCraft's grid is kept and the disagreement returned. With no ClubCraft grid Pulse's is
/// used; with no steady Pulse grid ClubCraft's. Pulse's tempo is folded into the BPM range by halving or doubling,
/// which keeps its bar line as the bar line.
/// `pulse`: PULSE001's (bpm, first downbeat in s), from the mix or the drum stem.
fn choose_grid(pulse: Option<(f64, f64)>, cc: Option<&clubcraft_core::BeatGrid>, bpm_range: (f64, f64))
    -> (clubcraft_core::BeatGrid, &'static str, Option<Value>) {
    let fold = |bpm: f64, first: f64| {
        let (lo, hi) = bpm_range;
        let mut b = bpm;
        // Doubling first, then halving (bounded): a range narrower than an octave ends at or below its top.
        for _ in 0..8 { if b < lo { b *= 2.0 } }
        for _ in 0..8 { if b > hi { b /= 2.0 } }
        clubcraft_core::BeatGrid::new(b, first)
    };
    match (pulse, cc) {
        (Some((bpm, first)), Some(c)) if bpm > 0.0 && c.bpm > 0.0 => {
            let ratio = bpm / c.bpm;
            if [1.0, 2.0, 0.5].iter().any(|k| (ratio / k - 1.0).abs() <= 0.015) {
                (fold(bpm, first), "pulse", None)
            } else {
                let round = |x: f64, k: f64| (x * k).round() / k;
                (clubcraft_core::BeatGrid::new(c.bpm, c.downbeat), "clubcraft",
                 Some(json!({"pulse_bpm": round(bpm, 100.0), "clubcraft_bpm": round(c.bpm, 100.0), "ratio": round(ratio, 1000.0)})))
            }
        }
        (Some((bpm, first)), None) if bpm > 0.0 => (fold(bpm, first), "pulse", None),
        _ => (cc.copied().unwrap_or(clubcraft_core::BeatGrid::new(120.0, 0.0)), "clubcraft", None),
    }
}

/// The numbers the mood is worked out from (see mood.rs). Shares are of the whole track.
fn mood_features(r: &clubcraft_core::Analysis, lo: &[f64], mid: &[f64], hi: &[f64], has_stems: bool) -> mood::Features {
    let energy = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let (l, m, h) = (energy(lo), energy(mid), energy(hi));
    let total = l + m + h;
    let bars: f64 = r.sections.iter().map(|s| s.bars as f64).sum();
    // Stem activity (drums, bass, melody, vocals) averaged over the track, weighted by bars.
    let stem = |k: usize| (bars > 0.0).then(|| r.sections.iter().map(|s| s.stems[k] as f64 * s.bars as f64).sum::<f64>() / bars);
    let breaks = (bars > 0.0).then(|| r.sections.iter()
        .filter(|s| matches!(s.kind, SectionKind::Breakdown | SectionKind::Buildup)).map(|s| s.bars as f64).sum::<f64>() / bars);
    let round = |x: f64| (x * 1000.0).round() / 1000.0;
    [
        r.grid.map(|g| g.bpm),
        r.loudness_lufs.map(|v| v as f64),
        (total > 0.0).then(|| l / total),
        (total > 0.0).then(|| h / total),
        stem(0),
        stem(2),
        if has_stems { stem(3) } else { None },
        breaks,
        r.key.map(|k| if k.camelot().ends_with('A') { 1.0 } else { 0.0 }),
    ].map(|v| v.map(round))
}

pub fn analyse(track_id: i64, progress: &dyn Fn(f64, &str)) -> Result<Value> {
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("unknown track"))?;
    progress(0.05, "Loading audio");
    let audio = clubcraft_audio::decode::decode_native(std::path::Path::new(t["path"].as_str().unwrap_or("")))?;
    // Stems help ClubCraft's beat, key and section detection. They are 44.1 kHz, so they
    // can only be used with 44.1 kHz tracks (the mix is never resampled for analysis).
    let stem_audio = if audio.sample_rate == stems::RATE { stems::read_stems(track_id).ok() } else { None };
    let stems_ref = stem_audio.as_ref().filter(|s| s[0].0.len() == audio.left.len()).map(|s| {
        StemsRef::new(std::array::from_fn(|i| (s[i].0.as_slice(), s[i].1.as_slice())))
    });
    progress(0.3, if stems_ref.is_some() { "Analysing (with stems)" } else { "Analysing" });
    let range = (config::setting_f64("bpm_min").max(40.0), config::setting_f64("bpm_max").max(60.0));
    let before = load_analysis(track_id);
    let drums = || {
        progress(0.5, "No grid on the mix: trying the drum stem");
        crate::stems::needle_drums(track_id, &|_, _| {}, &|| false).map_err(|e| eprintln!("drum stem for track {track_id}: {e:#}")).ok()
    };
    let mut a = analyse_audio_with(&audio, stems_ref.as_ref(), range, Some(&drums));
    if a["grid_source"] == "clubcraft" && !a["grid_disagreement"].is_null() {
        eprintln!("track {track_id}: PULSE001 and ClubCraft disagree on the tempo ({}); kept ClubCraft's grid", a["grid_disagreement"]);
    }
    let (lead_s, tail_s) = quiet_edges(&audio);
    let clip = clip_pct(&audio);
    // The mood embedding (Needle Tags) when the model is installed; without it the mood comes from the nine numbers.
    progress(0.8, "Mood model");
    let emb = crate::embed::available().then(|| crate::embed::embedding(&audio, &mut |_| true)
        .map_err(|e| eprintln!("mood embedding for track {track_id}: {e:#}")).ok()).flatten().map(|e| mood::embedding_to_blob(&e));
    // A grid nudge is relative to the grid it was made on. If the new analysis moved the grid
    // (anchor or tempo), the old nudge would now be wrong, so it is cleared and that is logged.
    let grid_moved = before.as_ref().is_some_and(|b| {
        let d = |k: &str| (b[k].as_f64().unwrap_or(0.0) - a[k].as_f64().unwrap_or(0.0)).abs();
        d("first_beat_ms") > 1.0 || d("period_ms") > 0.01 || b["downbeat_index"] != a["downbeat_index"]
    });
    a["track_id"] = json!(track_id);
    a["analysed_at"] = json!(db::now());
    std::fs::write(config::analysis_dir().join(format!("{track_id}.json")), a.to_string())?;

    db::tx(|c| {
        if grid_moved {
            let n = c.execute("UPDATE tracks SET grid_offset_ms=0, downbeat_shift=0, grid_ok_at=NULL WHERE id=? AND (grid_offset_ms<>0 OR downbeat_shift<>0 OR grid_ok_at IS NOT NULL)",
                              [track_id])?;
            if n > 0 {
                db::log(c, "grid_nudge_reset", json!({"track_id": track_id, "why": "re-analysis moved the beat grid"}), None)?;
            }
        }
        // Numbers you edited by hand (`edited`) are kept; everything else is replaced by the new analysis.
        let keep = |name: &str| format!("instr(COALESCE(edited,''), '\"{name}\"') > 0");
        c.execute(&format!("UPDATE tracks SET bpm=CASE WHEN {bpm} THEN bpm ELSE ? END, musical_key=CASE WHEN {key} THEN musical_key ELSE ? END, \
                            camelot=CASE WHEN {key} THEN camelot ELSE ? END, energy=CASE WHEN {energy} THEN energy ELSE ? END, \
                            beats_per_bar=CASE WHEN {bpb} THEN beats_per_bar ELSE ? END, \
                            duration=?, analysed_at=?, mood_features=?, mood_emb=COALESCE(?, mood_emb) WHERE id=?",
                           bpm = keep("bpm"), key = keep("key"), energy = keep("energy"), bpb = keep("beats_per_bar")),
                  params![a["bpm"].as_f64(), a["key"].as_str(), a["camelot"].as_str(), a["energy"].as_i64(), a["beats_per_bar"].as_i64(),
                          a["duration_ms"].as_f64().map(|d| d / 1000.0), a["analysed_at"].as_f64(),
                          a["mood_features"].to_string(), emb, track_id])?;
        c.execute("UPDATE tracks SET lufs=?, lead_s=?, tail_s=?, clip_pct=? WHERE id=?", params![a["loudness_lufs"].as_f64(), lead_s, tail_s, clip, track_id])?;
        let dis = (!a["grid_disagreement"].is_null()).then(|| a["grid_disagreement"].to_string());
        c.execute("UPDATE tracks SET grid_source=?, grid_disagreement=?, tempo_doubt=?, bar_doubt=? WHERE id=?",
                  params![a["grid_source"].as_str(), dis, a["pulse"]["tempo_doubt"].as_f64(), a["pulse"]["bar_doubt"].as_f64(), track_id])?;
        mood::refresh(c)?;
        // No cue is placed here. The analysis' own points (`auto_cues`: start, first drop, breakdown, outro) are
        // offered as suggestions (suggest.rs). Cues an earlier analysis placed (`auto` = 1) stay as they are, also
        // through a re-analysis.
        Ok(())
    })?;
    // The cue points measured to be accurate are placed now, once per track (suggest.rs); the others are suggestions.
    if let Err(e) = crate::suggest::auto_place(track_id, Some(&audio)) {
        eprintln!("automatic cues for track {track_id}: {e:#}");
    }
    progress(1.0, "Done");
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Near-silence at the edges: 2 s of nothing, 20 s of sound, 3 s of nothing, with a loud level around it.
    #[test]
    fn quiet_edges_finds_dead_air() {
        let sr = 44_100usize;
        let mut x = vec![0.0f32; sr * 25];
        for i in 2 * sr..22 * sr {
            x[i] = 0.5 * (i as f32 * 220.0 * std::f32::consts::TAU / sr as f32).sin();
        }
        let a = clubcraft_audio::decode::AudioBuffer::new(sr as u32, x.clone(), x);
        let (lead, tail) = quiet_edges(&a);
        assert!((lead - 2.0).abs() < 0.25 && (tail - 3.0).abs() < 0.25, "{lead} {tail}");
        let loud = clubcraft_audio::decode::AudioBuffer::new(sr as u32, vec![0.3; sr * 25], vec![0.3; sr * 25]);
        assert_eq!(quiet_edges(&loud), (0.0, 0.0));
    }

    /// A key shift moves the tonic by semitones and keeps the mode: +3 semitones from C major is Eb major,
    /// two down from A minor is G minor, 12 is the same key.
    #[test]
    fn shifted_keys() {
        assert_eq!(shifted_key(Some("8B"), 3), Some(("5B".into(), "Eb".into())));
        assert_eq!(shifted_key(Some("8A"), -2), Some(("6A".into(), "Gm".into())));
        assert_eq!(shifted_key(Some("5B"), 12), Some(("5B".into(), "Eb".into())));
        assert_eq!(shifted_key(Some("8B"), 0), None);
        assert_eq!(shifted_key(None, 3), None);
        assert_eq!(shifted_key(Some("nonsense"), 3), None);
        let mut row = json!({"camelot": "8B", "key_shift": 7}).as_object().unwrap().clone();
        add_shifted_key(&mut row);
        assert_eq!((row["shifted_camelot"].as_str(), row["shifted_key"].as_str()), (Some("9B"), Some("G")));
    }

    /// The nudge moves every exported beat by the offset, keeps the grid normalised, and shifts
    /// the bar start by whole beats.
    /// The grid choice itself, with made-up Pulse results: agreement at 1:1, 2:1 and 1:2 (within 1.5 %) takes Pulse's
    /// grid folded into the range; a 3:4 lock keeps ClubCraft's and records the disagreement; no Pulse grid keeps ClubCraft's.
    #[test]
    fn choose_grid_cross_check_rules() {
        let pulse = |bpm: f64| (bpm, 0.25);
        let cc = clubcraft_core::BeatGrid::new(174.0, 0.1);
        let range = (85.0, 175.0);
        let (g, src, dis) = choose_grid(Some(pulse(174.5)), Some(&cc), range);
        assert_eq!((src, dis.is_none(), g.bpm, g.downbeat), ("pulse", true, 174.5, 0.25));
        let (g, src, _) = choose_grid(Some(pulse(87.0)), Some(&cc), range);   // half time agrees; already in range
        assert_eq!((src, g.bpm), ("pulse", 87.0));
        let (g, src, _) = choose_grid(Some(pulse(64.0)), Some(&clubcraft_core::BeatGrid::new(128.0, 0.0)), range);   // folded up
        assert_eq!((src, g.bpm, g.downbeat), ("pulse", 128.0, 0.25));
        let (g, src, dis) = choose_grid(Some(pulse(130.5)), Some(&cc), range);   // 3:4 lock
        assert_eq!((src, g.bpm, g.downbeat), ("clubcraft", 174.0, 0.1));
        let d = dis.expect("disagreement recorded");
        assert_eq!((d["pulse_bpm"].as_f64(), d["clubcraft_bpm"].as_f64(), d["ratio"].as_f64()), (Some(130.5), Some(174.0), Some(0.75)));
        let (_, src, dis) = choose_grid(Some(pulse(176.0)), Some(&cc), range);   // 1.15 % off: still agrees
        assert_eq!((src, dis.is_none()), ("pulse", true));
        let (_, src, dis) = choose_grid(Some(pulse(177.0)), Some(&cc), range);   // 1.7 % off: disagrees
        assert_eq!((src, dis.is_some()), ("clubcraft", true));
        let (g, src, dis) = choose_grid(None, Some(&cc), range);
        assert_eq!((src, dis.is_none(), g.bpm), ("clubcraft", true, 174.0));
        let (g, src, _) = choose_grid(Some(pulse(124.0)), None, range);
        assert_eq!((src, g.bpm), ("pulse", 124.0));
    }

    /// A beatless intro of pads, then four on the floor from 8.0 s: the kick comes in there, and nothing before it
    /// counts as a beat. With kicks from the first beat it is the first beat; a steady tone has no kick at all.
    #[test]
    fn first_kick_after_a_beatless_intro() {
        let (sr, bpm) = (44100u32, 120.0);
        let n = sr as usize * 30;
        let kick_at = |start_s: f64| -> Vec<f32> {
            (0..n).map(|i| {
                let t = i as f64 / sr as f64;
                let pad = 0.15 * (t * 220.0 * std::f64::consts::TAU).sin() + 0.1 * (t * 90.0 * std::f64::consts::TAU).sin();
                let since = (t - start_s).rem_euclid(60.0 / bpm);
                let kick = if t >= start_s && since < 0.12 { 0.8 * (-since * 30.0).exp() * (since * 60.0 * std::f64::consts::TAU).sin() } else { 0.0 };
                (pad + kick) as f32
            }).collect()
        };
        let find = |y: &[f32]| { let [_, lo, _, hi] = band_envelopes(y, sr); first_kick(&lo, &hi, 0.0, 500.0) };
        let k = find(&kick_at(8.0));
        assert_eq!((k["first_kick_ms"].as_f64(), k["beats_before"].as_i64()), (Some(8000.0), Some(16)), "{k}");
        assert!(k["kicks_before"].as_f64().unwrap() < 0.1 && k["ticks_before"].as_f64().unwrap() < 0.1, "{k}");
        assert_eq!(find(&kick_at(0.0))["first_kick_ms"].as_f64(), Some(0.0));
        assert!(find(&kick_at(1e9))["first_kick_ms"].is_null());
    }

    /// Evaluation tool (not a test): the raw numbers behind `first_kick` for every audio file in a folder whose
    /// analysis JSON is in the output folder: per beat, the low and high band's loudest 60 ms from the beat and the
    /// quietest and the mean level of the 70 ms before it. Writes `<file name>.beats.json`.
    ///   DKPRP_EVAL_IN=<folder> DKPRP_EVAL_OUT=<folder> cargo test -- --ignored beat_levels_folder --nocapture
    #[test]
    #[ignore]
    fn beat_levels_folder() {
        let (dir, out) = (std::path::PathBuf::from(std::env::var("DKPRP_EVAL_IN").unwrap()), std::path::PathBuf::from(std::env::var("DKPRP_EVAL_OUT").unwrap()));
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| crate::library::is_audio(p)).collect();
        files.sort();
        for f in files {
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            let Ok(text) = std::fs::read_to_string(out.join(format!("{name}.json"))) else { continue };
            let a: Value = serde_json::from_str(&text).unwrap();
            let audio = clubcraft_audio::decode::decode_native(&f).unwrap();
            let mono: Vec<f32> = audio.left.iter().zip(&audio.right).map(|(l, r)| (l + r) / 2.0).collect();
            let [_, lo, _, hi] = band_envelopes(&mono, audio.sample_rate);
            let (first, period) = (a["first_beat_ms"].as_f64().unwrap(), a["period_ms"].as_f64().unwrap());
            let n = ((lo.len() as f64 / COLS_PER_S * 1000.0 - first) / period).floor().max(0.0) as usize;
            let stat = |x: &[f64], ms: f64| -> [f64; 3] {
                let c = (ms / 1000.0 * COLS_PER_S).round() as i64;
                let at = |a: i64, b: i64| -> &[f64] { &x[a.clamp(0, x.len() as i64) as usize..b.clamp(0, x.len() as i64) as usize] };
                let bef = at(c - 12, c - 2);
                [at(c - 1, c + 9).iter().cloned().fold(0.0, f64::max), bef.iter().cloned().fold(f64::INFINITY, f64::min).min(1e9),
                 if bef.is_empty() { 0.0 } else { bef.iter().sum::<f64>() / bef.len() as f64 }]
            };
            let rows: Vec<Value> = (0..n).map(|i| { let t = first + i as f64 * period; json!([stat(&lo, t), stat(&hi, t)]) }).collect();
            std::fs::write(out.join(format!("{name}.beats.json")), json!(rows).to_string()).unwrap();
            eprintln!("{n} beats: {name}");
        }
    }

    /// Evaluation tool (not a test): analyses every audio file in a folder as DKPRP does a new track (no stems,
    /// default tempo range) and writes `<file name>.json` into the output folder, skipping files already done.
    ///   DKPRP_EVAL_IN=<folder> DKPRP_EVAL_OUT=<folder> cargo test --release -- --ignored analyse_folder --nocapture
    #[test]
    #[ignore]
    fn analyse_folder() {
        let (dir, out) = (std::path::PathBuf::from(std::env::var("DKPRP_EVAL_IN").expect("set DKPRP_EVAL_IN")),
                          std::path::PathBuf::from(std::env::var("DKPRP_EVAL_OUT").expect("set DKPRP_EVAL_OUT")));
        std::fs::create_dir_all(&out).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| crate::library::is_audio(p)).collect();
        files.sort();
        for (i, f) in files.iter().enumerate() {
            let to = out.join(format!("{}.json", f.file_name().unwrap().to_string_lossy()));
            if to.exists() {
                continue;
            }
            match clubcraft_audio::decode::decode_native(f) {
                Ok(audio) => {
                    let a = analyse_audio(&audio, None, (85.0, 175.0));
                    std::fs::write(&to, serde_json::to_vec(&a).unwrap()).unwrap();
                    eprintln!("{}/{} {} bpm {} {}", i + 1, files.len(), a["grid_source"], a["bpm"], f.display());
                }
                Err(e) => eprintln!("{}/{} can't decode {}: {e:#}", i + 1, files.len(), f.display()),
            }
        }
    }

    /// The Pulse cross-check on real analysis: where PULSE001 finds a steady grid (124 BPM synthetic) its grid is used,
    /// with its diagnostics; where it finds none (174 BPM synthetic: raw 180.6 BPM, on_grid 0.25, as the deck's
    /// pulse_cli gives too) ClubCraft's grid and tempo are kept, with no Pulse diagnostics and no disagreement.
    /// The disagreement rule itself (a 3:4 lock) is covered by `choose_grid_cross_check_rules`.
    #[test]
    fn pulse_cross_check_chooses_the_grid() {
        for (bpm, sr, want) in [(124.0, 44100u32, "pulse"), (174.0, 44100, "clubcraft")] {
            let y = crate::testaudio::music(sr, 60.0, bpm, 0.1, crate::testaudio::A_MINOR);
            let a = analyse_audio(&AudioBuffer::new(sr, y.clone(), y), None, (85.0, 175.0));
            assert_eq!(a["grid_source"].as_str(), Some(want), "{bpm}@{sr}: pulse {} grid_disagreement {}", a["pulse"], a["grid_disagreement"]);
            assert!(a["grid_disagreement"].is_null(), "{bpm}@{sr}: unexpected disagreement {}", a["grid_disagreement"]);
            if want == "clubcraft" {
                assert!(a["grid_confidence"].is_null(), "{bpm}@{sr}: ClubCraft's grid has no shared confidence");
                assert!(a["pulse"].is_null(), "{bpm}@{sr}: PULSE001 found a grid after all: {}", a["pulse"]);
                assert!((a["bpm"].as_f64().unwrap() - bpm).abs() < 0.05, "{bpm}@{sr}: kept ClubCraft's tempo, got {}", a["bpm"]);
            } else {
                assert!(a["pulse"]["on_grid"].is_number(), "{bpm}@{sr}: pulse diagnostics missing");
                assert_eq!(a["pulse"]["model"].as_str(), Some("PULSE001"), "{bpm}@{sr}: the model is recorded");
                for k in ["tempo_doubt", "bar_doubt"] {
                    let v = a["pulse"][k].as_f64().unwrap_or(-1.0);
                    assert!((0.0..=1.0).contains(&v), "{bpm}@{sr}: pulse.{k} = {}", a["pulse"][k]);
                }
                // bar_doubt is v2 from the shared grid (0.1 §6), the same grid as DKPRP's here, with its alternative fields.
                let c = &a["grid_confidence"];
                assert!(c["bar_doubt"].is_number(), "{bpm}@{sr}: no shared grid confidence: {c}");
                assert_eq!(a["pulse"]["bar_doubt"].as_f64(), c["bar_doubt"].as_f64().map(|v| (v * 1000.0).round() / 1000.0));
                for k in ["downbeat_alt", "downbeat_alt_gap", "downbeat_alt_for"] {
                    assert!(c.get(k).is_some(), "{bpm}@{sr}: {k} missing from {c}");
                }
            }
        }
    }

    /// The drum-stem fallback runs only when the mix has no Pulse grid: a mix grid is never re-checked or replaced.
    #[test]
    fn drum_fallback_never_touches_a_mix_grid() {
        let y = crate::testaudio::music(44100, 60.0, 124.0, 0.1, crate::testaudio::A_MINOR);
        let audio = AudioBuffer::new(44100, y.clone(), y.clone());
        let asked = std::cell::Cell::new(false);
        let drums = || { asked.set(true); Some((y.clone(), y.clone(), 44100)) };
        let a = analyse_audio_with(&audio, None, (85.0, 175.0), Some(&drums));
        assert!(!asked.get(), "the drum stem was asked for on a track with a mix grid");
        assert_eq!((a["grid_source"].as_str(), a["pulse"]["model"].as_str()), (Some("pulse"), Some("PULSE001")));
        // No mix grid (174 BPM synthetic: Pulse abstains), and the stem gives none either: still ClubCraft, no Pulse numbers.
        let y = crate::testaudio::music(44100, 60.0, 174.0, 0.1, crate::testaudio::A_MINOR);
        let audio = AudioBuffer::new(44100, y.clone(), y.clone());
        let silent = || { asked.set(true); Some((vec![0.0; 44100 * 30], vec![0.0; 44100 * 30], 44100)) };
        let a = analyse_audio_with(&audio, None, (85.0, 175.0), Some(&silent));
        assert!(asked.get(), "no mix grid: the drum stem is asked for");
        assert_eq!((a["grid_source"].as_str(), a["pulse"].is_null(), a["grid_confidence"].is_null()), (Some("clubcraft"), true, true));
        // A steady grid on the stem: a Pulse grid marked PULSE001/drums, doubts null, no alternative; the grid object
        // carries the model and passes the shared check.
        let beat = crate::testaudio::music(44100, 60.0, 128.0, 0.1, crate::testaudio::A_MINOR);
        let stem = || Some((beat.clone(), beat.clone(), 44100));
        let found = drum_grid(&stem);
        assert!(found.is_some_and(|(b, _)| (b - 128.0).abs() < 0.05), "Pulse found no 128 BPM grid on the stand-in stem: {found:?}");
        let a = analyse_audio_with(&audio, None, (85.0, 175.0), Some(&stem));
        assert_eq!((a["pulse"]["model"].as_str(), a["pulse"]["tempo_doubt"].is_null(), a["pulse"]["bar_doubt"].is_null()), (Some(DRUMS_MODEL), true, true));
        assert!(a["grid_confidence"].is_null());
        // 128 against ClubCraft's 174 is no octave: choose_grid keeps ClubCraft's grid and records the disagreement.
        assert_eq!(a["grid_source"].as_str(), Some("clubcraft"));
        assert!(a["grid_disagreement"].is_object());
        // When the drum grid is the one used: the grid object carries the model and passes the shared check.
        let mut d = a.clone();
        d["grid_source"] = json!("pulse");
        d["analysed_at"] = json!(1.7e9);
        let g = crate::grid::from_analysis(&d).unwrap();
        assert_eq!((g["model"].as_str(), g["source"].as_str(), g["confidence"]["bar_doubt"].is_null(), g["confidence"]["tempo_doubt"].is_null()),
                   (Some(DRUMS_MODEL), Some("pulse"), true, true));
        assert!(g["confidence"].get("downbeat_alt").is_none_or(Value::is_null));
        assert!(crate::pulse_grid::check(&g.to_string()).is_ok());
    }

    /// PULSE001's reference cases for the drum-stem fallback (PULSE001 status, 26 Nov), with DKPRP's decoder:
    ///   DRUM_FALLBACK_GS=<GiantStepsTempo folder> DRUM_FALLBACK_RAVE=<flac> cargo test --release -- --ignored drum_fallback_reference --nocapture
    #[test]
    #[ignore]
    fn drum_fallback_reference() {
        let cls = |bpm: f64, r: f64| [(1.0, "right"), (2.0, "double"), (0.5, "half")].iter()
            .find(|(c, _)| (bpm / r / c).log2().abs() < 0.04).map_or("other", |x| x.1);
        let quiet = |_: f64, _: &str| {};
        // (mix bpm, drum grid, separation s, Pulse-on-drums s, track s)
        let run = |p: &std::path::Path| -> (Option<f64>, Option<(f64, f64)>, f64, f64, f64) {
            let mix = clubcraft_audio::decode::decode_native(p).unwrap();
            let secs = mix.left.len() as f64 / mix.sample_rate as f64;
            let m = crate::pulse::analyse(&mix.left, &mix.right, mix.sample_rate, 0).map(|g| g.bpm);
            if m.is_some() {
                return (m, None, 0.0, 0.0, secs);
            }
            let a44 = clubcraft_audio::decode_file(p, crate::stems::RATE).unwrap();
            let t1 = std::time::Instant::now();
            let d = crate::stems::needle_drums_of(&a44, &quiet, &|| false).unwrap();
            let sep = t1.elapsed().as_secs_f64();
            let t2 = std::time::Instant::now();
            let g = drum_grid(&|| Some(d.clone()));
            (None, g, sep, t2.elapsed().as_secs_f64(), secs)
        };
        if let Ok(f) = std::env::var("DRUM_FALLBACK_RAVE") {
            let (m, g, sep, pl, secs) = run(std::path::Path::new(&f));
            println!("rave: mix {m:?}; drums {g:?}; separation {sep:.1} s, Pulse on drums {pl:.2} s, track {secs:.0} s");
            assert!(m.is_none(), "the mix has a grid with DKPRP's decoder");
            let (bpm, first) = g.expect("no grid on the drum stem");
            assert!((bpm - 149.882).abs() < 0.02, "{bpm}");
            let beat = 60.0 / bpm;
            let off = (first - 1.593) / beat;
            assert!((off - off.round()).abs() * beat < 0.02, "beat phase: first downbeat {first}");
            println!("rave: first downbeat {first:.3} s, {:.0} beats after PULSE001's first beat 1.593 s", off.round());
        }
        let Ok(root) = std::env::var("DRUM_FALLBACK_GS") else { return };
        let root = std::path::PathBuf::from(root);
        let want: std::collections::HashMap<&str, f64> = [("1183908", 140.0), ("122772", 140.0), ("220883", 140.0), ("2432724", 252.0), ("28952", 138.0),
            ("3079792", 75.0), ("3097674", 140.0), ("3211234", 140.0), ("3230477", 100.82), ("3530058", 133.0), ("368533", 140.0), ("4044590", 100.0),
            ("4093135", 140.0), ("4157075", 140.0), ("4231951", 140.0), ("4671443", 148.0), ("825292", 140.0), ("956606", 127.0)].into_iter().collect();
        let mut files: Vec<_> = std::fs::read_dir(root.join("audio")).unwrap().flatten().map(|e| e.path()).collect();
        files.sort();
        let (mut nogrid, mut rec, mut wrong, mut diff, mut sep_s, mut pl_s, mut secs_s) = (0, vec![], vec![], vec![], 0.0, 0.0, 0.0);
        for p in &files {
            let id = p.file_name().unwrap().to_string_lossy().split('.').next().unwrap().to_string();
            let r: f64 = std::fs::read_to_string(root.join(format!("repo/annotations_v2/tempo/{id}.LOFI.bpm"))).ok()
                .and_then(|s| s.split_whitespace().next()?.parse().ok()).unwrap_or(0.0);
            if r <= 0.0 {
                continue;
            }
            let (m, g, sep, pl, secs) = run(p);
            if m.is_some() {
                if want.contains_key(id.as_str()) {
                    diff.push(format!("{id}: mix grid with DKPRP's decoder"));
                }
                continue;
            }
            nogrid += 1;
            (sep_s, pl_s, secs_s) = (sep_s + sep, pl_s + pl, secs_s + secs);
            match g {
                Some((bpm, _)) => {
                    if cls(bpm, r) == "other" {
                        wrong.push(format!("{id} {bpm:.2} (label {r})"));
                    }
                    match want.get(id.as_str()) {
                        Some(w) if (bpm - w).abs() < 0.6 => {}
                        Some(w) => diff.push(format!("{id}: {bpm:.2}, PULSE001 {w}")),
                        None => diff.push(format!("{id}: {bpm:.2} recovered here only (label {r})")),
                    }
                    rec.push(id);
                }
                None => {
                    if want.contains_key(id.as_str()) {
                        diff.push(format!("{id}: no grid on the stem here"));
                    }
                }
            }
        }
        println!("GiantSteps: no mix grid {nogrid}; drum stem recovers {}; wrong tempo added {wrong:?}; differences from PULSE001 {diff:?}", rec.len());
        println!("GiantSteps: on the tracks without a mix grid, NEEDLE001 separation {sep_s:.1} s and Pulse on drums {pl_s:.2} s for {secs_s:.0} s of audio");
        assert!(wrong.is_empty(), "wrong-tempo grids added: {wrong:?}");
        assert!(diff.len() <= 3, "more than 3 differences from PULSE001: {diff:?}");
    }

    #[test]
    fn user_grid_nudge() {
        let a = json!({"first_beat_ms": 100.0, "period_ms": 500.0, "downbeat_index": 1, "duration_ms": 4000.0, "bpm": 120.0});
        let row = |off: f64, shift: i64| -> db::Row {
            json!({"grid_offset_ms": off, "downbeat_shift": shift}).as_object().unwrap().clone()
        };
        let mut a4 = a.clone(); a4["beats_per_bar"] = json!(4);
        assert_eq!(user_grid(&a, &row(0.0, 0)), a4);
        // A nudge drops the bar-line alternative (not renumbered here, K-C6) and keeps bar_doubt.
        let mut ac = a.clone();
        ac["grid_confidence"] = json!({"bar_doubt": 0.2, "downbeat_alt": 2, "downbeat_alt_gap": 0.3, "downbeat_alt_for": [8, 4]});
        assert_eq!(user_grid(&ac, &row(0.0, 0))["grid_confidence"], ac["grid_confidence"]);
        let n = user_grid(&ac, &row(12.0, 0));
        assert_eq!(n["grid_confidence"], json!({"bar_doubt": 0.2, "downbeat_alt": null, "downbeat_alt_gap": null, "downbeat_alt_for": null}));
        // +12 ms: same beats, 12 ms later; downbeats unchanged.
        let b = beats_from_grid(&user_grid(&a, &row(12.0, 0)));
        let base = beats_from_grid(&a);
        assert_eq!(b[0].1, 112);
        assert_eq!(b.iter().find(|x| x.0 == 1).unwrap().1, base.iter().find(|x| x.0 == 1).unwrap().1 + 12);
        // -150 ms pushes the first beat below 0: it wraps to 450 and the beat numbers follow.
        let g = user_grid(&a, &row(-150.0, 0));
        assert_eq!(g["first_beat_ms"].as_f64().unwrap(), 450.0);
        let down_before = base.iter().find(|x| x.0 == 1).unwrap().1 as f64 - 150.0;
        assert!(beats_from_grid(&g).iter().any(|x| x.0 == 1 && (x.1 as f64 - down_before).abs() < 1.0));
        // Downbeat one beat later.
        let s = beats_from_grid(&user_grid(&a, &row(0.0, 1)));
        let first_down = |v: &[(u16, u32, f64)]| v.iter().find(|x| x.0 == 1).unwrap().1;
        assert_eq!(first_down(&s), first_down(&base) + 500);
    }

    /// A click track at a known tempo: the grid must come back at that tempo, on the clicks,
    /// at 44.1 and 48 kHz (no resampling), and our first-beat/downbeat mapping must hold.
    #[test]
    fn grid_from_click_track() {
        for sr in [44100u32, 48000] {
            let bpm = 128.0;
            let n = sr as usize * 40;
            let period = 60.0 / bpm * sr as f64;
            let mut y = vec![0.0f32; n];
            let mut k = 0.25 * sr as f64;              // first click at 250 ms
            while (k as usize) < n {
                for j in 0..400.min(n - k as usize) {
                    y[k as usize + j] = (j as f32 * 0.3).sin() * (1.0 - j as f32 / 400.0);
                }
                k += period;
            }
            let audio = AudioBuffer::new(sr, y.clone(), y);
            let a = analyse_audio(&audio, None, (85.0, 175.0));
            assert!((a["bpm"].as_f64().unwrap() - bpm).abs() < 0.05, "{sr}: {}", a["bpm"]);
            let (first, p) = (a["first_beat_ms"].as_f64().unwrap(), a["period_ms"].as_f64().unwrap());
            assert!(first >= 0.0 && first < p, "{sr}: first beat {first}");
            let off = (first - 250.0).rem_euclid(p).min(p - (first - 250.0).rem_euclid(p));
            assert!(off < 15.0, "{sr}: grid {off} ms off the clicks");
            assert!((0..4).contains(&a["downbeat_index"].as_i64().unwrap()));
        }
    }

    /// Music with a known tempo and key: chords in A minor over a kick drum.
    #[test]
    fn synthetic_music_tempo_and_key() {
        for (bpm, sr) in [(124.0, 44100u32), (128.0, 48000), (174.0, 44100)] {
            let y = crate::testaudio::music(sr, 60.0, bpm, 0.1, crate::testaudio::A_MINOR);
            let a = analyse_audio(&AudioBuffer::new(sr, y.clone(), y), None, (85.0, 175.0));
            assert!((a["bpm"].as_f64().unwrap() - bpm).abs() < 0.05, "{bpm}@{sr}: bpm {}", a["bpm"]);
            assert_eq!((a["key"].as_str(), a["camelot"].as_str()), (Some("Am"), Some("8A")), "{bpm}@{sr}");
        }
    }

    /// Real tracks with known values (not in git: copyright). Run with
    ///   POCKET_PREP_KNOWN_TRACKS=<folder> cargo test --release -- --ignored known_tracks
    /// Expected values are in tests/known_tracks.json.
    /// Mood calibration: POCKET_PREP_MOOD_DIR holds one folder per mood id with example tracks.
    /// Prints one JSON line per track (expected mood, measured features, ranking) and the hit rate.
    #[test]
    #[ignore]
    fn mood_calibration() {
        // Either folders of example tracks (POCKET_PREP_MOOD_DIR, one folder per mood id) or a list
        // (POCKET_PREP_MOOD_LIST: one "mood id<TAB>path" per line), so the music can stay where it is.
        let mut items: Vec<(String, std::path::PathBuf)> = vec![];
        if let Ok(list) = std::env::var("POCKET_PREP_MOOD_LIST") {
            for l in std::fs::read_to_string(list).unwrap().lines() {
                if let Some((m, p)) = l.split_once('\t') {
                    items.push((m.trim().to_string(), p.trim().into()));
                }
            }
        } else {
            let dir = std::path::PathBuf::from(std::env::var("POCKET_PREP_MOOD_DIR").expect("set POCKET_PREP_MOOD_DIR or POCKET_PREP_MOOD_LIST"));
            let mut dirs: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            for d in dirs {
                let want = d.file_name().unwrap().to_string_lossy().to_string();
                let mut files: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).collect();
                files.sort();
                items.extend(files.into_iter().map(|f| (want.clone(), f)));
            }
        }
        let protos = mood::prototypes(&[]);
        let (mut hits, mut n) = (0, 0);
        for (want, f) in items {
            let Ok(audio) = clubcraft_audio::decode::decode_native(&f) else { continue };
            let a = analyse_audio(&audio, None, (85.0, 175.0));
            let feats = mood::features_of(&a).unwrap();
            let r = mood::rank(&feats, &protos);
            let got = mood::MOODS[r[0].0].id;
            n += 1;
            hits += (got == want) as i32;
            println!("{}", json!({"want": want, "got": got, "file": f.file_name().unwrap().to_string_lossy(),
                                  "features": a["mood_features"],
                                  "top": r.iter().take(3).map(|&(m, d, _)| format!("{} {:.2}", mood::MOODS[m].id, d)).collect::<Vec<_>>()}));
        }
        println!("hit rate {hits}/{n}");
    }

    #[test]
    #[ignore]
    fn known_tracks() {
        let dir = std::path::PathBuf::from(std::env::var("POCKET_PREP_KNOWN_TRACKS").expect("set POCKET_PREP_KNOWN_TRACKS"));
        let list: Value = serde_json::from_str(include_str!("../tests/known_tracks.json")).unwrap();
        let mut failures = vec![];
        for t in list["tracks"].as_array().unwrap() {
            let file = t["file"].as_str().unwrap();
            let audio = clubcraft_audio::decode::decode_native(&dir.join(file)).unwrap();
            let a = analyse_audio(&audio, None, (85.0, 175.0));
            let (bpm, key) = (a["bpm"].as_f64().unwrap(), a["key"].as_str().unwrap_or("").to_string());
            println!("{file}: {bpm} BPM, {key}");
            if (bpm - t["bpm"].as_f64().unwrap()).abs() > 0.05 {
                failures.push(format!("{file}: bpm {bpm}, expected {}", t["bpm"]));
            }
            if key != t["key"].as_str().unwrap() {
                failures.push(format!("{file}: key {key}, expected {}", t["key"]));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    fn section(kind: SectionKind, start_bar: i32, bars: u32, g: &clubcraft_core::BeatGrid) -> clubcraft_core::Section {
        clubcraft_core::Section { kind, start: g.time_of_bar(start_bar as f64), end: g.time_of_bar((start_bar + bars as i32) as f64),
                                  start_bar, bars, energy: 0.5, stems: [0.0; 4] }
    }

    /// A 3/4 grid numbers its beats 1 2 3 1 2 3 for the card, from the downbeat, and the DJ's choice on the
    /// track row wins over the analysed value.
    #[test]
    fn beats_per_bar_in_the_grid() {
        let a = json!({"first_beat_ms": 0.0, "period_ms": 500.0, "downbeat_index": 1, "beats_per_bar": 3, "duration_ms": 3000.0, "bpm": 120.0});
        let nums: Vec<u16> = beats_from_grid(&user_grid(&a, &db::Row::new())).iter().map(|b| b.0).collect();
        assert_eq!(nums, [3, 1, 2, 3, 1, 2]);
        let mine = json!({"beats_per_bar": 4}).as_object().unwrap().clone();
        let g = user_grid(&a, &mine);
        assert_eq!((g["beats_per_bar"].as_i64(), g["downbeat_index"].as_i64()), (Some(4), Some(1)));
    }

    /// Clipping is the share of samples at full scale: a clean tone has none, a tone pushed 6 dB over has most.
    #[test]
    fn clipping_share() {
        let n = 44100;
        let tone: Vec<f32> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 44100.0).sin() as f32 * 0.5).collect();
        let clean = clubcraft_audio::decode::AudioBuffer::new(44100, tone.clone(), tone.clone());
        assert_eq!(clip_pct(&clean), 0.0);
        let hot: Vec<f32> = tone.iter().map(|x| (x * 4.0).clamp(-1.0, 1.0)).collect();
        let c = clip_pct(&clubcraft_audio::decode::AudioBuffer::new(44100, hot.clone(), hot));
        assert!(c > 50.0, "{c}");
    }

    #[test]
    fn auto_cues_one_per_16_bar_phrase() {
        use SectionKind::*;
        let g = clubcraft_core::BeatGrid::new(126.0, 0.02);
        // "Still Here": 8-bar intro, so the drop shares the first 16-bar phrase with Start.
        let s = [section(Intro, 0, 8, &g), section(Drop, 8, 24, &g), section(Breakdown, 32, 16, &g),
                 section(Drop, 48, 16, &g), section(Outro, 136, 10, &g)];
        let c = auto_cues(&s, &g);
        assert_eq!(c.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(), [(2, "Drop"), (3, "Breakdown"), (4, "Outro")]);
        assert!((c[0].1 - g.time_of_bar(8.0)).abs() < 1e-9);
        // 32-bar intro: all four, each on its own phrase.
        let s = [section(Intro, 0, 32, &g), section(Drop, 32, 64, &g), section(Breakdown, 96, 16, &g), section(Outro, 176, 9, &g)];
        let c = auto_cues(&s, &g);
        assert_eq!(c.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 2, 3, 4]);
        // A section starting 1 bar off a phrase line is moved onto it.
        let s = [section(Intro, 0, 33, &g), section(Drop, 33, 64, &g)];
        assert!((auto_cues(&s, &g)[1].1 - g.time_of_bar(32.0)).abs() < 1e-9);
    }

    #[test]
    fn butterworth_matches_scipy_gain() {
        // 4th-order low-pass at 200 Hz: -3 dB at the corner, unity at DC.
        let sr = 44100.0;
        let tone = |f: f64| -> f64 {
            let x: Vec<f32> = (0..44100).map(|i| (2.0 * std::f64::consts::PI * f * i as f64 / sr).sin() as f32).collect();
            let y = butter4(&x, false, 200.0, sr);
            (y[22050..].iter().map(|v| v * v).sum::<f64>() / 22050.0 * 2.0).sqrt()
        };
        assert!((tone(200.0) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01);
        assert!((tone(20.0) - 1.0).abs() < 0.01);
    }
}
