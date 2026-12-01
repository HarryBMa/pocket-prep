//! One-press grid fixes with undo through the grid's own history (contract 0.1): tempo x2, tempo /2, bar line +1.
//!
//! PULSE001's remaining tempo errors are mostly half or double time, and bar lines one to three beats off. Each
//! fix is one press and one undo step. The beats stay where they are: double adds a beat halfway between every two,
//! half keeps every second beat (the ones the bar line is on), bar +1 moves the bar start one beat later, wrapping
//! within the bar. Cues, loops and sections are stored in ms and are not moved.
//!
//! This is the first part of task 2.1, and only what the three fixes need:
//! - The track's grid as a contract-0.1 object (`deck001-grid`, version 2) in `<data>/analysis/<id>.grid.json`
//!   (0.1 §13 answer 2), written the first time a fix is used. It is read and written through the shared C++
//!   (`pulse_grid.rs`): `push_history` before a change, `undo` to go back, `check` for validity.
//! - `analysis::user_grid` uses that grid when the file is there, so the export's PQTZ, the player and the
//!   interface follow without knowing about it. The ms nudge and downbeat shift on the track row stay live: the
//!   file remembers their values when it was written (`dkprp.grid_offset_ms`, `dkprp.downbeat_shift`, unknown fields
//!   that the shared code keeps) and a later nudge is applied on top.
//! - Constant grids only (all DKPRP makes today). Left for 2.1: tempo maps, the stick's sidecar file, PQTZ times
//!   from `pulse_grid_beat_times`, phrases in the file, nudges and beats-per-bar through the history, re-analysis.

use anyhow::{anyhow, Result};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::{analysis, config, db, pulse_grid};

/// The tempo range a fix may leave a grid in: the deck's (its "gridfix" patch refuses the same presses), so a track
/// corrected in either place ends up with the same grid. Double works up to 100 BPM, half from 120.
const MIN_BPM: f64 = 60.0;
const MAX_BPM: f64 = 200.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fix {
    Double,
    Halve,
    BarPlusOne,
    /// Take the bar-line alternative (0.1 §6 P-b): a second press swaps back.
    OtherBar,
}

impl Fix {
    pub fn from_name(s: &str) -> Option<Fix> {
        match s { "double" => Some(Fix::Double), "halve" => Some(Fix::Halve), "bar" => Some(Fix::BarPlusOne), "other_bar" => Some(Fix::OtherBar), _ => None }
    }
    /// The history word of 0.1 §7.1.
    fn what(self) -> &'static str {
        if matches!(self, Fix::BarPlusOne | Fix::OtherBar) { "downbeat" } else { "bpm" }
    }
}

pub fn path(track_id: i64) -> PathBuf {
    config::analysis_dir().join(format!("{track_id}.grid.json"))
}

pub fn load(track_id: i64) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path(track_id)).ok()?).ok()
}

/// A constant grid's simple numbers: (period ms, first beat ms, index of the first bar start, beats per bar).
fn simple(g: &Value) -> Option<(f64, f64, i64, i64)> {
    let s = g["segments"].as_array().filter(|s| s.len() == 1 && g["kind"] == "constant")?.first()?;
    let bpm = s["bpm0"].as_f64().filter(|b| *b > 0.0)?;
    Some((60_000.0 / bpm, s["t"].as_f64()? * 1000.0, g["downbeat_beat"].as_i64()?, g["beats_per_bar"].as_i64().filter(|b| *b >= 2)?))
}

/// The grid fields of a constant grid (0.1 §6) from the simple numbers; `duration_ms` gives the number of beats
/// (every beat before the end, as the PQTZ has them).
fn set_simple(g: &mut Value, period: f64, first: f64, down: i64, bpb: i64, duration_ms: f64) {
    let bpm = 60_000.0 / period;
    g["kind"] = json!("constant");
    g["target_bpm"] = json!(bpm);
    g["beats_per_bar"] = json!(bpb);
    g["downbeat_beat"] = json!(down.rem_euclid(bpb));
    g["beat_count"] = json!((((duration_ms - first) / period).ceil().max(2.0)) as i64);
    g["segments"] = json!([{"beat": 0, "t": first / 1000.0, "bpm0": bpm, "bpm1": bpm}]);
}

/// The 0.1 object for the grid the app has now (`a` = `analysis::user_grid`'s result). No file path or size: those
/// belong to the stick's copy.
pub(crate) fn from_analysis(a: &Value) -> Option<Value> {
    let period = a["period_ms"].as_f64().filter(|p| *p > 0.0)?;
    let pulse = a["grid_source"] == "pulse";
    let doubt = |k: &str| if pulse { a["pulse"][k].clone() } else { Value::Null };
    let mut g = json!({
        "format": "deck001-grid", "version": 2, "min_reader": 2, "file_path": null, "file_size": null,
        "source": if pulse { "pulse" } else { "clubcraft" }, "model": if pulse { a["pulse"]["model"].as_str().map_or(json!(crate::pulse::MODEL), |m| json!(m)) } else { Value::Null },
        "made_by": concat!("DKPRP ", env!("CARGO_PKG_VERSION")), "made_at": a["analysed_at"].as_f64().unwrap_or_else(db::now) as i64,
        "target_set_by": "auto",
        // bar_doubt is the shared code's v2 (analysis `grid_confidence`), never the v1 value (contract 0.1 §6 P-a).
        "confidence": {"tempo_doubt": doubt("tempo_doubt"), "bar_doubt": if pulse { a["grid_confidence"]["bar_doubt"].clone() } else { Value::Null },
                       "fit_rms_ms": null, "max_stretch": 0},
        "phrases": null, "phrases_source": null, "history": []});
    set_simple(&mut g, period, a["first_beat_ms"].as_f64()?, a["downbeat_index"].as_i64().unwrap_or(0), a["beats_per_bar"].as_i64().unwrap_or(4),
               a["duration_ms"].as_f64().unwrap_or(0.0));
    // The bar-line alternative (0.1 §6 P-b), only while the grid is the analysis' own: `analysis::user_grid` drops it
    // when a nudge moved the grid (K-C6: a writer that does not renumber it sets the three to null), and it is kept
    // only when its fingerprint is this grid's `[beat_count, beats_per_bar]`.
    let c = &a["grid_confidence"];
    let fp = json!([g["beat_count"], g["beats_per_bar"]]);
    if pulse && c["downbeat_alt"].is_i64() && c["downbeat_alt_for"] == fp {
        for k in ["downbeat_alt", "downbeat_alt_gap", "downbeat_alt_for"] {
            g["confidence"][k] = c[k].clone();
        }
    }
    Some(g)
}

/// `a` (the analysis) with the grid of the track's grid file in place of its own, and the nudge the file was written
/// with: (analysis, grid_offset_ms, downbeat_shift). None when there is no usable file.
pub fn onto(a: &Value, track_id: i64) -> Option<(Value, f64, i64)> {
    let g = load(track_id)?;
    let (period, first, down, bpb) = simple(&g)?;
    let mut out = a.clone();
    out["bpm"] = json!(60_000.0 / period);
    out["period_ms"] = json!(period);
    out["first_beat_ms"] = json!(first);
    out["downbeat_index"] = json!(down);
    out["beats_per_bar"] = json!(bpb);
    Some((out, g["dkprp"]["grid_offset_ms"].as_f64().unwrap_or(0.0), g["dkprp"]["downbeat_shift"].as_i64().unwrap_or(0)))
}

/// One fix on a constant grid object: the grid as it was goes onto the history, then the change. Checked by the
/// shared code before it is returned. Bar-line edits go through the shared code's rules for the alternative
/// (`pulse_grid_set_downbeat`, `pulse_grid_take_downbeat_alt`, 0.1 §6 P-b): landing on the alternative while its gap
/// is known swaps the two and negates the gap; landing there with the gap null clears the alternative; any other
/// bar-line edit keeps it with the gap null. Tempo edits clear it (the beat numbering changes).
pub fn fix(grid: &Value, f: Fix, duration_ms: f64) -> Result<Value> {
    let (period, first, down, bpb) = simple(grid).ok_or_else(|| anyhow!("This track has a tempo map: half, double and bar line fixes work on steady grids for now"))?;
    let json = grid.to_string();
    let edited = match f {
        Fix::BarPlusOne => pulse_grid::set_downbeat(&json, ((down + 1).rem_euclid(bpb)) as i32, "user"),
        Fix::OtherBar => pulse_grid::take_downbeat_alt(&json, "user"),
        _ => pulse_grid::push_history(&json, "user", f.what()),
    };
    let edited = edited.ok_or_else(|| if f == Fix::OtherBar { anyhow!("There is no other bar line to offer for this grid") } else { anyhow!("the grid can't take a history entry") })?;
    let mut g: Value = serde_json::from_str(&edited)?;
    match f {
        // A beat halfway between every two. The first beat may now have one before it that is still at or after 0.
        Fix::Double => {
            let p = period / 2.0;
            if 60_000.0 / p > MAX_BPM {
                return Err(anyhow!("Double would be over {MAX_BPM} BPM"));
            }
            let k = (first / p).floor();
            set_simple(&mut g, p, first - k * p, 2 * down + k as i64, bpb, duration_ms);
        }
        // Every second beat, keeping the ones the bar line is on.
        Fix::Halve => {
            if 60_000.0 / (period * 2.0) < MIN_BPM {
                return Err(anyhow!("Half would be under {MIN_BPM} BPM"));
            }
            let keep = down.rem_euclid(2);
            set_simple(&mut g, period * 2.0, first + keep as f64 * period, (down - keep) / 2, bpb, duration_ms);
        }
        Fix::BarPlusOne | Fix::OtherBar => {}
    }
    // The DJ made this grid: no model, no model confidence; a re-analysis keeps a tempo the DJ chose (0.1 §6).
    g["source"] = json!("user");
    g["model"] = Value::Null;
    g["made_by"] = json!(concat!("DKPRP ", env!("CARGO_PKG_VERSION")));
    g["made_at"] = json!(db::now() as i64);
    // The model's doubts no longer describe a grid the DJ edited (0.1 §6: null when `source` is not pulse). The
    // bar-line alternative stays as the shared code left it after a bar-line edit; a tempo edit clears it.
    let alt: Vec<(&str, Value)> = ["downbeat_alt", "downbeat_alt_gap", "downbeat_alt_for"].into_iter()
        .map(|k| (k, if matches!(f, Fix::BarPlusOne | Fix::OtherBar) { g["confidence"][k].clone() } else { Value::Null })).collect();
    g["confidence"] = json!({"tempo_doubt": null, "bar_doubt": null, "fit_rms_ms": null, "max_stretch": 0});
    for (k, v) in alt {
        if !v.is_null() {
            g["confidence"][k] = v;
        }
    }
    if !matches!(f, Fix::BarPlusOne | Fix::OtherBar) {
        g["target_set_by"] = json!("user");
    }
    // Phrases count in beats and bars of the grid they were made on: not carried over (2.1 re-derives them).
    g["phrases"] = Value::Null;
    g["phrases_source"] = Value::Null;
    let checked = pulse_grid::check(&g.to_string()).map_err(|e| anyhow!("the changed grid is not valid: {e}"))?;
    Ok(serde_json::from_str(&checked)?)
}

fn save(track_id: i64, g: &Value) -> Result<()> {
    let p = path(track_id);
    std::fs::create_dir_all(p.parent().unwrap())?;
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, g.to_string())?;
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

/// The track row's BPM follows the grid (the list, the PDB and the suggestions read it there).
fn set_bpm(c: &Connection, track_id: i64, g: &Value) -> Result<()> {
    if let Some(bpm) = g["target_bpm"].as_f64() {
        c.execute("UPDATE tracks SET bpm=? WHERE id=?", rusqlite::params![(bpm * 100.0).round() / 100.0, track_id])?;
    }
    Ok(())
}

/// Apply a fix to a track. Returns the app history id (its Undo calls `undo_on`).
pub fn apply(track_id: i64, f: Fix) -> Result<i64> {
    if db::is_locked(track_id) {
        return Err(anyhow!(db::LOCKED_MESSAGE));
    }
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("unknown track"))?;
    let a = analysis::load_analysis(track_id).ok_or_else(|| anyhow!("Analyse the track first: there's no beat grid to fix"))?;
    let now = analysis::user_grid(&a, &t);
    // The grid as it is now (file, nudges on top), keeping the file's history.
    let mut g = from_analysis(&now).ok_or_else(|| anyhow!("This track has no steady beat grid"))?;
    if let Some(file) = load(track_id) {
        for k in ["source", "model", "made_by", "made_at", "target_set_by", "confidence", "history"] {
            g[k] = file[k].clone();
        }
    }
    let mut g = fix(&g, f, a["duration_ms"].as_f64().unwrap_or(0.0))?;
    g["dkprp"] = json!({"grid_offset_ms": t["grid_offset_ms"].as_f64().unwrap_or(0.0), "downbeat_shift": t["downbeat_shift"].as_i64().unwrap_or(0)});
    save(track_id, &g)?;
    db::tx(|c| {
        set_bpm(c, track_id, &g)?;
        db::log(c, "grid_fix", json!({"track_id": track_id, "fix": format!("{f:?}"), "bpm": g["target_bpm"]}), Some(json!({"kind": "grid_undo", "track_id": track_id})))
    })
}

/// One step back in the grid's history (0.1 §7.1). False when there is nothing to undo.
pub fn undo_on(c: &Connection, track_id: i64) -> Result<bool> {
    let Some(file) = load(track_id) else { return Ok(false) };
    let Some(back) = pulse_grid::undo(&file.to_string()) else { return Ok(false) };
    let mut g: Value = serde_json::from_str(&back)?;
    g["dkprp"] = file["dkprp"].clone();
    save(track_id, &g)?;
    set_bpm(c, track_id, &g)?;
    Ok(true)
}

/// For the interface: how many undo steps the grid has, and the other tempo to offer when PULSE001 doubts the tempo
/// (0.1 §9: `tempo_doubt` 0.35 and over): `{history, doubt, other_bpm}`.
pub fn status(track_id: i64, a: &Value, grid: &Value) -> Value {
    let file = load(track_id);
    let history = file.as_ref().and_then(|g| g["history"].as_array().map(Vec::len)).unwrap_or(0);
    let by_user = file.as_ref().is_some_and(|g| g["source"] == "user");
    let doubt = a["pulse"]["tempo_doubt"].as_f64().filter(|_| a["grid_source"] == "pulse" && !by_user);
    let bpm = grid["bpm"].as_f64().unwrap_or(0.0);
    // The grid object as it stands (the DJ's file, else the analysis'), for the shared one-press choices.
    let current = file.clone().or_else(|| from_analysis(grid));
    // Which way: the shared rule (0.1 §6 C5, `otherOctave`), which stays inside 60-200 BPM.
    let factor = current.as_ref().and_then(|g| pulse_grid::other_octave(&g.to_string())).unwrap_or(0.0);
    let other = (factor > 0.0).then(|| (bpm * factor * 100.0).round() / 100.0);
    // The bar-line alternative, offered only while it is valid for this grid and its gap is known (0.1 §6 P-b, D-C5).
    let alt = current.as_ref().and_then(|g| {
        let c = &g["confidence"];
        let ok = c["downbeat_alt"].as_i64().is_some_and(|d| d != g["downbeat_beat"].as_i64().unwrap_or(-1))
            && c["downbeat_alt_for"] == json!([g["beat_count"], g["beats_per_bar"]]) && c["downbeat_alt_gap"].is_number();
        ok.then(|| json!({"downbeat_beat": c["downbeat_alt"], "gap": c["downbeat_alt_gap"]}))
    });
    json!({"history": history, "doubt": doubt, "other_bpm": doubt.filter(|d| *d >= 0.35 && bpm > 0.0).and(other), "other_bar": alt})
}

/// The grid as the stick's sidecar would carry it (`file_path` and `file_size` of the audio file on the stick, R1),
/// normalised by the shared writer. For 2.1's export; None when the track has no grid file and no steady grid.
pub fn stick_json(track_id: i64, file_path: &str, file_size: u64) -> Option<String> {
    let t = db::track(track_id).ok()??;
    let a = analysis::load_analysis(track_id)?;
    let mut g = from_analysis(&analysis::user_grid(&a, &t))?;
    if let Some(file) = load(track_id) {
        for k in ["source", "model", "made_by", "made_at", "target_set_by", "confidence", "history"] {
            g[k] = file[k].clone();
        }
        // A nudge since the file was written is not renumbered into its bar-line alternative: drop it (0.1 §6, K-C6).
        let nudged = t.get("grid_offset_ms").and_then(Value::as_f64).unwrap_or(0.0) != 0.0 || t.get("downbeat_shift").and_then(Value::as_i64).unwrap_or(0) != 0;
        if nudged && g["confidence"].is_object() {
            for k in ["downbeat_alt", "downbeat_alt_gap", "downbeat_alt_for"] {
                g["confidence"][k] = Value::Null;
            }
        }
    }
    g["file_path"] = json!(file_path);
    g["file_size"] = json!(file_size);
    pulse_grid::check(&g.to_string()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(first_ms: f64, bpm: f64, down: i64, duration_ms: f64) -> Value {
        from_analysis(&json!({"period_ms": 60_000.0 / bpm, "first_beat_ms": first_ms, "downbeat_index": down, "beats_per_bar": 4,
                              "duration_ms": duration_ms, "grid_source": "pulse", "pulse": {"tempo_doubt": 0.4, "bar_doubt": 0.1}, "analysed_at": 1.7e9})).unwrap()
    }

    fn times(g: &Value) -> Vec<f64> {
        pulse_grid::beat_times(&g.to_string()).unwrap()
    }

    /// Bar starts (seconds) of a grid, from the shared code's beat times.
    fn bars(g: &Value) -> Vec<f64> {
        let (d, bpb) = (g["downbeat_beat"].as_i64().unwrap(), g["beats_per_bar"].as_i64().unwrap());
        times(g).into_iter().enumerate().filter(|(i, _)| (*i as i64 - d).rem_euclid(bpb) == 0).map(|(_, t)| t).collect()
    }

    fn has(all: &[f64], t: f64) -> bool {
        all.iter().any(|x| (x - t).abs() < 1e-6)
    }

    #[test]
    fn the_grid_object_is_valid_for_the_shared_reader() {
        let g = grid(137.5, 124.0, 2, 300_000.0);
        let n = pulse_grid::check(&g.to_string()).expect("valid");
        assert!(n.starts_with(r#"{"format":"deck001-grid","version":2"#), "{n}");
        // As many beats as fit before the end, the first at 137.5 ms.
        let t = times(&g);
        assert_eq!(t.len() as i64, g["beat_count"].as_i64().unwrap());
        assert!((t[0] - 0.1375).abs() < 1e-9 && *t.last().unwrap() < 300.0 && t.last().unwrap() + 60.0 / 124.0 >= 300.0);
    }

    #[test]
    fn double_keeps_every_beat_and_adds_one_between() {
        for (first, down) in [(137.5, 2), (400.0, 0), (20.0, 3)] {
            let g = grid(first, 62.0, down, 240_000.0);
            let d = fix(&g, Fix::Double, 240_000.0).unwrap();
            let (old, new) = (times(&g), times(&d));
            assert_eq!(d["target_bpm"].as_f64(), Some(124.0));
            assert!(old.iter().all(|t| has(&new, *t)), "a beat moved (first {first})");
            assert!(new[0] >= 0.0 && new[0] < 60.0 / 124.0, "the first beat is the first one at or after 0: {}", new[0]);
            assert!((new[1] - new[0] - 60.0 / 124.0).abs() < 1e-9);
            // Every old bar line is still a bar line, and the first one is the earliest at or after 0 s.
            assert!(bars(&g).iter().all(|t| has(&bars(&d), *t)), "a bar line was lost (first {first}, down {down})");
            assert!(bars(&d)[0] >= 0.0 && bars(&d)[0] < 4.0 * 60.0 / 124.0);
            assert_eq!((d["source"].as_str(), d["target_set_by"].as_str(), d["history"].as_array().unwrap().len()), (Some("user"), Some("user"), 1));
            assert_eq!(d["history"][0]["what"], "bpm");
            assert!(d["confidence"]["tempo_doubt"].is_null());
            // Undo: the grid as it was, nothing left to undo.
            let u: Value = serde_json::from_str(&pulse_grid::undo(&d.to_string()).unwrap()).unwrap();
            assert_eq!(times(&u), old);
            assert_eq!((u["downbeat_beat"].as_i64(), u["target_bpm"].as_f64(), u["source"].clone(), u["history"].clone()),
                       (g["downbeat_beat"].as_i64(), g["target_bpm"].as_f64(), g["source"].clone(), json!([])));
        }
    }

    #[test]
    fn halve_keeps_every_second_beat_on_the_bar_line() {
        for (first, down) in [(137.5, 2), (137.5, 1), (20.0, 3), (300.0, 0)] {
            let g = grid(first, 174.0, down, 240_000.0);
            let h = fix(&g, Fix::Halve, 240_000.0).unwrap();
            let (old, new) = (times(&g), times(&h));
            assert_eq!(h["target_bpm"].as_f64(), Some(87.0));
            assert!(new.iter().all(|t| has(&old, *t)), "a beat that wasn't there (first {first}, down {down})");
            assert!((new[1] - new[0] - 60.0 / 87.0).abs() < 1e-9);
            assert!((new.len() as i64 - (old.len() as i64 + 1) / 2).abs() <= 1);
            // The bar line's beat survives and stays beat 1; the new bar lines were bar lines.
            assert!((bars(&h)[0] - bars(&g)[0]).abs() < 1e-6, "bar line moved (first {first}, down {down})");
            assert!(bars(&h).iter().all(|t| has(&bars(&g), *t)));
            let u: Value = serde_json::from_str(&pulse_grid::undo(&h.to_string()).unwrap()).unwrap();
            assert_eq!((times(&u), u["downbeat_beat"].clone()), (old, g["downbeat_beat"].clone()));
        }
        // Double then half gives the same beats, as two history steps. The bar line need not come back: at double
        // tempo a bar is half as long, so two of its starts fall in one bar of the slower grid (undo is the way back).
        let g = grid(137.5, 87.0, 2, 240_000.0);
        let back = fix(&fix(&g, Fix::Double, 240_000.0).unwrap(), Fix::Halve, 240_000.0).unwrap();
        assert!(times(&back).len() == times(&g).len() && times(&back).iter().all(|t| has(&times(&g), *t)));
        assert_eq!(back["history"].as_array().unwrap().len(), 2);
        // Out of the range a grid may have.
        assert!(fix(&grid(10.0, 100.5, 0, 60_000.0), Fix::Double, 60_000.0).is_err());
        assert!(fix(&grid(10.0, 100.0, 0, 60_000.0), Fix::Double, 60_000.0).is_ok());
        assert!(fix(&grid(10.0, 119.5, 0, 60_000.0), Fix::Halve, 60_000.0).is_err());
        assert!(fix(&grid(10.0, 120.0, 0, 60_000.0), Fix::Halve, 60_000.0).is_ok());
    }

    /// The analysis' grid with the shared code's bar-line numbers (0.1 §6): bar_doubt v2 and the alternative.
    fn grid_alt(alt: i64, gap: f64) -> Value {
        let mut a = json!({"period_ms": 500.0, "first_beat_ms": 100.0, "downbeat_index": 0, "beats_per_bar": 4, "duration_ms": 120_000.0,
                           "grid_source": "pulse", "pulse": {"tempo_doubt": 0.4, "bar_doubt": 0.7}, "analysed_at": 1.7e9});
        let n = from_analysis(&a).unwrap()["beat_count"].clone();
        a["grid_confidence"] = json!({"bar_doubt": 0.3, "downbeat_alt": alt, "downbeat_alt_gap": gap, "downbeat_alt_for": [n, 4]});
        from_analysis(&a).unwrap()
    }

    #[test]
    fn bar_doubt_is_v2_and_the_alternative_is_taken_and_swapped_back() {
        let g = grid_alt(2, 0.4);
        // v2 from the shared grid, never v1 (0.7); the alternative with its fingerprint.
        assert_eq!((g["confidence"]["bar_doubt"].as_f64(), g["confidence"]["downbeat_alt"].as_i64()), (Some(0.3), Some(2)));
        assert_eq!(pulse_grid::check(&g.to_string()).map(|_| ()), Ok(()));
        // No grid_confidence (ClubCraft, or not the shared grid): null.
        let plain = grid(100.0, 120.0, 0, 120_000.0);
        assert!(plain["confidence"]["bar_doubt"].is_null() && plain["confidence"]["downbeat_alt"].is_null());
        // A stale fingerprint: the alternative is left out.
        let mut a = json!({"period_ms": 500.0, "first_beat_ms": 100.0, "downbeat_index": 0, "beats_per_bar": 4, "duration_ms": 120_000.0,
                           "grid_source": "pulse", "pulse": {}, "analysed_at": 1.7e9});
        a["grid_confidence"] = json!({"bar_doubt": 0.3, "downbeat_alt": 2, "downbeat_alt_gap": 0.4, "downbeat_alt_for": [7, 4]});
        assert!(from_analysis(&a).unwrap()["confidence"]["downbeat_alt"].is_null());

        // One press: beat 1 moves to the alternative, the old one becomes the alternative, gap negated, one history entry.
        let t = fix(&g, Fix::OtherBar, 120_000.0).unwrap();
        assert_eq!((t["downbeat_beat"].as_i64(), t["confidence"]["downbeat_alt"].as_i64(), t["confidence"]["downbeat_alt_gap"].as_f64()), (Some(2), Some(0), Some(-0.4)));
        assert_eq!((t["history"].as_array().unwrap().len(), t["source"].as_str(), t["confidence"]["bar_doubt"].is_null()), (1, Some("user"), true));
        assert_eq!(times(&t), times(&g), "the beats stay where they were");
        // A second press swaps back.
        let back = fix(&t, Fix::OtherBar, 120_000.0).unwrap();
        assert_eq!((back["downbeat_beat"].as_i64(), back["confidence"]["downbeat_alt"].as_i64(), back["confidence"]["downbeat_alt_gap"].as_f64()), (Some(0), Some(2), Some(0.4)));
        // Bar +1 lands elsewhere (1): alternative kept, its gap no longer known, so it is not offered as a press.
        let b = fix(&g, Fix::BarPlusOne, 120_000.0).unwrap();
        assert_eq!((b["downbeat_beat"].as_i64(), b["confidence"]["downbeat_alt"].as_i64()), (Some(1), Some(2)));
        assert!(b["confidence"]["downbeat_alt_gap"].is_null());
        assert!(fix(&b, Fix::OtherBar, 120_000.0).is_err());
        // Bar +1 twice onto the alternative with the gap null: the alternative is cleared.
        let b2 = fix(&b, Fix::BarPlusOne, 120_000.0).unwrap();
        assert_eq!(b2["downbeat_beat"].as_i64(), Some(2));
        assert!(b2["confidence"]["downbeat_alt"].is_null());
        // A tempo edit clears it.
        assert!(fix(&g, Fix::Halve, 120_000.0).unwrap()["confidence"]["downbeat_alt"].is_null());
        // No alternative: the press is refused.
        assert!(fix(&grid(100.0, 120.0, 0, 120_000.0), Fix::OtherBar, 120_000.0).is_err());
    }

    #[test]
    fn bar_plus_one_wraps_within_the_bar() {
        let g = grid(137.5, 124.0, 2, 240_000.0);
        let mut b = g.clone();
        let mut seen = vec![];
        for press in 1..=4 {
            b = fix(&b, Fix::BarPlusOne, 240_000.0).unwrap();
            assert_eq!(times(&b), times(&g), "beats moved");
            assert_eq!(b["target_bpm"].as_f64(), g["target_bpm"].as_f64());
            assert_eq!(b["history"][0]["what"], "downbeat");
            assert_eq!(b["target_set_by"], "auto", "the tempo was not the DJ's choice");
            seen.push(b["downbeat_beat"].as_i64().unwrap());
            // One beat later each press: the first bar start is one beat on (or back at the start after four).
            let want = bars(&g)[0] + (press % 4) as f64 * 60.0 / 124.0;
            assert!(has(&bars(&b), want), "press {press}");
        }
        assert_eq!(seen, [3, 0, 1, 2]);
        // Four undos walk back the same way.
        for want in [1, 0, 3, 2] {
            b = serde_json::from_str(&pulse_grid::undo(&b.to_string()).unwrap()).unwrap();
            assert_eq!(b["downbeat_beat"].as_i64(), Some(want));
        }
        assert!(pulse_grid::undo(&b.to_string()).is_none());
    }

    #[test]
    fn a_tempo_map_is_refused() {
        let mut g = grid(137.5, 124.0, 2, 240_000.0);
        g["kind"] = json!("tempo_map");
        assert!(fix(&g, Fix::Double, 240_000.0).unwrap_err().to_string().contains("tempo map"));
    }
}

/// On the library database (called from usb.rs's database test, the only one that may use it): the three fixes on a
/// real track, the app's Undo, the nudge on top, the PQTZ beats and the stick's grid object.
#[cfg(test)]
pub fn library_test(tmp: &std::path::Path) {
    let song = tmp.join("grid_music").join("Grid fix.wav");
    std::fs::create_dir_all(song.parent().unwrap()).unwrap();
    std::fs::write(&song, crate::testaudio::wav(44100, &crate::testaudio::music(44100, 40.0, 128.0, 0.1, crate::testaudio::A_MINOR))).unwrap();
    let track_id = crate::library::import_paths(&[song.to_string_lossy().to_string()]).unwrap()[0];
    analysis::analyse(track_id, &|_, _| {}).unwrap();
    crate::library::set_cues(track_id, &[json!({"slot": 1, "start_ms": 1875}), json!({"slot": 0, "start_ms": 15_000, "end_ms": 16_875})]).unwrap();
    let a = analysis::load_analysis(track_id).unwrap();
    let row = || db::track(track_id).unwrap().unwrap();
    let beats = || analysis::beats_from_grid(&analysis::user_grid(&a, &row()));
    let ms = |b: &[(u16, u32, f64)]| b.iter().map(|x| x.1).collect::<Vec<_>>();
    let downs = |b: &[(u16, u32, f64)]| b.iter().filter(|x| x.0 == 1).map(|x| x.1).collect::<Vec<_>>();
    let near = |all: &[u32], t: u32| all.iter().any(|x| x.abs_diff(t) <= 1);
    let cues = crate::library::cues(track_id).unwrap();
    let (before, bpm) = (beats(), row()["bpm"].as_f64().unwrap());
    assert!(load(track_id).is_none() && before.len() > 40);

    // Half (128 to 64 BPM): every beat left was a beat, half as many, the bar line where it was, the BPM in the
    // row halved, the cues where they were.
    let h = apply(track_id, Fix::Halve).unwrap();
    let halved = beats();
    assert!(ms(&halved).iter().all(|t| near(&ms(&before), *t)), "a beat that wasn't there");
    assert!((halved.len() as i64 * 2 - before.len() as i64).abs() <= 2);
    assert!((row()["bpm"].as_f64().unwrap() - bpm / 2.0).abs() < 0.02);
    assert_eq!(downs(&halved)[0], downs(&before)[0], "the bar line's beat survives");
    assert_eq!(crate::library::cues(track_id).unwrap(), cues, "cues keep their positions");
    // What the stick would carry: valid for the shared reader, with the file it belongs to, and it matches the PQTZ
    // beats to the millisecond (0.1 §5).
    let stick = stick_json(track_id, "/Contents/A/B/x.wav", 1234).expect("a grid for the stick");
    let g: Value = serde_json::from_str(&stick).unwrap();
    assert_eq!((g["file_path"].as_str(), g["file_size"].as_u64(), g["source"].as_str(), g["history"].as_array().unwrap().len()),
               (Some("/Contents/A/B/x.wav"), Some(1234), Some("user"), 1));
    assert_eq!(pulse_grid::check(&stick).unwrap(), stick);
    let t = pulse_grid::beat_times(&stick).unwrap();
    assert_eq!(t.len(), halved.len());
    assert!(t.iter().zip(&halved).all(|(s, b)| ((1000.0 * s + 0.5).floor() - b.1 as f64).abs() <= 1.0), "sidecar and PQTZ differ");
    assert_eq!(g["downbeat_beat"].as_i64(), halved.iter().position(|b| b.0 == 1).map(|i| i as i64));

    // Exported: the sidecar carries the halved grid and its history, and the PQTZ is the same beats.
    {
        let pl = crate::library::create_playlist("Grid fix", 0, false).unwrap()["id"].as_i64().unwrap();
        crate::library::add_to_playlist(pl, &[track_id]).unwrap();
        let card = tmp.join("grid_card");
        let s = crate::export::usb::export_to(&card.to_string_lossy(), Some(&[pl][..]), false, &|_, _| {}, &|| false).unwrap();
        assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
        let side: Value = serde_json::from_str(&std::fs::read_to_string(card.join(format!("POCKETDECK/grid/{track_id:08X}.json"))).unwrap()).unwrap();
        assert_eq!((side["source"].as_str(), side["history"].as_array().map(Vec::len), side["history"][0]["what"].as_str()), (Some("user"), Some(1), Some("bpm")));
        assert!((side["target_bpm"].as_f64().unwrap() - bpm / 2.0).abs() < 0.02);
        let title = db::track(track_id).unwrap().unwrap()["title"].as_str().unwrap().to_string();
        let pqtz = crate::export::usb::read_back_beats(&card).unwrap()[&title].clone();
        assert_eq!(pqtz.iter().map(|b| b.1).collect::<Vec<_>>(), ms(&halved));
        db::tx(|c| { c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pl])?; Ok(c.execute("DELETE FROM playlists WHERE id=?", [pl])?) }).unwrap();
    }

    // A nudge after the fix is applied on top of it.
    db::update_track(track_id, json!({"grid_offset_ms": 5.0}).as_object().unwrap()).unwrap();
    assert!(ms(&beats()).iter().zip(ms(&halved)).all(|(a, b)| a.abs_diff(b + 5) <= 1));
    db::update_track(track_id, json!({"grid_offset_ms": 0.0}).as_object().unwrap()).unwrap();

    // The app's Undo is one step back in the grid's history.
    assert!(db::undo(h).unwrap());
    assert_eq!(ms(&beats()), ms(&before));
    assert!((row()["bpm"].as_f64().unwrap() - bpm).abs() < 0.02);
    assert_eq!(load(track_id).unwrap()["history"], json!([]));
    // 256 BPM is outside what a deck plays (60 to 200): refused, nothing changed.
    assert!(apply(track_id, Fix::Double).is_err());
    assert_eq!(beats(), before);

    // Half, double (every old beat is a beat again, every old bar line still a bar line), bar line +1: three steps,
    // then all three undone.
    let h1 = apply(track_id, Fix::Halve).unwrap();
    let h2 = apply(track_id, Fix::Double).unwrap();
    let doubled = beats();
    assert_eq!(ms(&doubled), ms(&before));
    assert!(downs(&halved).iter().all(|t| near(&downs(&doubled), *t)));
    let h3 = apply(track_id, Fix::BarPlusOne).unwrap();
    let moved = beats();
    assert_eq!(ms(&moved), ms(&doubled));
    assert_eq!(downs(&moved)[0], downs(&doubled)[0] + (doubled[1].1 - doubled[0].1), "the bar starts one beat later");
    assert_eq!(load(track_id).unwrap()["history"].as_array().unwrap().len(), 3);
    assert!(db::undo(h3).unwrap() && db::undo(h2).unwrap() && db::undo(h1).unwrap());
    assert_eq!(beats(), before);
    assert!(!db::tx(|c| undo_on(c, track_id)).unwrap(), "nothing left to undo");

    // A locked track keeps its grid, cues and mix points; its tags stay editable; unlocking opens it again.
    let edit = |f: Value| db::update_track(track_id, f.as_object().unwrap());
    edit(json!({"locked": 1})).unwrap();
    assert!(db::is_locked(track_id));
    let cues_before = crate::library::cues(track_id).unwrap();
    for refused in [crate::library::set_cues(track_id, &[]).map(|_| ()), apply(track_id, Fix::Double).map(|_| ()),
                    edit(json!({"grid_offset_ms": 12.0})), edit(json!({"mix_in_ms": 1000}))] {
        assert_eq!(refused.unwrap_err().to_string(), db::LOCKED_MESSAGE);
    }
    assert_eq!((crate::library::cues(track_id).unwrap(), beats()), (cues_before, before.clone()), "a refused edit changed nothing");
    assert_eq!(crate::suggest::auto_place(track_id, None).unwrap(), 0, "no automatic cue on a locked track");
    edit(json!({"rating": 4})).unwrap();
    edit(json!({"locked": 0, "grid_offset_ms": 0.0})).unwrap();
    crate::library::set_cues(track_id, &[]).unwrap();
    let _ = std::fs::remove_file(path(track_id));
    db::tx(|c| Ok(c.execute("UPDATE tracks SET deleted=1 WHERE id=?", [track_id])?)).unwrap();
}
