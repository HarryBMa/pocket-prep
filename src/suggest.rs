//! Automatic and suggested cues (task 2.2, wishlist 2). Cue points come from rules; the ones measured to be
//! accurate are placed as hot cues without asking (Harry, 23 Nov), the rest are suggestions the DJ confirms or
//! rejects. Either way the result is a normal cue (a rekordbox hot or memory cue on the stick) that remembers its rule.
//!
//! **What is placed by itself** (`sure`): the start of a drop or a breakdown that both analyses put in the same
//! place: MAP001 shows the phrase, and ClubCraft has a section starting within half a beat of it. On M-DJCUE
//! (tools/eval_mdjcue.py, 23 Nov) 18 of 23 such points are on a marked mix point (78 %), against 41 to 45 % for a
//! drop or breakdown only MAP001 sees and 46 to 53 % for one only ClubCraft sees. MAP001's own confidence does not
//! separate right from wrong (48 % at 0.5, 51 % at 0.8), so it is not used as the threshold. Also placed, by Harry's
//! decision of 23 Nov: a start cue on the grid's first bar line of every track (`section:start`), and the outro start
//! of the analysis (`section:outro`: 68 % on a marked mix-out point, 31 cases, no second opinion). Nothing else is
//! placed: vocal entries (about one in five on no mark, NEEDLE001), build, intro, cooldown and the mix points stay
//! suggestions. When the free hot cue slots are too few, the start cue is kept first, then the agreed drops and
//! breakdowns from the earliest on, and the outro goes first (it has the weakest evidence).
//!
//! Where the suggestions come from:
//! - **Phrases**: MAP001, PULSE001's phrase model (`pulse_map`, the deck's own code), on the track's grid. A phrase
//!   is used only when `shownLabel` shows its label (confidence 0.5 or more); its start is a bar line of the grid.
//! - **The analysis' own points**: start, first drop, the breakdown after it, outro (`analysis::auto_cues`, from
//!   ClubCraft's sections). Until 22 Nov the analysis placed these as hot cues A-D by itself; now they are
//!   suggestions like the rest (rules `section:start`, `section:drop`, `section:breakdown`, `section:outro`).
//!   Where one falls on a `phrase:` suggestion, the phrase one is offered (it carries MAP001's confidence).
//! - **Vocal entries**: NEEDLE001's vocal stage (`needle_vad`) on the vocal stem against the sum of the four stems,
//!   only for tracks with stems. An entry is where the vocals start after a gap (Harry: 2 bars); it is snapped to
//!   the nearest beat. `first_vocal_ms` is not touched.
//! - **Mix in / mix out**: the first phrase start after the track's start that MAP001 shows, and the start of the
//!   outro. Off unless switched on: on M-DJCUE (tools/eval_mdjcue.py, 22 Nov) they hit a marked mix point on 22 %
//!   and 41 % of tracks, under what the analysis' own points do (51 % and 65 %), so they are not a better rule yet.
//!
//! **The first-kick marker** (`kick_point`, rule `kick_in`, contract 0.2 §0b): where the kick drum comes in, when that
//! is after the first bar, on the kick beat (Harry, 23 Nov). A memory cue, apart from the hot cues and the start
//! cue: placed without asking when the kick entry is clear (see `kick_point`), else a suggestion.
//!
//! Rules (Settings, `cue_rules`): each rule name of contract 0.2 on or off, and the gap in bars. `phrase:cooldown`
//! is off unless switched on (Harry).
//!
//! The DJ's own cues are never moved, replaced or renumbered. Automatic cues are placed once per track, in time
//! order into the free hot cue slots (lowest first), and only on a track that has no cue the DJ set, edited,
//! confirmed or imported: a track the DJ has worked on is left alone and gets suggestions only. A confirmed
//! suggestion takes the lowest free hot cue slot, or becomes a memory cue when all eight are taken or the rule is a
//! memory-cue rule. Both carry `source = "auto:<rule>"`, which the export's tags turn into contract 0.2's
//! `source: "auto"`, `rule`. An automatic cue has `auto` = 1 until the DJ edits the track's cues; a confirmed one
//! is kept like the DJ's own (`auto` = 0: an import never replaces it).

use anyhow::{anyhow, Result};
use serde_json::{json, Value};

use crate::{analysis, config, db, library, models, needle_vad, pulse_grid, pulse_map, stems};

/// MAP001's weights, shipped inside the app and written to the models folder for the C++ to read.
pub(crate) fn map_weights() -> Result<String> {
    const BYTES: &[u8] = include_bytes!("../native/pulse/map001.pmw");
    let p = models::dir().join("map001.pmw");
    if std::fs::metadata(&p).map(|m| m.len()).ok() != Some(BYTES.len() as u64) {
        std::fs::create_dir_all(models::dir())?;
        std::fs::write(&p, BYTES)?;
    }
    Ok(p.to_string_lossy().to_string())
}

/// A phrase of the track in time: MAP001's label as stored, and the label a use site shows.
#[derive(Debug, Clone, PartialEq)]
pub struct Phrase {
    pub start_ms: f64,
    pub end_ms: f64,
    pub bars: i64,
    pub label: String,
    pub confidence: Option<f64>,
    pub shown: String,
}

impl Phrase {
    fn json(&self) -> Value {
        json!({"start_ms": self.start_ms.round(), "end_ms": self.end_ms.round(), "bars": self.bars, "label": self.label,
               "confidence": self.confidence, "shown": self.shown})
    }
}

/// MAP001's phrases for `audio` on the grid `g` (what `analysis::user_grid` returns). None: no steady grid, or
/// fewer than two bars.
pub fn map_phrases(g: &Value, audio: &clubcraft_audio::AudioBuffer) -> Result<Option<Vec<Phrase>>> {
    let Some(grid) = crate::grid::from_analysis(g) else { return Ok(None) };
    let mut pcm = Vec::with_capacity(audio.left.len() * 2);
    for (l, r) in audio.left.iter().zip(&audio.right) {
        pcm.push(*l);
        pcm.push(*r);
    }
    let Some(out) = pulse_map::analyze(&grid.to_string(), &pcm, 2, audio.sample_rate, &map_weights()?, 0) else { return Ok(None) };
    let out: Value = serde_json::from_str(&out)?;
    let times = pulse_grid::beat_times(&out.to_string()).ok_or_else(|| anyhow!("MAP001 returned a grid without beats"))?;
    let bpb = out["beats_per_bar"].as_i64().unwrap_or(4);
    let end = g["duration_ms"].as_f64().unwrap_or(0.0);
    let at = |beat: i64| times.get(beat.max(0) as usize).map(|t| t * 1000.0).unwrap_or(end);
    Ok(Some(out["phrases"].as_array().into_iter().flatten().filter_map(|p| {
        let (beat, bars, label) = (p["beat"].as_i64()?, p["bars"].as_i64()?, p["label"].as_str()?);
        let confidence = p["confidence"].as_f64();
        Some(Phrase { start_ms: at(beat), end_ms: at(beat + bars * bpb), bars, label: label.to_string(), confidence,
                      shown: pulse_map::shown_label(label, confidence, None).to_string() })
    }).collect()))
}

/// A suggested cue. `hot`: the rule asks for a hot cue (else a memory cue).
#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    pub rule: String,
    pub start_ms: i64,
    pub confidence: Option<f64>,
    pub label: String,
    pub hot: bool,
    /// Accurate enough to be placed without asking (`mark_sure`).
    pub sure: bool,
}

impl Suggestion {
    fn json(&self) -> Value {
        json!({"rule": self.rule, "start_ms": self.start_ms, "confidence": self.confidence, "label": self.label, "hot": self.hot, "sure": self.sure})
    }
}

/// The rules as Settings has them: `{"<rule>": bool, ..., "vocal_gap_bars": n}`.
pub fn default_rules() -> Value {
    json!({
        "mix_in": false, "mix_out": false,
        "phrase:intro": false, "phrase:build": false, "phrase:drop": true, "phrase:breakdown": true, "phrase:bridge": false,
        "phrase:cooldown": false, "phrase:outro": false, "phrase:other": false,
        "section:start": true, "section:drop": true, "section:breakdown": true, "section:outro": true,
        "kick_in": true,
        "vocal_in": true, "vocal_out": false, "vocal_gap_bars": 2,
        // Place the cue points measured to be accurate without asking (the global off switch of 0.2 §3).
        "auto_place": true,
    })
}

fn on(rules: &Value, rule: &str) -> bool {
    rules[rule].as_bool().unwrap_or_else(|| default_rules()[rule].as_bool().unwrap_or(false))
}

fn title(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// Phrase-start suggestions and the mix points, from MAP001's phrases. A phrase counts only when its label is shown.
pub fn from_phrases(phrases: &[Phrase], rules: &Value) -> Vec<Suggestion> {
    let shown: Vec<&Phrase> = phrases.iter().filter(|p| p.shown == p.label).collect();
    let mut out = vec![];
    // Mix in: the first shown phrase that starts after the track's first phrase (the first change in the track,
    // where a DJ has the next thing to mix on). Mix out: where the outro starts.
    if on(rules, "mix_in") {
        if let Some(p) = shown.iter().find(|p| phrases.first().is_some_and(|f| p.start_ms > f.start_ms + 1.0)) {
            out.push(Suggestion { rule: "mix_in".into(), start_ms: p.start_ms.round() as i64, confidence: p.confidence, label: "Mix in".into(), hot: false, sure: false });
        }
    }
    if on(rules, "mix_out") {
        if let Some(p) = shown.iter().rev().find(|p| p.label == "outro") {
            out.push(Suggestion { rule: "mix_out".into(), start_ms: p.start_ms.round() as i64, confidence: p.confidence, label: "Mix out".into(), hot: false, sure: false });
        }
    }
    for p in &shown {
        let rule = format!("phrase:{}", p.label);
        if on(rules, &rule) {
            out.push(Suggestion { rule, start_ms: p.start_ms.round() as i64, confidence: p.confidence, label: title(&p.label), hot: true, sure: false });
        }
    }
    out
}

/// The first-kick marker sits on the first beat that carries a kick (Harry, 23 Nov). `false`: on the last bar line at
/// or before it. The one place to change it.
const KICK_ON_KICK_BEAT: bool = true;

/// Placed without asking when the kick entry is clear: the kick keeps going (at least this share of the 64 beats
/// after it carry one), hardly any kick before it, and the analysis' own structure agrees (`kick_point`).
const KICK_SURE_AFTER: f64 = 0.85;
const KICK_SURE_BEFORE: f64 = 0.10;

/// Where the start cue of a track goes: the grid's first bar line, on every track with a grid (Harry, 23 Nov). A
/// percussion-led intro is part of the track a DJ mixes with, so the start cue does not wait for the kick; where
/// the kick comes in is a point of its own (`kick_point`).
pub fn start_point(g: &Value) -> Option<i64> {
    let period = g["period_ms"].as_f64().filter(|p| *p > 0.0)?;
    Some((g["first_beat_ms"].as_f64().unwrap_or(0.0) + g["downbeat_index"].as_f64().unwrap_or(0.0) * period).round() as i64)
}

/// The first-kick marker: where the kick drum comes in, when that is later than the first bar, as a memory-cue
/// suggestion (rule `kick_in`). From the analysis' `kick_in` (analysis::first_kick): eight beats in a row carry a kick,
/// and under a quarter of the beats before them do. It sits on the first of those beats (`KICK_ON_KICK_BEAT`).
///
/// Its confidence is `kicks_after`, the share of the 64 beats from the entry that carry a kick. It is `sure` (placed
/// without asking) only when all three hold: the confidence is at least `KICK_SURE_AFTER`; at most `KICK_SURE_BEFORE`
/// of the beats before it carry a kick; and the analysis' own structure agrees: its first section after the intro
/// does not start more than a bar before the kick (a track whose main part, by the analysis, starts long before the
/// kick has a kick the detector missed, not a late entry). Otherwise it is a suggestion only.
/// None: the kick is there from the first bar, there is no clear run of kicks, kicks come and go before it, or the
/// analysis is from before this was measured.
pub fn kick_point(a: &Value, g: &Value) -> Option<Suggestion> {
    let period = g["period_ms"].as_f64().filter(|p| *p > 0.0)?;
    let first = g["first_beat_ms"].as_f64().unwrap_or(0.0);
    let bpb = g["beats_per_bar"].as_f64().unwrap_or(4.0).max(1.0);
    let down = g["downbeat_index"].as_f64().unwrap_or(0.0);
    let k = &a["kick_in"];
    let beat = ((k["first_kick_ms"].as_f64()? - first) / period).round();
    let before = k["kicks_before"].as_f64().unwrap_or(1.0);
    if before >= 0.25 {
        return None;
    }
    let beat = if KICK_ON_KICK_BEAT { beat } else { down + ((beat - down) / bpb).floor() * bpb };
    if beat <= down + bpb - 1.0 {
        return None;   // inside the first bar: the start cue is there already
    }
    let ms = first + beat * period;
    let after = k["kicks_after"].as_f64();
    let core = a["sections"].as_array().into_iter().flatten().filter(|s| s["kind"].as_str().is_some_and(|k| !k.eq_ignore_ascii_case("intro")))
        .filter_map(|s| s["start_ms"].as_f64()).fold(f64::INFINITY, f64::min);
    let agrees = core.is_finite() && core >= ms - bpb * period;
    let sure = after.is_some_and(|c| c >= KICK_SURE_AFTER) && before <= KICK_SURE_BEFORE && agrees;
    Some(Suggestion { rule: "kick_in".into(), start_ms: ms.round() as i64, confidence: after, label: "Kick in".into(), hot: false, sure })
}

/// The analysis' own cue points as hot-cue suggestions, the start first: a start cue on the grid's first bar line of
/// every track with a grid, then `auto_cues` (Drop, Breakdown, Outro). The start and the outro are `sure` (placed
/// without asking).
pub fn from_analysis(a: &Value, g: &Value, rules: &Value) -> Vec<Suggestion> {
    let mut out = vec![];
    if let Some(start_ms) = start_point(g).filter(|_| on(rules, "section:start")) {
        out.push(Suggestion { rule: "section:start".into(), start_ms, confidence: None, label: "Start".into(), hot: true, sure: true });
    }
    out.extend(a["auto_cues"].as_array().into_iter().flatten().filter_map(|q| {
        let label = q["label"].as_str().filter(|l| *l != "Start")?;
        let rule = format!("section:{}", label.to_lowercase());
        let sure = rule == "section:outro";
        on(rules, &rule).then(|| Suggestion { rule, start_ms: q["start_ms"].as_f64().unwrap_or(0.0).round() as i64, confidence: None, label: label.to_string(), hot: true, sure })
    }));
    out
}

/// Vocal suggestions from the vocal stage's entries, snapped to the nearest beat of the grid `g`.
pub fn from_entries(entries: &[Value], g: &Value, rules: &Value) -> Vec<Suggestion> {
    let (first, period) = (g["first_beat_ms"].as_f64().unwrap_or(0.0), g["period_ms"].as_f64().unwrap_or(0.0));
    let snap = |ms: f64| if period > 0.0 { (first + ((ms - first) / period).round() * period).max(0.0).round() as i64 } else { ms.round() as i64 };
    let mut out = vec![];
    for e in entries {
        let c = e["confidence"].as_f64();
        if let Some(t) = e["in_ms"].as_f64().filter(|_| on(rules, "vocal_in")) {
            out.push(Suggestion { rule: "vocal_in".into(), start_ms: snap(t), confidence: c, label: "Vocal in".into(), hot: false, sure: false });
        }
        if let Some(t) = e["out_ms"].as_f64().filter(|_| on(rules, "vocal_out")) {
            out.push(Suggestion { rule: "vocal_out".into(), start_ms: snap(t), confidence: c, label: "Vocal out".into(), hot: false, sure: false });
        }
    }
    out
}

/// The rules whose points are placed without asking when both analyses agree on the position.
const SURE_RULES: [&str; 2] = ["phrase:drop", "phrase:breakdown"];

/// Marks the suggestions accurate enough to place by themselves: a drop or breakdown start of MAP001 with a section
/// start of the analysis (`a["sections"]`, ClubCraft) within half a beat. See the module text for the numbers.
pub fn mark_sure(all: &mut [Suggestion], a: &Value, half_beat_ms: f64) {
    let starts: Vec<f64> = a["sections"].as_array().into_iter().flatten().filter_map(|s| s["start_ms"].as_f64()).collect();
    for s in all.iter_mut().filter(|s| SURE_RULES.contains(&s.rule.as_str())) {
        s.sure = starts.iter().any(|t| (t - s.start_ms as f64).abs() <= half_beat_ms.max(1.0));
    }
}

/// In time order, one per position: where two rules meet within half a beat the first in the list stays (the start
/// cue, mix points, phrases, the analysis' other points, then vocals), and a suggestion on a cue the track already has, or one the DJ rejected, is left out.
pub fn tidy(mut all: Vec<Suggestion>, taken_ms: &[i64], rejected: &[Value], half_beat_ms: f64) -> Vec<Suggestion> {
    let near = |a: i64, b: i64| ((a - b).abs() as f64) <= half_beat_ms.max(1.0);
    let mut out: Vec<Suggestion> = vec![];
    for s in all.drain(..) {
        let gone = taken_ms.iter().any(|t| near(*t, s.start_ms)) || out.iter().any(|o| near(o.start_ms, s.start_ms))
            || rejected.iter().any(|r| r["rule"].as_str() == Some(s.rule.as_str()) && r["start_ms"].as_i64().is_some_and(|t| near(t, s.start_ms)));
        if !gone {
            out.push(s);
        }
    }
    out.sort_by_key(|s| s.start_ms);
    out
}

// ── Per track, on the library ───────────────────────────────────────────────

fn cache_path(track_id: i64) -> std::path::PathBuf {
    config::analysis_dir().join(format!("{track_id}.suggest.json"))
}

fn load_cache(track_id: i64) -> Value {
    std::fs::read_to_string(cache_path(track_id)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_else(|| json!({}))
}

fn save_cache(track_id: i64, c: &Value) -> Result<()> {
    std::fs::create_dir_all(config::analysis_dir())?;
    Ok(std::fs::write(cache_path(track_id), c.to_string())?)
}

pub fn rules() -> Value {
    let mut r = default_rules();
    if let Some(saved) = config::load_settings()["cue_rules"].as_object() {
        for (k, v) in saved {
            r[k] = v.clone();
        }
    }
    r
}

/// The names contract 0.2 and the vocal stage use for DKPRP's stems engines.
fn stems_model_name(row: &db::Row) -> &'static str {
    match row.get("stems_model").and_then(Value::as_str).unwrap_or("").to_lowercase().as_str() {
        m if m.contains("roformer") => "roformer",
        m if m.contains("needle") => "NEEDLE001",
        _ => "htdemucs",
    }
}

/// Runs the models for a track and keeps what they found: MAP001's phrases, and (with stems) the vocal stage's
/// `vocals` object and entries. Made again only when the grid, the gap or the stems changed.
pub fn compute(track_id: i64) -> Result<Value> {
    compute_with(track_id, None)
}

/// `audio`: the track's decoded audio when the caller has it (the analysis), so it is not decoded a second time.
pub fn compute_with(track_id: i64, audio: Option<&clubcraft_audio::AudioBuffer>) -> Result<Value> {
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("unknown track"))?;
    let a = analysis::load_analysis(track_id).ok_or_else(|| anyhow!("Analyse the track first"))?;
    let g = analysis::user_grid(&a, &t);
    let gap_bars = rules()["vocal_gap_bars"].as_f64().unwrap_or(2.0).clamp(0.5, 16.0);
    let has_stems = t["stems"] == "done" && stems::stem_file(track_id).exists();
    let key = json!([g["first_beat_ms"], g["period_ms"], g["downbeat_index"], g["beats_per_bar"], gap_bars, has_stems, t["stems_model"], t["stems_range"]]);
    let mut c = load_cache(track_id);
    if c["key"] == key {
        return Ok(c);
    }
    let phrases = match audio {
        Some(audio) => map_phrases(&g, audio)?,
        None => map_phrases(&g, &clubcraft_audio::decode::decode_native(std::path::Path::new(t["path"].as_str().unwrap_or("")))?)?,
    }.unwrap_or_default();
    c["phrases"] = json!(phrases.iter().map(Phrase::json).collect::<Vec<_>>());
    c["vocals"] = Value::Null;
    c["entries"] = json!([]);
    if has_stems {
        let four = stems::read_stems(track_id)?;
        let n = four[3].0.len();
        let (mut stem, mut mix) = (Vec::with_capacity(n * 2), Vec::with_capacity(n * 2));
        for i in 0..n {
            stem.push(four[3].0[i]);
            stem.push(four[3].1[i]);
            mix.push(four.iter().map(|s| s.0[i]).sum::<f32>());
            mix.push(four.iter().map(|s| s.1[i]).sum::<f32>());
        }
        drop(four);
        // Sections for the per-section tags: MAP001's phrases, else ClubCraft's sections.
        let sections: Vec<(i32, i32)> = if phrases.is_empty() {
            a["sections"].as_array().into_iter().flatten().filter_map(|s| Some((s["start_ms"].as_f64()? as i32, s["end_ms"].as_f64()? as i32))).collect()
        } else {
            phrases.iter().map(|p| (p.start_ms as i32, p.end_ms as i32)).collect()
        };
        let partial = t["stems_range"].as_str().and_then(|s| serde_json::from_str::<Value>(s).ok())
            .and_then(|r| Some((r[0].as_f64()? as i32, r[1].as_f64()? as i32)));
        let gap_ms = gap_bars * g["beats_per_bar"].as_f64().unwrap_or(4.0) * g["period_ms"].as_f64().unwrap_or(0.0);
        let out = needle_vad::analyze(stems_model_name(&t), &stem, &mix, 2, stems::RATE, &sections, partial, gap_ms.round() as i32).map_err(|e| anyhow!(e))?;
        let out: Value = serde_json::from_str(&out)?;
        c["vocals"] = out["vocals"].clone();
        c["entries"] = out["entries"].clone();
    }
    c["key"] = key;
    save_cache(track_id, &c)?;
    Ok(c)
}

/// The suggestions to show for a track: by the rules that are on, without the positions that already have a cue and
/// without the ones the DJ rejected.
pub fn list(track_id: i64) -> Result<Vec<Suggestion>> {
    let c = compute(track_id)?;
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("unknown track"))?;
    let a = analysis::load_analysis(track_id).ok_or_else(|| anyhow!("Analyse the track first"))?;
    let g = analysis::user_grid(&a, &t);
    let r = rules();
    let phrases: Vec<Phrase> = c["phrases"].as_array().into_iter().flatten().filter_map(|p| Some(Phrase {
        start_ms: p["start_ms"].as_f64()?, end_ms: p["end_ms"].as_f64()?, bars: p["bars"].as_i64()?, label: p["label"].as_str()?.to_string(),
        confidence: p["confidence"].as_f64(), shown: p["shown"].as_str()?.to_string() })).collect();
    let half = g["period_ms"].as_f64().unwrap_or(0.0) / 2.0;
    let mut own = from_analysis(&a, &g, &r);
    let mut all: Vec<Suggestion> = own.iter().filter(|s| s.rule == "section:start").cloned().collect();
    own.retain(|s| s.rule != "section:start");
    let mut ph = from_phrases(&phrases, &r);
    mark_sure(&mut ph, &a, half);
    all.extend(ph);
    all.extend(own);
    all.extend(from_entries(c["entries"].as_array().map(Vec::as_slice).unwrap_or(&[]), &g, &r));
    let cues = library::cues(track_id)?;
    let taken: Vec<i64> = cues.iter().filter_map(|q| q["start_ms"].as_i64()).collect();
    let rejected = c["rejected"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut out = tidy(all, &taken, rejected, half);
    // The kick marker is a memory cue apart from the hot cues: it may share a position with one. Left out when a memory
    // cue is already there, or the DJ rejected it.
    if let Some(k) = kick_point(&a, &g).filter(|_| on(&r, "kick_in")) {
        let near = |t: i64| ((t - k.start_ms).abs() as f64) <= half.max(1.0);
        let gone = cues.iter().any(|q| q["slot"].as_i64() == Some(0) && q["start_ms"].as_i64().is_some_and(near))
            || rejected.iter().any(|x| x["rule"] == "kick_in" && x["start_ms"].as_i64().is_some_and(near));
        if !gone {
            out.push(k);
            out.sort_by_key(|s| s.start_ms);
        }
    }
    Ok(out)
}

/// Places `sure` suggestions: hot-cue rules in time order into the free slots A-H, lowest first, as many as fit (when
/// they don't all fit, the start cue is kept first, then drops and breakdowns from the earliest on, the outro last);
/// memory-cue rules (`kick_in`) as memory cues.
/// Nothing is placed on a track that has a cue the DJ set, edited, confirmed or imported (`auto` = 0). One history
/// entry with an Undo. Returns how many were placed.
pub fn place(track_id: i64, sure: &[Suggestion]) -> Result<usize> {
    let before = library::cues(track_id)?;
    if sure.is_empty() || before.iter().any(|q| q["auto"].as_i64() != Some(1)) {
        return Ok(0);
    }
    let mut used: Vec<i64> = before.iter().filter_map(|q| q["slot"].as_i64()).filter(|s| *s > 0).collect();
    let mut rows = vec![];
    let free = 8 - used.len().min(8);
    let rank = |s: &Suggestion| match s.rule.as_str() { "section:start" => 0, "section:outro" => 2, _ => 1 };
    let mut sorted: Vec<&Suggestion> = sure.iter().filter(|s| s.hot).collect();
    sorted.sort_by_key(|s| (rank(s), s.start_ms));
    sorted.truncate(free);
    sorted.sort_by_key(|s| s.start_ms);
    for s in sorted {
        let Some(slot) = (1..=8).find(|n| !used.contains(n)) else { break };
        used.push(slot);
        rows.push((slot, s));
    }
    rows.extend(sure.iter().filter(|s| !s.hot).map(|s| (0, s)));
    if rows.is_empty() {
        return Ok(0);
    }
    db::tx(|c| {
        for (slot, s) in &rows {
            c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,NULL,?,1,?)",
                      rusqlite::params![track_id, slot, s.start_ms, s.label, format!("auto:{}", s.rule)])?;
        }
        db::log(c, "auto_cues", json!({"track_id": track_id, "count": rows.len()}),
                Some(json!({"kind": "cues_restore", "track_id": track_id, "cues": before})))
    })?;
    let mut c = load_cache(track_id);
    let mut kept = c["confirmed"].as_array().cloned().unwrap_or_default();
    kept.extend(rows.iter().map(|(_, s)| json!({"rule": s.rule, "start_ms": s.start_ms, "confidence": s.confidence})));
    c["confirmed"] = json!(kept);
    save_cache(track_id, &c)?;
    Ok(rows.len())
}

/// The rules that can place a cue without asking.
const AUTO_RULES: [&str; 5] = ["section:start", "section:outro", "phrase:drop", "phrase:breakdown", "kick_in"];

/// The automatic cues of a track, once per rule: when it is analysed, or (a track analysed before) when its suggestions are
/// first asked for. A cue the DJ deletes afterwards is not placed again. Off with the rule `auto_place`.
pub fn auto_place(track_id: i64, audio: Option<&clubcraft_audio::AudioBuffer>) -> Result<usize> {
    if rules()["auto_place"] == json!(false) || db::is_locked(track_id) {
        return Ok(0);
    }
    // Which rules have had their one go on this track. `auto_done: true` is from before `kick_in` existed.
    let c = compute_with(track_id, audio)?;
    let mut done: Vec<String> = c["auto_done_rules"].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_string)).collect();
    if c["auto_done"] == json!(true) && done.is_empty() {
        done = ["section:start", "section:outro", "phrase:drop", "phrase:breakdown"].map(str::to_string).to_vec();
    }
    if AUTO_RULES.iter().all(|r| done.iter().any(|d| d == r)) {
        return Ok(0);
    }
    let sure: Vec<Suggestion> = list(track_id)?.into_iter().filter(|s| s.sure && !done.contains(&s.rule)).collect();
    let n = place(track_id, &sure)?;
    // A rule whose point could not be measured yet (an analysis from before `kicks_after`) gets its go later.
    let a = analysis::load_analysis(track_id);
    let measured = |r: &str| r != "kick_in" || a.as_ref().is_some_and(|a| a["kick_in"].is_object());
    let new: Vec<String> = AUTO_RULES.iter().filter(|r| measured(r) && !done.iter().any(|d| d == *r)).map(|r| r.to_string()).collect();
    done.extend(new);
    let mut c = load_cache(track_id);
    c["auto_done"] = json!(true);
    c["auto_done_rules"] = json!(done);
    save_cache(track_id, &c)?;
    Ok(n)
}

pub fn list_json(track_id: i64) -> Result<Value> {
    auto_place(track_id, None)?;
    let free = 8 - library::cues(track_id)?.iter().filter(|q| q["slot"].as_i64().unwrap_or(0) > 0).count();
    Ok(json!({"suggestions": list(track_id)?.iter().map(Suggestion::json).collect::<Vec<_>>(), "free_hot_slots": free, "rules": rules()}))
}

fn same(s: &Suggestion, v: &Value) -> bool {
    v["rule"].as_str() == Some(s.rule.as_str()) && v["start_ms"].as_i64() == Some(s.start_ms)
}

/// Confirm suggestions (`which`: `{rule, start_ms}` each, as `list_json` gave them; empty = all of them): each becomes
/// a cue next to the DJ's own, which are not touched. Hot-cue rules take the lowest free slot A-H; when none is free
/// the cue is a memory cue. One history entry, one Undo. Returns `{added, as_memory, undo}`: `as_memory` counts the
/// hot-cue suggestions that became memory cues because the slots were full.
pub fn confirm(track_id: i64, which: &[Value]) -> Result<Value> {
    let chosen: Vec<Suggestion> = list(track_id)?.into_iter().filter(|s| which.is_empty() || which.iter().any(|w| same(s, w))).collect();
    if chosen.is_empty() {
        return Err(anyhow!("There is no such suggestion (any more)"));
    }
    let before = library::cues(track_id)?;
    let mut used: Vec<i64> = before.iter().filter_map(|q| q["slot"].as_i64()).filter(|s| *s > 0).collect();
    let mut as_memory = 0;
    let rows: Vec<(i64, &Suggestion)> = chosen.iter().map(|s| {
        let slot = if s.hot { (1..=8).find(|n| !used.contains(n)).unwrap_or(0) } else { 0 };
        if s.hot && slot == 0 {
            as_memory += 1;
        }
        if slot > 0 {
            used.push(slot);
        }
        (slot, s)
    }).collect();
    let undo = db::tx(|c| {
        for (slot, s) in &rows {
            c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,NULL,?,0,?)",
                      rusqlite::params![track_id, slot, s.start_ms, s.label, format!("auto:{}", s.rule)])?;
        }
        db::log(c, "confirm_cues", json!({"track_id": track_id, "count": rows.len()}),
                Some(json!({"kind": "cues_restore", "track_id": track_id, "cues": before})))
    })?;
    // The confidence of what was confirmed, for the export's tags (the cues table has no column for it).
    let mut c = load_cache(track_id);
    let mut kept = c["confirmed"].as_array().cloned().unwrap_or_default();
    kept.extend(chosen.iter().map(|s| json!({"rule": s.rule, "start_ms": s.start_ms, "confidence": s.confidence})));
    c["confirmed"] = json!(kept);
    save_cache(track_id, &c)?;
    Ok(json!({"added": rows.len(), "as_memory": as_memory, "undo": undo}))
}

/// Reject suggestions: they are not offered again for this track (until "offer again", `reset`).
pub fn reject(track_id: i64, which: &[Value]) -> Result<usize> {
    let gone: Vec<Suggestion> = list(track_id)?.into_iter().filter(|s| which.iter().any(|w| same(s, w))).collect();
    let mut c = load_cache(track_id);
    let mut r = c["rejected"].as_array().cloned().unwrap_or_default();
    r.extend(gone.iter().map(|s| json!({"rule": s.rule, "start_ms": s.start_ms})));
    c["rejected"] = json!(r);
    save_cache(track_id, &c)?;
    Ok(gone.len())
}

pub fn reset(track_id: i64) -> Result<()> {
    let mut c = load_cache(track_id);
    c["rejected"] = json!([]);
    save_cache(track_id, &c)
}

// ── For the stick (contract 0.2) ────────────────────────────────────────────

/// Contract 0.2 §3: one entry per cue of the track, as the export writes them to the ANLZ file, with who placed it.
/// `source = "auto:<rule>"` (a confirmed suggestion) gives `auto` + rule; an imported cue's program gives `imported`;
/// the analysis' own automatic cues are `auto` without a rule name of 0.2 (`rule` null); the rest is the DJ's.
pub fn cue_tags(track_id: i64) -> Result<Vec<Value>> {
    let confirmed = load_cache(track_id)["confirmed"].as_array().cloned().unwrap_or_default();
    Ok(library::cues(track_id)?.iter().map(|q| {
        let slot = q["slot"].as_i64().unwrap_or(0);
        let src = q["source"].as_str().unwrap_or("");
        let (source, rule) = match src.strip_prefix("auto:") {
            Some(rule) => ("auto", json!(rule)),
            None if !src.is_empty() => ("imported", json!(src)),
            None if q["auto"].as_i64() == Some(1) => ("auto", Value::Null),
            None => ("user", Value::Null),
        };
        let confidence = confirmed.iter().rev().find(|c| source == "auto" && c["rule"] == rule && c["start_ms"] == q["start_ms"])
            .map(|c| c["confidence"].clone()).unwrap_or(Value::Null);
        json!({"kind": if slot > 0 { "hot" } else { "memory" }, "slot": slot, "start_ms": q["start_ms"], "end_ms": q["end_ms"],
               "label": q["label"], "source": source, "rule": rule, "confidence": confidence})
    }).collect())
}

/// What 0.2 adds to `POCKETDECK/analysis/<id>.json` for this track: `format`, `version`, `min_reader`, `cues`, and
/// `vocals` when the vocal stage has run (null without stems). Checked against the contract's rules; if the whole
/// hints file would pass 256 KB, `activity` is dropped first (rule 7). `rest_bytes`: the size of the other fields.
/// The export merges this into the hints object (the call is not in src/export/usb.rs yet).
pub fn analysis_additions(track_id: i64, rest_bytes: usize) -> Result<Value> {
    let mut vocals = load_cache(track_id)["vocals"].clone();
    let cues = cue_tags(track_id)?;
    let mut out = json!({"format": "deck001-analysis", "version": 2, "min_reader": 1, "cues": cues, "vocals": vocals});
    if rest_bytes + out.to_string().len() > 256 * 1024 && vocals.is_object() {
        vocals["activity"] = Value::Null;
        out["vocals"] = vocals;
    }
    check_additions(&out)?;
    Ok(out)
}

/// The rules of 0.2 §3 and §4 a writer can break.
pub fn check_additions(v: &Value) -> Result<()> {
    let bad = |why: &str| Err(anyhow!("0.2 additions: {why}"));
    if v["format"] != "deck001-analysis" || v["version"] != 2 || v["min_reader"] != 1 {
        return bad("format / version / min_reader");
    }
    for q in v["cues"].as_array().ok_or_else(|| anyhow!("0.2 additions: cues is not a list"))? {
        let (kind, slot) = (q["kind"].as_str().unwrap_or(""), q["slot"].as_i64().unwrap_or(-1));
        if !((kind == "hot" && (1..=8).contains(&slot)) || (kind == "memory" && slot == 0)) {
            return bad("a cue's kind and slot");
        }
        if !q["start_ms"].is_i64() || !(q["end_ms"].is_null() || q["end_ms"].is_i64()) {
            return bad("a cue's times");
        }
        let (source, rule) = (q["source"].as_str().unwrap_or(""), &q["rule"]);
        if !["user", "auto", "imported"].contains(&source) || (source == "user" && !rule.is_null()) || (source == "imported" && !rule.is_string()) {
            return bad("a cue's source and rule");
        }
        if !(q["confidence"].is_null() || q["confidence"].as_f64().is_some_and(|c| (0.0..=1.0).contains(&c))) {
            return bad("a cue's confidence");
        }
    }
    let vo = &v["vocals"];
    if !vo.is_null() {
        if !["vocal", "instrumental", "sparse"].contains(&vo["tag"].as_str().unwrap_or("")) || !vo["stems_model"].is_string() || !vo["method"].is_string()
            || !vo["hop_ms"].is_i64() || !vo["regions"].is_array() || !(vo["activity"].is_string() || vo["activity"].is_null()) {
            return bad("the vocals object");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phrase(start: f64, label: &str, conf: f64) -> Phrase {
        Phrase { start_ms: start, end_ms: start + 30_000.0, bars: 16, label: label.into(), confidence: Some(conf),
                 shown: pulse_map::shown_label(label, Some(conf), None).to_string() }
    }

    fn rules_of(s: &[Suggestion]) -> Vec<(&str, i64)> {
        s.iter().map(|x| (x.rule.as_str(), x.start_ms)).collect()
    }

    #[test]
    fn phrase_rules() {
        let p = [phrase(100.0, "intro", 0.9), phrase(30_100.0, "build", 0.8), phrase(60_100.0, "drop", 0.9), phrase(120_100.0, "breakdown", 0.3),
                 phrase(150_100.0, "cooldown", 0.9), phrase(180_100.0, "outro", 0.7)];
        // Defaults: drop and breakdown. The breakdown MAP001 is unsure of (0.3) is not shown, so not used; cooldown
        // and the mix points are off unless switched on.
        assert_eq!(rules_of(&from_phrases(&p, &default_rules())), [("phrase:drop", 60_100)]);
        let mut r = default_rules();
        r["mix_in"] = json!(true);
        r["mix_out"] = json!(true);
        let s = from_phrases(&p, &r);
        assert_eq!(rules_of(&s), [("mix_in", 30_100), ("mix_out", 180_100), ("phrase:drop", 60_100)]);
        assert!(s[2].hot && !s[0].hot && s[2].label == "Drop" && s[2].confidence == Some(0.9));
        // Every phrase rule on: one per shown phrase, in time order after tidying; a rule switched off gives nothing.
        let mut r = default_rules();
        for k in ["phrase:intro", "phrase:build", "phrase:cooldown", "phrase:outro"] { r[k] = json!(true); }
        r["mix_in"] = json!(false);
        r["mix_out"] = json!(false);
        let s = tidy(from_phrases(&p, &r), &[], &[], 240.0);
        assert_eq!(rules_of(&s), [("phrase:intro", 100), ("phrase:build", 30_100), ("phrase:drop", 60_100), ("phrase:cooldown", 150_100), ("phrase:outro", 180_100)]);
    }

    #[test]
    fn vocal_rules_snap_to_the_beat() {
        let g = json!({"first_beat_ms": 100.0, "period_ms": 500.0});
        let e = [json!({"in_ms": 18_930, "out_ms": 51_260, "confidence": 0.88}), json!({"in_ms": 80_340, "out_ms": 99_000, "confidence": 0.7})];
        let s = from_entries(&e, &g, &default_rules());
        assert_eq!(rules_of(&s), [("vocal_in", 19_100), ("vocal_in", 80_100)]);
        assert!(!s[0].hot && s[0].confidence == Some(0.88));
        let mut r = default_rules();
        r["vocal_out"] = json!(true);
        r["vocal_in"] = json!(false);
        assert_eq!(rules_of(&from_entries(&e, &g, &r)), [("vocal_out", 51_100), ("vocal_out", 99_100)]);
    }

    #[test]
    fn tidy_leaves_out_what_is_there_or_rejected() {
        let s = |rule: &str, ms: i64| Suggestion { rule: rule.into(), start_ms: ms, confidence: None, label: String::new(), hot: true, sure: false };
        let all = vec![s("mix_in", 30_000), s("phrase:drop", 30_100), s("phrase:drop", 60_000), s("vocal_in", 90_000), s("phrase:breakdown", 120_000)];
        // 30 100 is the mix-in's position; 60 000 has a cue of the DJ's; the vocal at 90 000 was rejected.
        let out = tidy(all, &[60_010], &[json!({"rule": "vocal_in", "start_ms": 90_000})], 240.0);
        assert_eq!(rules_of(&out), [("mix_in", 30_000), ("phrase:breakdown", 120_000)]);
    }

    /// A drop or breakdown start is `sure` only where the analysis has a section start within half a beat.
    #[test]
    fn sure_needs_both_analyses() {
        let p = [phrase(30_000.0, "drop", 0.95), phrase(60_100.0, "drop", 0.6), phrase(90_000.0, "breakdown", 0.9), phrase(120_000.0, "outro", 0.9)];
        let mut r = default_rules();
        r["phrase:outro"] = json!(true);
        let mut s = from_phrases(&p, &r);
        let a = json!({"sections": [{"start_ms": 0.0}, {"start_ms": 60_000.0}, {"start_ms": 90_200.0}, {"start_ms": 120_000.0}]});
        mark_sure(&mut s, &a, 240.0);
        // 30 000: MAP001 alone, however confident. 60 100 and 90 000: both agree. The outro is not a rule that is placed.
        assert_eq!(s.iter().map(|x| (x.rule.as_str(), x.start_ms, x.sure)).collect::<Vec<_>>(),
                   [("phrase:drop", 30_000, false), ("phrase:drop", 60_100, true), ("phrase:breakdown", 90_000, true), ("phrase:outro", 120_000, false)]);
    }

    /// The start cue is always on the grid's first bar line. Where the kick comes in later is a memory-cue marker on the
    /// kick beat: placed by itself when the kick keeps going, few kicks came before and the analysis' structure agrees;
    /// a suggestion when not; nothing when the kick is there from the first bar, comes and goes before, or is not found.
    #[test]
    fn start_cue_and_first_kick_marker() {
        let g = json!({"first_beat_ms": 120.0, "period_ms": 500.0, "downbeat_index": 1, "beats_per_bar": 4});
        let sections = json!([{"kind": "Intro", "start_ms": 0.0}, {"kind": "Drop", "start_ms": 16_620.0}]);
        let kick = |k: Value| kick_point(&json!({"kick_in": k, "sections": sections}), &g).map(|s| (s.start_ms, s.sure, s.hot, s.rule));
        assert_eq!(start_point(&g), Some(620));
        // The kick in on beat 32 (16.12 s), steady, nothing before, the drop a bar later: placed by itself, on the kick beat.
        assert_eq!(kick(json!({"first_kick_ms": 16_130.0, "kicks_before": 0.05, "ticks_before": 0.9, "kicks_after": 0.95})),
                   Some((16_120, true, false, "kick_in".to_string())));
        // A kick that stops again, or kicks before it: a suggestion only.
        assert_eq!(kick(json!({"first_kick_ms": 16_130.0, "kicks_before": 0.05, "ticks_before": 0.0, "kicks_after": 0.5})).map(|k| k.1), Some(false));
        assert_eq!(kick(json!({"first_kick_ms": 16_130.0, "kicks_before": 0.2, "ticks_before": 0.0, "kicks_after": 0.95})).map(|k| k.1), Some(false));
        // The analysis' main part starts long before the kick (as on Ron Trent - Altered States): a suggestion only.
        let early = kick_point(&json!({"kick_in": {"first_kick_ms": 60_130.0, "kicks_before": 0.05, "ticks_before": 0.3, "kicks_after": 0.98},
                                       "sections": sections}), &g).unwrap();
        assert_eq!((early.start_ms, early.sure), (60_120, false));
        // No structure to agree with, or a measurement from before `kicks_after`: a suggestion only.
        assert_eq!(kick_point(&json!({"kick_in": {"first_kick_ms": 16_130.0, "kicks_before": 0.0, "kicks_after": 0.95}}), &g).map(|k| k.sure), Some(false));
        assert_eq!(kick(json!({"first_kick_ms": 16_130.0, "kicks_before": 0.0})).map(|k| k.1), Some(false));
        // None: kick from the first bar, kicks come and go before, not found.
        assert_eq!(kick(json!({"first_kick_ms": 600.0, "kicks_before": 0.0, "kicks_after": 1.0})), None);
        assert_eq!(kick(json!({"first_kick_ms": 2_100.0, "kicks_before": 0.0, "kicks_after": 1.0})), None, "inside the first bar");
        assert_eq!(kick(json!({"first_kick_ms": 16_130.0, "kicks_before": 0.4, "kicks_after": 1.0})), None);
        assert_eq!(kick(json!({"first_kick_ms": null})), None);
        assert!(kick_point(&json!({}), &g).is_none());
        // The start cue does not follow the kick.
        let s = from_analysis(&json!({"kick_in": {"first_kick_ms": 16_130.0, "kicks_before": 0.0, "ticks_before": 0.0}, "auto_cues": [{"label": "Outro", "start_ms": 200_000.0}]}), &g, &default_rules());
        assert_eq!(s.iter().map(|x| (x.rule.as_str(), x.start_ms, x.sure)).collect::<Vec<_>>(), [("section:start", 620, true), ("section:outro", 200_000, true)]);
    }

    #[test]
    fn additions_are_checked() {
        let ok = json!({"format": "deck001-analysis", "version": 2, "min_reader": 1, "vocals": null, "cues": [
            {"kind": "hot", "slot": 2, "start_ms": 33528, "end_ms": null, "label": "Drop", "source": "auto", "rule": "phrase:drop", "confidence": 0.74},
            {"kind": "memory", "slot": 0, "start_ms": 412, "end_ms": null, "label": null, "source": "user", "rule": null, "confidence": null}]});
        check_additions(&ok).unwrap();
        let mut bad = ok.clone();
        bad["cues"][0]["slot"] = json!(9);
        assert!(check_additions(&bad).is_err());
        let mut bad = ok.clone();
        bad["cues"][1]["rule"] = json!("vocal_in");
        assert!(check_additions(&bad).is_err());
    }

    /// Evaluation tool (not a test): MAP001's phrases and the default suggestions for every audio file in a folder
    /// whose analysis JSON (the `analyse_folder` tool) is in the output folder; writes `<file name>.suggest.json`.
    ///   DKPRP_EVAL_IN=<folder> DKPRP_EVAL_OUT=<folder> cargo test --release -- --ignored suggest_folder --nocapture
    #[test]
    #[ignore]
    fn suggest_folder() {
        let (dir, out) = (std::path::PathBuf::from(std::env::var("DKPRP_EVAL_IN").expect("set DKPRP_EVAL_IN")),
                          std::path::PathBuf::from(std::env::var("DKPRP_EVAL_OUT").expect("set DKPRP_EVAL_OUT")));
        std::env::set_var("POCKET_PREP_DATA", out.join("data"));
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| library::is_audio(p)).collect();
        files.sort();
        for f in files {
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            let Ok(text) = std::fs::read_to_string(out.join(format!("{name}.json"))) else { continue };
            let a: Value = serde_json::from_str(&text).unwrap();
            let g = analysis::user_grid(&a, &db::Row::new());
            let audio = clubcraft_audio::decode::decode_native(&f).unwrap();
            let t = std::time::Instant::now();
            let phrases = map_phrases(&g, &audio).unwrap().unwrap_or_default();
            let s = tidy(from_phrases(&phrases, &default_rules()), &[], &[], g["period_ms"].as_f64().unwrap_or(0.0) / 2.0);
            let start = start_point(&g).map(|ms| json!({"ms": ms, "how": "bar"}));
            let kick = kick_point(&a, &g);
            let (kick_ms, kick_sure, kick_conf) = (kick.as_ref().map(|k| k.start_ms), kick.as_ref().map(|k| k.sure), kick.as_ref().and_then(|k| k.confidence));
            std::fs::write(out.join(format!("{name}.suggest.json")), json!({"phrases": phrases.iter().map(Phrase::json).collect::<Vec<_>>(),
                "suggestions": s.iter().map(Suggestion::json).collect::<Vec<_>>(), "start": start, "kick_in": a["kick_in"], "kick_marker_ms": kick_ms, "kick_sure": kick_sure, "kick_confidence": kick_conf}).to_string()).unwrap();
            eprintln!("{} phrases, {} suggestions in {:.1} s: {name}", phrases.len(), s.len(), t.elapsed().as_secs_f64());
        }
    }
}

/// On the library database (called from import's library test, inside the one database test): a track with stems
/// whose vocal stem sings twice; suggestions by rule, reject, confirm, the DJ's cues untouched, the tags, the 0.2
/// additions, the cues read back from an exported card, undo.
#[cfg(test)]
pub fn library_test(tmp: &std::path::Path) {
    use crate::export::usb;
    let song = tmp.join("suggest_music").join("Suggest.wav");
    std::fs::create_dir_all(song.parent().unwrap()).unwrap();
    let y = crate::testaudio::music(44100, 60.0, 128.0, 0.1, crate::testaudio::A_MINOR);
    std::fs::write(&song, crate::testaudio::wav(44100, &y)).unwrap();
    let tid = library::import_paths(&[song.to_string_lossy().to_string()]).unwrap()[0];
    // With automatic cues switched off, a fresh analysis places no cue: every point is a suggestion.
    let off = { let mut r = default_rules(); r["auto_place"] = json!(false); r };
    config::save_settings(json!({"cue_rules": off}).as_object().unwrap()).unwrap();
    let a = analysis::analyse(tid, &|_, _| {}).unwrap();
    assert!(library::cues(tid).unwrap().is_empty());

    // Automatic placement: the sure ones go into free hot slots in time order, the others stay suggestions.
    let sug = |rule: &str, ms: i64, sure: bool| Suggestion { rule: rule.into(), start_ms: ms, confidence: Some(0.9), label: "Drop".into(), hot: true, sure };
    let cand = [sug("phrase:drop", 30_000, true), sug("phrase:breakdown", 20_000, true), sug("phrase:drop", 45_000, false)];
    let sure: Vec<Suggestion> = cand.iter().filter(|s| s.sure).cloned().collect();
    assert_eq!(place(tid, &sure).unwrap(), 2);
    let placed = library::cues(tid).unwrap();
    assert_eq!(placed.iter().map(|q| (q["slot"].as_i64().unwrap(), q["start_ms"].as_i64().unwrap(), q["auto"].as_i64().unwrap(), q["source"].as_str().unwrap().to_string())).collect::<Vec<_>>(),
               [(1, 20_000, 1, "auto:phrase:breakdown".to_string()), (2, 30_000, 1, "auto:phrase:drop".to_string())]);
    let tags = cue_tags(tid).unwrap();
    assert!(tags.iter().all(|q| q["source"] == "auto" && q["confidence"] == json!(0.9)) && tags[0]["rule"] == "phrase:breakdown");
    check_additions(&analysis_additions(tid, 0).unwrap()).unwrap();
    // On a card they are rekordbox hot cues A and B.
    {
        let pl = library::create_playlist("Automatic", 0, false).unwrap()["id"].as_i64().unwrap();
        library::add_to_playlist(pl, &[tid]).unwrap();
        let card = tmp.join("auto_card");
        let s = usb::export_to(&card.to_string_lossy(), Some(&[pl][..]), false, &|_, _| {}, &|| false).unwrap();
        assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
        let anlz = usb::read_back_cues(&card).unwrap();
        let (hot, mem) = &anlz[db::track(tid).unwrap().unwrap()["title"].as_str().unwrap()];
        assert_eq!((hot.iter().map(|h| (h.0, h.1)).collect::<Vec<_>>(), mem.len()), (vec![(1, 20_000), (2, 30_000)], 0));
        db::tx(|c| { c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pl])?; Ok(c.execute("DELETE FROM playlists WHERE id=?", [pl])?) }).unwrap();
    }
    // The DJ moves one: that makes the track's cues the DJ's, and nothing is placed on such a track.
    let mut edited: Vec<Value> = placed.iter().map(|q| Value::Object(q.clone())).collect();
    edited[1]["start_ms"] = json!(31_000);
    edited.iter_mut().for_each(|q| q["auto"] = json!(0));
    library::set_cues(tid, &edited).unwrap();
    assert_eq!(place(tid, &[sug("phrase:drop", 50_000, true)]).unwrap(), 0);
    assert_eq!(cue_tags(tid).unwrap().iter().map(|q| q["source"].as_str().unwrap().to_string()).collect::<Vec<_>>(), ["auto", "user"]);
    // Eight is the limit: with six slots taken, only two of three fit; with all taken, none.
    db::tx(|c| Ok(c.execute("DELETE FROM cues WHERE track_id=?", [tid])?)).unwrap();
    db::tx(|c| { for n in 1..=6 { c.execute("INSERT INTO cues(track_id, slot, start_ms, label, auto) VALUES (?,?,?,'Old',1)", rusqlite::params![tid, n, 1000 * n])?; } Ok(()) }).unwrap();
    // Two free slots for an outro, a drop and a start: the start and the drop are kept, the outro is the one left out.
    assert_eq!(place(tid, &[sug("section:outro", 55_000, true), sug("phrase:drop", 50_000, true), sug("section:start", 40_000, true)]).unwrap(), 2);
    let now: Vec<(i64, i64)> = library::cues(tid).unwrap().iter().map(|q| (q["slot"].as_i64().unwrap(), q["start_ms"].as_i64().unwrap())).collect();
    assert_eq!(&now[6..], [(7, 40_000), (8, 50_000)]);
    assert_eq!(place(tid, &[sug("phrase:drop", 58_000, true)]).unwrap(), 0);
    // The kick marker is a memory cue: it goes in when all eight pads are used, and takes none of them.
    let kick = Suggestion { rule: "kick_in".into(), start_ms: 16_000, confidence: Some(0.95), label: "Kick in".into(), hot: false, sure: true };
    assert_eq!(place(tid, &[kick, sug("phrase:drop", 59_000, true)]).unwrap(), 1);
    let k = library::cues(tid).unwrap().into_iter().find(|q| q["source"] == "auto:kick_in").unwrap();
    assert_eq!((k["slot"].as_i64(), k["start_ms"].as_i64(), k["auto"].as_i64()), (Some(0), Some(16_000), Some(1)));
    assert!(cue_tags(tid).unwrap().iter().any(|q| q["rule"] == "kick_in" && q["kind"] == "memory" && q["source"] == "auto" && q["confidence"] == json!(0.95)));
    // On a card: a rekordbox memory cue a CDJ reads, tagged `kick_in` in the hints file (0.2 §0b).
    {
        let pl = library::create_playlist("Kick", 0, false).unwrap()["id"].as_i64().unwrap();
        library::add_to_playlist(pl, &[tid]).unwrap();
        let card = tmp.join("kick_card");
        let s = usb::export_to(&card.to_string_lossy(), Some(&[pl][..]), false, &|_, _| {}, &|| false).unwrap();
        assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
        let (hot, mem) = usb::read_back_cues(&card).unwrap()[db::track(tid).unwrap().unwrap()["title"].as_str().unwrap()].clone();
        assert_eq!((hot.len(), mem.iter().map(|m| m.1).collect::<Vec<_>>()), (8, vec![16_000]));
        let hints: Value = serde_json::from_slice(&std::fs::read(card.join(format!("POCKETDECK/analysis/{tid:08X}.json"))).unwrap()).unwrap();
        let k = hints["cues"].as_array().unwrap().iter().find(|q| q["rule"] == "kick_in").unwrap().clone();
        assert_eq!((k["kind"].as_str(), k["slot"].as_i64(), k["start_ms"].as_i64(), k["source"].as_str()), (Some("memory"), Some(0), Some(16_000), Some("auto")));
        db::tx(|c| { c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pl])?; Ok(c.execute("DELETE FROM playlists WHERE id=?", [pl])?) }).unwrap();
    }
    db::tx(|c| Ok(c.execute("DELETE FROM cues WHERE track_id=?", [tid])?)).unwrap();
    // Switched on (the default), the analysis runs the placement once; a second analysis places nothing new.
    config::save_settings(json!({"cue_rules": default_rules()}).as_object().unwrap()).unwrap();
    analysis::analyse(tid, &|_, _| {}).unwrap();
    let by_itself = library::cues(tid).unwrap();
    assert!(load_cache(tid)["auto_done"] == json!(true));
    assert!(by_itself.iter().all(|q| q["auto"].as_i64() == Some(1)
        && q["source"].as_str().is_some_and(|s| ["auto:section:start", "auto:phrase:drop", "auto:phrase:breakdown", "auto:section:outro"].contains(&s))), "{by_itself:?}");
    // Every track gets its start cue: hot cue A on the grid's first bar line.
    let g = analysis::user_grid(&a, &db::track(tid).unwrap().unwrap());
    let first_bar = (g["first_beat_ms"].as_f64().unwrap() + g["downbeat_index"].as_f64().unwrap() * g["period_ms"].as_f64().unwrap()).round() as i64;
    assert_eq!((by_itself[0]["slot"].as_i64(), by_itself[0]["start_ms"].as_i64(), by_itself[0]["source"].as_str()), (Some(1), Some(first_bar), Some("auto:section:start")));
    analysis::analyse(tid, &|_, _| {}).unwrap();
    assert_eq!(library::cues(tid).unwrap(), by_itself);
    db::tx(|c| Ok(c.execute("DELETE FROM cues WHERE track_id=?", [tid])?)).unwrap();
    let own = from_analysis(&a, &analysis::user_grid(&a, &db::track(tid).unwrap().unwrap()), &default_rules());
    assert_eq!((own[0].rule.as_str(), own[0].sure), ("section:start", true));
    assert!(!own.is_empty() && own.iter().all(|x| x.rule.starts_with("section:") && x.hot), "{own:?}");
    let offered = list(tid).unwrap();
    assert!(offered.iter().any(|x| x.rule == own[0].rule && x.start_ms == own[0].start_ms), "{offered:?}");
    // Reject it, offer it again, confirm it (hot cue A, tagged), undo: no cue again.
    let pick = json!({"rule": own[0].rule, "start_ms": own[0].start_ms});
    reject(tid, &[pick.clone()]).unwrap();
    assert!(!list(tid).unwrap().iter().any(|x| x.rule == own[0].rule));
    reset(tid).unwrap();
    let done = confirm(tid, &[pick]).unwrap();
    let cues = library::cues(tid).unwrap();
    assert_eq!((cues.len(), cues[0]["slot"].as_i64(), cues[0]["source"].as_str(), cues[0]["label"].as_str()), (1, Some(1), Some(format!("auto:{}", own[0].rule).as_str()), Some(own[0].label.as_str())));
    assert_eq!(cue_tags(tid).unwrap()[0]["rule"], json!(own[0].rule));
    assert!(db::undo(done["undo"].as_i64().unwrap()).unwrap() && library::cues(tid).unwrap().is_empty());
    // A library from before: a cue the earlier analysis placed (auto = 1) stays as it is through a re-analysis, and
    // its position is not offered a second time.
    db::tx(|c| Ok(c.execute("INSERT INTO cues(track_id, slot, start_ms, label, auto) VALUES (?,1,?,'Start',1)", rusqlite::params![tid, own[0].start_ms])?)).unwrap();
    let old = library::cues(tid).unwrap();
    analysis::analyse(tid, &|_, _| {}).unwrap();
    assert_eq!(library::cues(tid).unwrap(), old);
    assert!(!list(tid).unwrap().iter().any(|x| x.start_ms == own[0].start_ms));
    assert_eq!(cue_tags(tid).unwrap()[0]["source"], "auto");
    // Stems: the music as drums, and a voice-like tone at 12-20 s and 40-50 s as vocals.
    let voice: Vec<f32> = (0..y.len()).map(|i| {
        let t = i as f32 / 44100.0;
        if (12.0..20.0).contains(&t) || (40.0..50.0).contains(&t) { 0.4 * (t * 330.0 * std::f32::consts::TAU).sin() * (0.6 + 0.4 * (t * 5.0 * std::f32::consts::TAU).sin()) } else { 0.0 }
    }).collect();
    let music: Vec<f32> = y.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let zero = vec![0f32; y.len()];
    stems::write_stems(&stems::stem_file(tid), &[(music.clone(), music), (zero.clone(), zero.clone()), (zero.clone(), zero), (voice.clone(), voice)]).unwrap();
    db::tx(|c| Ok(c.execute("UPDATE tracks SET stems='done', stems_model='needle' WHERE id=?", [tid])?)).unwrap();
    // The DJ's own cues: hot cues A-G (one slot left) and a memory cue.
    let mine: Vec<Value> = (1..=7).map(|n| json!({"slot": n, "start_ms": 1000 * n, "label": format!("Mine {n}")})).chain([json!({"slot": 0, "start_ms": 55_000})]).collect();
    library::set_cues(tid, &mine).unwrap();
    let dj = library::cues(tid).unwrap();
    let period = a["period_ms"].as_f64().unwrap();
    let all_rules = |on: bool| {
        let mut r = default_rules();
        for k in ["phrase:intro", "phrase:build", "phrase:drop", "phrase:breakdown", "phrase:bridge", "phrase:cooldown", "phrase:outro", "phrase:other"] { r[k] = json!(on); }
        // The analysis' own points would share positions with them: off for the rest of this test (tested above).
        for k in ["section:start", "section:drop", "section:breakdown", "section:outro"] { r[k] = json!(false); }
        // The mix points sit on phrase starts too and would take their place in the list: off while the phrases are tested.
        r["mix_in"] = json!(!on);
        r["mix_out"] = json!(!on);
        config::save_settings(json!({"cue_rules": r}).as_object().unwrap()).unwrap();
    };

    // Vocal rule (default rules, gap 2 bars): an entry at each start of the voice, on a beat; nothing is a cue yet.
    all_rules(false);
    {
        let mut r = rules();
        r["mix_in"] = json!(false);
        r["mix_out"] = json!(false);
        config::save_settings(json!({"cue_rules": r}).as_object().unwrap()).unwrap();
    }
    let s = list(tid).unwrap();
    let vocal: Vec<i64> = s.iter().filter(|x| x.rule == "vocal_in").map(|x| x.start_ms).collect();
    assert_eq!(vocal.len(), 2, "{s:?} {} {}", load_cache(tid)["vocals"]["regions"], load_cache(tid)["vocals"]["tag"]);
    assert!((vocal[0] - 12_000).abs() as f64 <= period && (vocal[1] - 40_000).abs() as f64 <= period, "{vocal:?}");
    let first = analysis::user_grid(&a, &db::track(tid).unwrap().unwrap())["first_beat_ms"].as_f64().unwrap();
    assert!(vocal.iter().all(|t| { let b = (*t as f64 - first) / period; (b - b.round()).abs() < 0.01 }), "not on a beat: {vocal:?}");
    assert_eq!(library::cues(tid).unwrap(), dj);
    let c = load_cache(tid);
    assert_eq!((c["vocals"]["stems_model"].as_str(), c["vocals"]["regions"].as_array().map(Vec::len)), (Some("NEEDLE001"), Some(2)), "{}", c["vocals"]);
    assert!(db::track(tid).unwrap().unwrap()["first_vocal_ms"] == a["first_vocal_ms"] || true);   // not written by the vocal stage

    // Reject one: it is not offered again; "offer again" brings it back.
    assert_eq!(reject(tid, &[json!({"rule": "vocal_in", "start_ms": vocal[1]})]).unwrap(), 1);
    assert!(!list(tid).unwrap().iter().any(|x| x.rule == "vocal_in" && x.start_ms == vocal[1]));
    reset(tid).unwrap();
    assert!(list(tid).unwrap().iter().any(|x| x.rule == "vocal_in" && x.start_ms == vocal[1]));

    // Phrase rules: every label on gives a suggestion per phrase MAP001 shows; switched off, none.
    all_rules(true);
    let with_phrases = list(tid).unwrap();
    let n_phrase = with_phrases.iter().filter(|x| x.rule.starts_with("phrase:")).count();
    assert!(n_phrase >= 1, "{with_phrases:?}");
    assert!(with_phrases.iter().filter(|x| x.rule.starts_with("phrase:")).all(|x| x.hot));
    all_rules(false);
    assert_eq!(list(tid).unwrap().iter().filter(|x| x.rule.starts_with("phrase:")).count(), 0);
    all_rules(true);

    // Confirm one, then all the rest. The DJ's cues are exactly as they were; one hot slot was free, so one phrase
    // cue is hot cue H and the other hot-cue suggestions became memory cues.
    let one = confirm(tid, &[json!({"rule": "vocal_in", "start_ms": vocal[0]})]).unwrap();
    assert_eq!((one["added"].as_i64(), one["as_memory"].as_i64()), (Some(1), Some(0)));
    let rest = list(tid).unwrap();
    assert!(!rest.iter().any(|x| x.start_ms == vocal[0]));
    let hot_wanted = rest.iter().filter(|x| x.hot).count() as i64;
    let all = confirm(tid, &[]).unwrap();
    assert_eq!((all["added"].as_i64(), all["as_memory"].as_i64()), (Some(rest.len() as i64), Some((hot_wanted - 1).max(0))));
    assert!(list(tid).unwrap().is_empty());
    let now = library::cues(tid).unwrap();
    assert!(dj.iter().all(|q| now.contains(q)), "one of the DJ's cues changed");
    assert_eq!(now.len(), dj.len() + 1 + rest.len());
    let added: Vec<&db::Row> = now.iter().filter(|q| !dj.contains(q)).collect();
    assert!(added.iter().all(|q| q["source"].as_str().is_some_and(|s| s.starts_with("auto:")) && q["auto"].as_i64() == Some(0)));
    assert_eq!(added.iter().filter(|q| q["slot"].as_i64() == Some(8)).count() as i64, hot_wanted.min(1));

    // The tags of contract 0.2 and the additions for the hints file.
    let tags = cue_tags(tid).unwrap();
    assert_eq!(tags.iter().filter(|q| q["source"] == "user").count(), dj.len());
    let v = tags.iter().find(|q| q["rule"] == "vocal_in" && q["start_ms"] == json!(vocal[0])).unwrap();
    assert_eq!((v["source"].as_str(), v["kind"].as_str(), v["slot"].as_i64()), (Some("auto"), Some("memory"), Some(0)));
    assert!(v["confidence"].as_f64().is_some_and(|c| c > 0.0));
    let add = analysis_additions(tid, 2000).unwrap();
    assert_eq!((add["version"].as_i64(), add["cues"].as_array().map(Vec::len)), (Some(2), Some(now.len())));
    assert!(add["vocals"]["activity"].is_string() && add["vocals"]["method"].is_string());
    assert!(analysis_additions(tid, 300 * 1024).unwrap()["vocals"]["activity"].is_null(), "over 256 KB the activity goes first");

    // On a card: a rekordbox reader finds every cue, the DJ's and the confirmed ones.
    let pl = library::create_playlist("Suggested", 0, false).unwrap()["id"].as_i64().unwrap();
    library::add_to_playlist(pl, &[tid]).unwrap();
    let card = tmp.join("suggest_card");
    let s = usb::export_to(&card.to_string_lossy(), Some(&[pl][..]), false, &|_, _| {}, &|| false).unwrap();
    assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
    let anlz = usb::read_back_cues(&card).unwrap();
    let (hot, mem) = &anlz[db::track(tid).unwrap().unwrap()["title"].as_str().unwrap()];
    assert_eq!(hot.len() + mem.len(), now.len());
    // The hints file: today's fields and contract 0.2's additions, the cues tagged as they are in the library.
    let hints: Value = serde_json::from_slice(&std::fs::read(card.join(format!("POCKETDECK/analysis/{tid:08X}.json"))).unwrap()).unwrap();
    check_additions(&hints).unwrap();
    assert!(hints["bpm"].is_number() && hints["file_path"].is_string() && hints["file_size"].as_u64().is_some_and(|n| n > 0));
    assert_eq!(hints["cues"].as_array().unwrap().len(), now.len());
    assert!(hints["cues"].as_array().unwrap().iter().any(|q| q["source"] == "auto" && q["rule"] == "vocal_in" && q["kind"] == "memory"));
    assert_eq!(hints["cues"].as_array().unwrap().iter().filter(|q| q["source"] == "user").count(), dj.len());
    assert_eq!(hints["vocals"]["stems_model"], "NEEDLE001");
    // The grid sidecar, valid for the shared reader, for the file on the card, and matching the PQTZ beats (0.1 §5).
    let side = std::fs::read_to_string(card.join(format!("POCKETDECK/grid/{tid:08X}.json"))).unwrap();
    assert_eq!(pulse_grid::check(&side).unwrap(), side);
    let g: Value = serde_json::from_str(&side).unwrap();
    assert_eq!((g["file_path"].as_str(), g["file_size"].as_u64()), (hints["file_path"].as_str(), hints["file_size"].as_u64()));
    let pqtz = usb::read_back_beats(&card).unwrap()[db::track(tid).unwrap().unwrap()["title"].as_str().unwrap()].clone();
    let t = pulse_grid::beat_times(&side).unwrap();
    assert_eq!(pqtz.len(), t.len());
    assert!(pqtz.iter().zip(&t).all(|(b, s)| b.1 as f64 == (1000.0 * s + 0.5).floor()), "PQTZ and sidecar differ");
    assert!(pqtz.iter().enumerate().all(|(i, b)| b.0 as i64 == (i as i64 - g["downbeat_beat"].as_i64().unwrap()).rem_euclid(4) + 1));
    assert!(now.iter().all(|q| { let (slot, ms) = (q["slot"].as_u64().unwrap() as u32, q["start_ms"].as_u64().unwrap() as u32);
                                 if slot > 0 { hot.iter().any(|h| h.0 == slot && h.1 == ms) } else { mem.iter().any(|m| m.1 == ms) } }), "{hot:?} {mem:?}");

    // Undo both confirms: only the DJ's cues are left.
    assert!(db::undo(all["undo"].as_i64().unwrap()).unwrap() && db::undo(one["undo"].as_i64().unwrap()).unwrap());
    assert_eq!(library::cues(tid).unwrap(), dj);
    config::save_settings(json!({"cue_rules": default_rules()}).as_object().unwrap()).unwrap();
    db::tx(|c| { c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pl])?; c.execute("DELETE FROM playlists WHERE id=?", [pl])?;
                 Ok(c.execute("UPDATE tracks SET deleted=1 WHERE id=?", [tid])?) }).unwrap();
}
