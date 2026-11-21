//! Show automation: OSC lanes per track (the format is docs/OSC.md, section 1).
//!
//! A track can carry lanes that drive lights or visuals while it plays:
//!   - an **envelope** is a value that moves with the music (light intensity, a filter), sent when it changes;
//!   - a **message lane** holds one-off messages at set times (a scene change on the drop).
//!
//! This module checks and stores the lanes (table `osc_lanes`, one JSON list per track, undoable like
//! cues), drafts lanes from the analysis (the "auto" in AUTO/PILOT), plays them to the OSC targets while
//! the preview player plays ("audition", with the same rules the deck uses), and encodes the OSC packets.
//! The export writes the same lanes to the card (src/export/usb.rs) and DECK001 plays them there.
//!
//! The OSC encoder is hand-written: the lanes only need int32, float32 and string arguments, which is
//! about thirty lines, so a crate would add more than it saves.

use anyhow::{anyhow, Result};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, Once};
use std::time::{Duration, Instant};

use crate::db::{self, Row};
use crate::{analysis, config};

/// The five target names, as OSC/PILOT and Syndicate name them.
pub const TARGET_NAMES: [&str; 5] = ["A", "B", "C", "D", "E"];
/// Generous limits that keep a typo (or a runaway draft) from making a lane file the deck chokes on.
const MAX_LANES: usize = 32;
const MAX_POINTS: usize = 20_000;
const MAX_ARGS: usize = 8;

// ── The lane format (docs/OSC.md section 1) ──────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Lane {
    Envelope(Envelope),
    Message(MessageLane),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    #[serde(default)]
    pub name: String,
    pub address: String,
    #[serde(rename = "type", default)]
    pub value_type: ValueType,
    #[serde(default)]
    pub min: f64,
    #[serde(default = "one")]
    pub max: f64,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub points: Vec<Point>,
}

fn one() -> f64 {
    1.0
}

/// What an envelope sends: an OSC float (`f`) or the value rounded to an OSC int (`i`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValueType {
    #[default]
    Float,
    Int,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point {
    #[serde(deserialize_with = "track_ms")]
    pub t_ms: u64,
    /// Normalised 0..1; the value sent is min + v × (max − min).
    pub v: f64,
    /// How the value travels from this point to the next.
    #[serde(default)]
    pub curve: Curve,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Curve {
    #[default]
    Linear,
    /// Hold this value until the next point.
    Step,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MessageLane {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub messages: Vec<Message>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    #[serde(deserialize_with = "track_ms")]
    pub t_ms: u64,
    pub address: String,
    #[serde(default)]
    pub args: Vec<Arg>,
}

/// An OSC argument. In JSON a whole number is an int (`i`), any other number a float (`f`), text a string (`s`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Arg {
    Int(i64),
    Float(f64),
    Str(String),
}

/// Track time in ms: any number 0 or more, rounded (the UI works in fractions of a ms while dragging).
fn track_ms<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let v = f64::deserialize(d)?;
    if !(v.is_finite() && v >= 0.0) {
        return Err(serde::de::Error::custom("a time must be 0 ms or later"));
    }
    Ok(v.round() as u64)
}

/// An OSC address: starts with `/`, no spaces and none of the characters OSC reserves for patterns.
pub fn valid_address(a: &str) -> bool {
    a.starts_with('/') && a.len() > 1 && a.len() <= 200
        && !a.chars().any(|c| c.is_whitespace() || c.is_control() || "#*,?[]{}".contains(c))
}

impl Lane {
    fn targets(&self) -> &[String] {
        match self { Lane::Envelope(e) => &e.targets, Lane::Message(m) => &m.targets }
    }
    fn muted(&self) -> bool {
        match self { Lane::Envelope(e) => e.muted, Lane::Message(m) => m.muted }
    }
}

/// Check lanes from the UI (or a draft) and put them in the stored shape: names trimmed, points and
/// messages sorted by time, values in range. Anything that can't be fixed is refused, in plain words.
pub fn clean(mut lanes: Vec<Lane>) -> Result<Vec<Lane>> {
    if lanes.len() > MAX_LANES {
        return Err(anyhow!("A track can have up to {MAX_LANES} OSC lanes"));
    }
    for (i, lane) in lanes.iter_mut().enumerate() {
        let n = i + 1;
        let fix_name = |name: &mut String| {
            *name = name.trim().chars().take(40).collect();
            if name.is_empty() {
                *name = format!("Lane {n}");
            }
        };
        let check_targets = |targets: &mut Vec<String>, name: &str| -> Result<()> {
            let mut seen = vec![];
            for t in targets.iter() {
                let t = t.trim().to_uppercase();
                if !TARGET_NAMES.contains(&t.as_str()) {
                    return Err(anyhow!("{name}: “{t}” isn't a target. Targets are A to E"));
                }
                if !seen.contains(&t) {
                    seen.push(t);
                }
            }
            seen.sort();
            *targets = seen;
            Ok(())
        };
        match lane {
            Lane::Envelope(e) => {
                fix_name(&mut e.name);
                let name = e.name.clone();
                if !valid_address(&e.address) {
                    return Err(anyhow!("{name}: the address must start with / and can't contain spaces or # * , ? [ ] {{ }}"));
                }
                if !(e.min.is_finite() && e.max.is_finite()) {
                    return Err(anyhow!("{name}: the lowest and highest values must be numbers"));
                }
                check_targets(&mut e.targets, &name)?;
                if e.points.len() > MAX_POINTS {
                    return Err(anyhow!("{name}: too many points (up to {MAX_POINTS})"));
                }
                for p in &mut e.points {
                    if !p.v.is_finite() {
                        return Err(anyhow!("{name}: a point has no value"));
                    }
                    p.v = p.v.clamp(0.0, 1.0);
                }
                e.points.sort_by_key(|p| p.t_ms);         // stable: two points at one time keep their order (a jump)
            }
            Lane::Message(m) => {
                fix_name(&mut m.name);
                let name = m.name.clone();
                check_targets(&mut m.targets, &name)?;
                if m.messages.len() > MAX_POINTS {
                    return Err(anyhow!("{name}: too many messages (up to {MAX_POINTS})"));
                }
                for msg in &mut m.messages {
                    msg.address = msg.address.trim().to_string();
                    if !valid_address(&msg.address) {
                        return Err(anyhow!("{name}: “{}” isn't an OSC address. It must start with / and can't contain spaces or # * , ? [ ] {{ }}", msg.address));
                    }
                    if msg.args.len() > MAX_ARGS {
                        return Err(anyhow!("{name}: a message can have up to {MAX_ARGS} values"));
                    }
                    for a in &msg.args {
                        match a {
                            Arg::Int(v) if i32::try_from(*v).is_err() => return Err(anyhow!("{name}: {v} is too big for an OSC whole number")),
                            Arg::Float(v) if !v.is_finite() => return Err(anyhow!("{name}: a value isn't a number")),
                            Arg::Str(s) if s.contains('\0') || s.len() > 200 => return Err(anyhow!("{name}: a text value is too long")),
                            _ => {}
                        }
                    }
                }
                m.messages.sort_by_key(|msg| msg.t_ms);
            }
        }
    }
    Ok(lanes)
}

// ── Playing lanes: the deck's rules ──────────────────────────────────────────

impl Envelope {
    /// The normalised value (0..1) at track time `t_ms`. Before the first point the first value holds,
    /// after the last the last; between two points a `linear` point slides to the next, a `step` holds.
    pub fn level_at(&self, t_ms: f64) -> Option<f64> {
        let (first, last) = (self.points.first()?, self.points.last()?);
        // Index of the first point after t: points[i-1] <= t < points[i].
        let i = self.points.partition_point(|p| p.t_ms as f64 <= t_ms);
        if i == 0 {
            return Some(first.v);
        }
        if i == self.points.len() {
            return Some(last.v);
        }
        let (a, b) = (&self.points[i - 1], &self.points[i]);
        Some(match a.curve {
            Curve::Step => a.v,
            // a.t_ms <= t < b.t_ms, so the span is never zero here.
            Curve::Linear => a.v + (b.v - a.v) * (t_ms - a.t_ms as f64) / (b.t_ms - a.t_ms) as f64,
        })
    }

    /// The OSC argument sent at `t_ms`: min + v × (max − min), rounded to an int for `"int"`. Floats are
    /// kept at float32 precision (what goes on the wire), so "has it changed" compares what is sent.
    pub fn value_at(&self, t_ms: f64) -> Option<Arg> {
        let v = self.min + self.level_at(t_ms)? * (self.max - self.min);
        Some(match self.value_type {
            ValueType::Int => Arg::Int(v.round().clamp(i32::MIN as f64, i32::MAX as f64) as i64),
            ValueType::Float => Arg::Float(v as f32 as f64),
        })
    }
}

/// A message at `t_ms` fires when playback crosses it going forward in normal play: the previous position
/// is before it, the new one at or after it, and less than a second passed between the two (a bigger step
/// is a seek or a jump, which fires nothing).
pub fn crossed(prev_ms: f64, now_ms: f64, t_ms: f64) -> bool {
    prev_ms < t_ms && t_ms <= now_ms && now_ms - prev_ms < 1000.0
}

/// One OSC message to send, and the lane targets it goes to.
#[derive(Clone, Debug, PartialEq)]
pub struct Send {
    pub targets: Vec<String>,
    pub address: String,
    pub args: Vec<Arg>,
}

/// Plays lanes against a moving playhead, with the rules in docs/OSC.md ("What the deck does with
/// lanes"). The caller steps it at most 50 times a second while playing (that is the rate limit).
#[derive(Default)]
pub struct Runner {
    last_ms: Option<f64>,
    sent: Vec<Option<Arg>>,
}

impl Runner {
    /// Playback (re)starts, or the lanes changed: the next step sends every envelope and fires nothing.
    pub fn reset(&mut self) {
        self.last_ms = None;
        self.sent.clear();
    }

    pub fn last_ms(&self) -> Option<f64> {
        self.last_ms
    }

    /// Playback is now at `now_ms`. `jumped` marks a seek, cue jump or loop wrap: messages between the
    /// old and new position don't fire (and a loop wrap re-arms the ones inside the loop, because the
    /// next pass crosses them again). Envelopes are sent when their value changed.
    pub fn step(&mut self, lanes: &[Lane], now_ms: f64, jumped: bool) -> Vec<Send> {
        self.sent.resize(lanes.len(), None);
        let mut out = vec![];
        for (i, lane) in lanes.iter().enumerate() {
            if lane.muted() || lane.targets().is_empty() {
                self.sent[i] = None;                     // so unmuting sends the value at once
                continue;
            }
            match lane {
                Lane::Envelope(e) => {
                    let Some(v) = e.value_at(now_ms) else { continue };
                    if self.sent[i].as_ref() != Some(&v) {
                        out.push(Send { targets: e.targets.clone(), address: e.address.clone(), args: vec![v.clone()] });
                        self.sent[i] = Some(v);
                    }
                }
                Lane::Message(m) => {
                    let Some(prev) = self.last_ms.filter(|_| !jumped) else { continue };
                    // Messages are sorted, so only the window (prev, now] needs looking at.
                    let from = m.messages.partition_point(|msg| msg.t_ms as f64 <= prev);
                    for msg in m.messages[from..].iter().take_while(|msg| msg.t_ms as f64 <= now_ms) {
                        if crossed(prev, now_ms, msg.t_ms as f64) {
                            out.push(Send { targets: m.targets.clone(), address: msg.address.clone(), args: msg.args.clone() });
                        }
                    }
                }
            }
        }
        self.last_ms = Some(now_ms);
        out
    }
}

// ── OSC 1.0 encoding ─────────────────────────────────────────────────────────

/// Append `s` as an OSC string: the bytes, a NUL, then NULs up to a multiple of four bytes.
fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// One OSC message: address, type tags (`,ifs`), then the arguments big-endian.
pub fn encode(address: &str, args: &[Arg]) -> Vec<u8> {
    let mut out = Vec::with_capacity(address.len() + 8 + args.len() * 8);
    put_str(&mut out, address);
    let tags: String = std::iter::once(',')
        .chain(args.iter().map(|a| match a { Arg::Int(_) => 'i', Arg::Float(_) => 'f', Arg::Str(_) => 's' }))
        .collect();
    put_str(&mut out, &tags);
    for a in args {
        match a {
            Arg::Int(v) => out.extend_from_slice(&(*v as i32).to_be_bytes()),
            Arg::Float(v) => out.extend_from_slice(&(*v as f32).to_be_bytes()),
            Arg::Str(s) => put_str(&mut out, s),
        }
    }
    out
}

// ── Storage (table osc_lanes, see db.rs) ─────────────────────────────────────

/// Bumped on every change to lanes or OSC settings, so the audition thread knows to reload.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Lanes or OSC settings changed: wake the audition thread (starting it the first time) to reload them.
pub fn touch() {
    start();
    GENERATION.fetch_add(1, Ordering::SeqCst);
    // Take the lock once, so a thread between checking the generation and waiting can't miss this wake-up.
    drop(AUDITION.0.lock().unwrap_or_else(|e| e.into_inner()));
    AUDITION.1.notify_all();
}

/// A track's lanes, as stored (an empty list when it has none).
pub fn lanes(track_id: i64) -> Result<Vec<Lane>> {
    let row = db::one("SELECT lanes FROM osc_lanes WHERE track_id=?", &[json!(track_id)])?;
    Ok(match row.as_ref().and_then(|r| r["lanes"].as_str()) {
        Some(text) => serde_json::from_str(text)?,
        None => vec![],
    })
}

/// Replace a track's lanes (checked first) as one undoable change. Returns the history id for Undo.
pub fn set_lanes(track_id: i64, new: Vec<Lane>, action: &str) -> Result<(Vec<Lane>, i64)> {
    let new = clean(new)?;
    let text = serde_json::to_string(&new)?;
    let hid = db::tx(|c| {
        let before: Option<String> = c.query_row("SELECT lanes FROM osc_lanes WHERE track_id=?", [track_id], |r| r.get(0)).ok();
        let before: Value = before.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!([]));
        if new.is_empty() {
            c.execute("DELETE FROM osc_lanes WHERE track_id=?", [track_id])?;
        } else {
            c.execute("INSERT INTO osc_lanes(track_id, lanes) VALUES (?, ?) ON CONFLICT(track_id) DO UPDATE SET lanes=excluded.lanes",
                      rusqlite::params![track_id, text])?;
        }
        db::log(c, action, json!({"track_id": track_id, "lanes": new.len()}),
                Some(json!({"kind": "osc_lanes_restore", "track_id": track_id, "lanes": before})))
    })?;
    touch();
    Ok((new, hid))
}

/// Settings → OSC: the five targets, checked. A target needs a host to be used; the port is 1..65535.
pub fn clean_targets(v: &Value) -> Result<Value> {
    let list = v.as_array().ok_or_else(|| anyhow!("OSC targets must be a list"))?;
    let mut out = vec![];
    for name in TARGET_NAMES {
        // A target left out keeps its default (no host, off).
        let find = |l: &[Value]| l.iter().find(|t| t["name"].as_str() == Some(name)).cloned();
        let t = find(list).or_else(|| find(config::defaults()["osc_targets"].as_array()?)).unwrap_or(json!({}));
        let host = t["host"].as_str().unwrap_or("").trim().to_string();
        if host.chars().any(|c| c.is_whitespace() || c == '/') {
            return Err(anyhow!("OSC target {name}: “{host}” isn't an address. Use an IP address such as 192.168.1.50, or a computer name"));
        }
        let port = t["port"].as_f64().unwrap_or(0.0);
        if !(1.0..=65535.0).contains(&port) || port.fract() != 0.0 {
            return Err(anyhow!("OSC target {name}: the port is a whole number from 1 to 65535"));
        }
        out.push(json!({"name": name, "host": host, "port": port as u16, "enabled": t["enabled"].as_bool().unwrap_or(false) && !host.is_empty()}));
    }
    Ok(json!(out))
}

/// The targets written to POCKETDECK/osc.json: the ones with a host (the deck can't use the others).
pub fn card_targets() -> Vec<Value> {
    let s = config::load_settings();
    clean_targets(&s["osc_targets"]).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default()
        .into_iter().filter(|t| t["host"].as_str().is_some_and(|h| !h.is_empty())).collect()
}

/// One lane file, POCKETDECK/osc/xxxxxxxx.json.
pub fn lane_file(file_path: &str, duration_ms: f64, lanes: &[Lane]) -> Value {
    json!({"version": 1, "file_path": file_path, "duration_ms": duration_ms.round() as u64, "lanes": lanes})
}

// ── Draft from the analysis ──────────────────────────────────────────────────

const DRAFT_TARGETS: [&str; 1] = ["A"];

fn targets() -> Vec<String> {
    DRAFT_TARGETS.iter().map(|s| s.to_string()).collect()
}

fn point(t_ms: f64, v: f64, curve: Curve) -> Point {
    Point { t_ms: t_ms.max(0.0).round() as u64, v: (v.clamp(0.0, 1.0) * 100.0).round() / 100.0, curve }
}

fn msg(t_ms: f64, address: &str, args: Vec<Arg>) -> Message {
    Message { t_ms: t_ms.max(0.0).round() as u64, address: address.into(), args }
}

/// Propose lanes from a track's analysis `a` and its library row `t` (for the beat grid nudge and the
/// near-silence at the start and end). Four lanes, all to target A, with generic addresses you can change:
///
/// - **Intensity** (`/dkprp/intensity`, float 0..1): follows section energy, scaled so the loudest section
///   is 1. It holds through each section, ramps through a build into what follows, fades out over the outro,
///   and is 0 before the sound starts and after it ends.
/// - **Scenes** (`/dkprp/scene`, a text argument): a message at every section change, named by the section
///   ("intro", "build", "drop", "break", "outro"...), so drops, breakdowns and the outro each get one.
/// - **Strobe** (`/dkprp/strobe`): 1 on the first beat of every drop, 0 one bar later.
/// - **Pulse** (`/dkprp/pulse`, float 0..1): during drops, jumps to 1 on every beat and falls to 0 over half
///   a beat; 0 elsewhere.
pub fn draft(a: &Value, t: &Row) -> Result<Vec<Lane>> {
    let sections = a["sections"].as_array().cloned().unwrap_or_default();
    if sections.is_empty() {
        return Err(anyhow!("The analysis found no sections in this track, so there's nothing to draft from"));
    }
    let g = analysis::user_grid(a, t);
    let dur = a["duration_ms"].as_f64().unwrap_or(0.0);
    let (period, first_beat) = (g["period_ms"].as_f64().unwrap_or(0.0), g["first_beat_ms"].as_f64().unwrap_or(0.0));
    let bpb = g["beats_per_bar"].as_f64().unwrap_or(4.0);          // a bar: 4 beats, or the track's own meter
    let start = (t.get("lead_s").and_then(Value::as_f64).unwrap_or(0.0) * 1000.0).clamp(0.0, dur);
    let end = (dur - t.get("tail_s").and_then(Value::as_f64).unwrap_or(0.0) * 1000.0).clamp(start, dur);
    let f = |s: &Value, k: &str| s[k].as_f64().unwrap_or(0.0);
    let kind = |s: &Value| s["kind"].as_str().unwrap_or("").to_lowercase();
    let emax = sections.iter().map(|s| f(s, "energy")).fold(0.0, f64::max);
    let level = |s: &Value| if emax > 0.0 { (f(s, "energy") / emax).max(0.05) } else { 0.5 };

    // Intensity: one point per section, at its start (or where the sound starts, if later).
    let mut pts = vec![];
    if start > 0.0 {
        pts.push(point(0.0, 0.0, Curve::Step));
    }
    for (i, s) in sections.iter().enumerate() {
        let at = f(s, "start_ms").max(start);
        if at >= end {
            break;
        }
        // A build ramps into the next section; the last section (the outro, usually) fades out to the end.
        let ramps = kind(s) == "build" || i == sections.len() - 1;
        pts.push(point(at, level(s), if ramps { Curve::Linear } else { Curve::Step }));
    }
    pts.push(point(end, 0.0, Curve::Step));

    // Scenes: a message at every change of section kind.
    let mut scenes = vec![];
    let mut prev_kind = String::new();
    for s in &sections {
        let k = kind(s);
        if k != prev_kind {
            scenes.push(msg(f(s, "start_ms"), "/dkprp/scene", vec![Arg::Str(k.clone())]));
            prev_kind = k;
        }
    }

    // Strobe and Pulse: the drops, on the beat grid.
    let drops: Vec<(f64, f64)> = sections.iter().filter(|s| kind(s) == "drop").map(|s| (f(s, "start_ms"), f(s, "end_ms"))).collect();
    let mut strobe = vec![];
    let mut pulse = vec![point(0.0, 0.0, Curve::Step)];
    for &(s0, s1) in &drops {
        strobe.push(msg(s0, "/dkprp/strobe", vec![Arg::Int(1)]));
        strobe.push(msg((s0 + period * bpb).min(s1), "/dkprp/strobe", vec![Arg::Int(0)]));
        if period > 0.0 {
            // Every beat from the drop's start (beats are first_beat + k × period) to its end.
            let mut k = ((s0 - first_beat) / period - 1e-6).ceil().max(0.0);
            while first_beat + k * period < s1 {
                let b = first_beat + k * period;
                pulse.push(point(b, 1.0, Curve::Linear));
                pulse.push(point(b + period / 2.0, 0.0, Curve::Step));
                k += 1.0;
            }
        }
        pulse.push(point(s1, 0.0, Curve::Step));
    }

    let mut lanes = vec![
        Lane::Envelope(Envelope { name: "Intensity".into(), address: "/dkprp/intensity".into(), value_type: ValueType::Float,
                                  min: 0.0, max: 1.0, targets: targets(), muted: false, points: pts }),
        Lane::Message(MessageLane { name: "Scenes".into(), targets: targets(), muted: false, messages: scenes }),
    ];
    if !drops.is_empty() {
        lanes.push(Lane::Message(MessageLane { name: "Strobe".into(), targets: targets(), muted: false, messages: strobe }));
        lanes.push(Lane::Envelope(Envelope { name: "Pulse".into(), address: "/dkprp/pulse".into(), value_type: ValueType::Float,
                                             min: 0.0, max: 1.0, targets: targets(), muted: false, points: pulse }));
    }
    clean(lanes)
}

/// Add the draft to the track's lanes (nothing is replaced), as one undoable change.
pub fn add_draft(track_id: i64) -> Result<(Vec<Lane>, usize, i64)> {
    let a = analysis::load_analysis(track_id).ok_or_else(|| anyhow!("Analyse the track first: drafts come from the analysis"))?;
    let t = db::track(track_id)?.ok_or_else(|| anyhow!("No such track"))?;
    let new = draft(&a, &t)?;
    let added = new.len();
    let mut all = lanes(track_id)?;
    if all.len() + added > MAX_LANES {
        return Err(anyhow!("A track can have up to {MAX_LANES} OSC lanes; remove some first"));
    }
    all.extend(new);
    let (all, hid) = set_lanes(track_id, all, "draft_osc_lanes")?;
    Ok((all, added, hid))
}

// ── Audition: send the lanes while the preview plays ──────────────────────────
//
// Where the playhead comes from:
//   - The practice player (src/player.rs) owns it whenever it plays: its engine runs in this process and publishes
//     the position about every 15 ms, so this thread reads it directly (`player::playhead`). No page round trip and
//     no clock guessing: tempo changes, the engine's A-B loop and the count-in are seen as they happen, in track time.
//   - With no output device, or "Browser player" chosen in Settings, the page's own <audio> plays. Then the page
//     reports it (track, position, playing, rate) on play, pause and seek and once a second (`report`), and the thread
//     follows the clock between reports.
// The thread steps a Runner 50 times a second and sends the packets over UDP to the enabled targets. Settings → OSC
// "Send while previewing" turns it on (off by default, so the app never sends to the network unless asked); while it
// is off the thread sleeps until a setting changes.

/// The browser player as the page last reported it.
#[derive(Default)]
struct PageReport {
    track_id: i64,
    playing: bool,
    anchor_ms: f64,
    anchor_at: Option<Instant>,
    rate: f64,
    seek: bool,
}

/// The last page report, and the signal that wakes the audition thread.
static AUDITION: LazyLock<(Mutex<PageReport>, Condvar)> = LazyLock::new(Default::default);
static START: Once = Once::new();

/// Start the audition thread (once). It costs nothing while audition is off: it sleeps until a setting changes.
pub fn start() {
    START.call_once(|| {
        std::thread::Builder::new().name("osc-audition".into()).spawn(audition_loop).expect("can't start the OSC thread");
    });
}

/// The browser player's state from the page. `seek` = the position jumped (seek, cue jump), so skipped messages
/// don't fire. Not needed when the practice player plays: the thread reads that one itself.
pub fn report(track_id: i64, position_ms: f64, playing: bool, rate: f64, seek: bool) {
    start();
    let (m, cv) = &*AUDITION;
    let mut p = m.lock().unwrap_or_else(|e| e.into_inner());
    // A seek the thread hasn't seen yet stays pending; another track is a jump too.
    let seek = p.seek || seek || p.track_id != track_id;
    *p = PageReport { track_id, playing, anchor_ms: position_ms.max(0.0), anchor_at: Some(Instant::now()),
                      rate: if rate.is_finite() && rate > 0.0 { rate } else { 1.0 }, seek };
    cv.notify_all();
}

/// Where playback is now: (track, position in ms of the track, exact, seek). Exact: read from the practice player;
/// otherwise estimated from the page's last report. None when nothing plays.
fn playhead() -> Option<(i64, f64, bool, bool)> {
    if let Some((track, true, ms)) = crate::player::playhead() {
        return Some((track, ms, true, false));
    }
    let mut p = AUDITION.0.lock().unwrap_or_else(|e| e.into_inner());
    if !p.playing {
        return None;
    }
    let elapsed = p.anchor_at.map(|a| a.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
    let seek = std::mem::take(&mut p.seek);
    Some((p.track_id, p.anchor_ms + elapsed * p.rate, false, seek))
}

/// Whether audition is switched on, and the enabled targets resolved to socket addresses.
fn audition_targets() -> (bool, Vec<(String, SocketAddr)>) {
    let s = config::load_settings();
    let on = s["osc_audition"].as_bool().unwrap_or(false);
    let list = clean_targets(&s["osc_targets"]).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
    let addrs = list.iter().filter(|t| t["enabled"] == json!(true)).filter_map(|t| {
        let (host, port) = (t["host"].as_str()?, t["port"].as_u64()? as u16);
        // An unreadable host receives nothing (docs/OSC.md); prefer IPv4, which most lighting kit speaks.
        let mut found: Vec<SocketAddr> = (host, port).to_socket_addrs().ok()?.collect();
        found.sort_by_key(|a| !a.is_ipv4());
        Some((t["name"].as_str()?.to_string(), *found.first()?))
    }).collect();
    (on, addrs)
}

fn audition_loop() {
    let (m, cv) = &*AUDITION;
    let sock = UdpSocket::bind(("0.0.0.0", 0)).ok();
    let mut runner = Runner::default();
    let (mut loaded_track, mut loaded_gen) = (-1i64, u64::MAX);
    let (mut track_lanes, mut on, mut addrs): (Vec<Lane>, bool, Vec<(String, SocketAddr)>) = (vec![], false, vec![]);
    let mut was_playing = false;
    loop {
        // Settings or lanes changed: read them again, and send every envelope again.
        let gen = GENERATION.load(Ordering::SeqCst);
        if gen != loaded_gen {
            (on, addrs) = audition_targets();
            if loaded_track >= 0 {
                track_lanes = lanes(loaded_track).unwrap_or_default();
            }
            loaded_gen = gen;
            runner.reset();
        }
        if !on {
            // Off: no work at all until a setting or the lanes change (touch wakes us).
            was_playing = false;
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            drop(cv.wait_while(g, |_| GENERATION.load(Ordering::SeqCst) == loaded_gen).unwrap_or_else(|e| e.into_inner()));
            continue;
        }
        let Some((track, now, exact, seek)) = playhead() else {
            // Nothing plays: look again in 100 ms (the practice player doesn't wake us), or at once on a report.
            was_playing = false;
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            drop(cv.wait_timeout(g, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner()));
            continue;
        };
        if track != loaded_track {
            track_lanes = lanes(track).unwrap_or_default();
            loaded_track = track;
            runner.reset();                                   // another track: its lanes start fresh
        }
        if !was_playing {
            runner.reset();                                   // playback starts: send every envelope once
            was_playing = true;
        }
        if !track_lanes.is_empty() {
            // The practice player's position is exact, so any step back is a seek or a loop wrap. The page's is
            // estimated between reports, so a small step back is the clock being corrected: hold the position so
            // messages just played don't fire twice (a real seek comes with `seek`).
            let last = runner.last_ms();
            let jumped = seek || last.is_some_and(|l| if exact { now < l } else { now < l - 250.0 });
            let now = match last { Some(l) if !jumped && now < l => l, _ => now };
            for s in runner.step(&track_lanes, now, jumped) {
                let packet = encode(&s.address, &s.args);
                for (name, addr) in &addrs {
                    if s.targets.iter().any(|t| t == name) {
                        if let Some(sock) = &sock {
                            let _ = sock.send_to(&packet, addr);   // a target that's off or gone simply misses it
                        }
                    }
                }
            }
        }
        // 50 steps a second: the deck's per-lane limit. A track without lanes is only watched for a change of track.
        std::thread::sleep(Duration::from_millis(if track_lanes.is_empty() { 100 } else { 20 }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(points: &[(u64, f64, Curve)], value_type: ValueType, min: f64, max: f64) -> Envelope {
        Envelope { name: "E".into(), address: "/e".into(), value_type, min, max, targets: vec!["A".into()], muted: false,
                   points: points.iter().map(|&(t_ms, v, curve)| Point { t_ms, v, curve }).collect() }
    }

    #[test]
    fn envelope_linear_step_and_int_rounding() {
        let e = env(&[(1000, 0.2, Curve::Linear), (2000, 1.0, Curve::Step), (3000, 0.0, Curve::Linear)], ValueType::Float, 0.0, 1.0);
        // Before the first point the first value holds; after the last, the last.
        assert_eq!(e.level_at(0.0), Some(0.2));
        assert_eq!(e.level_at(9000.0), Some(0.0));
        // Linear between 1000 and 2000; step holds 1.0 until 3000.
        assert!((e.level_at(1500.0).unwrap() - 0.6).abs() < 1e-9);
        assert_eq!(e.level_at(2000.0), Some(1.0));
        assert_eq!(e.level_at(2999.0), Some(1.0));
        assert_eq!(e.level_at(3000.0), Some(0.0));
        // min + v × (max − min); int rounds to the nearest whole number.
        let i = env(&[(0, 0.0, Curve::Linear), (1000, 1.0, Curve::Linear)], ValueType::Int, 0.0, 127.0);
        assert_eq!(i.value_at(500.0), Some(Arg::Int(64)));            // 63.5 rounds up
        assert_eq!(i.value_at(496.0), Some(Arg::Int(63)));            // 62.99
        let f = env(&[(0, 0.5, Curve::Step)], ValueType::Float, -1.0, 3.0);
        assert_eq!(f.value_at(10.0), Some(Arg::Float(1.0)));
        assert_eq!(env(&[], ValueType::Float, 0.0, 1.0).value_at(0.0), None);
    }

    #[test]
    fn messages_fire_on_forward_crossings_only() {
        assert!(crossed(900.0, 1000.0, 1000.0));                   // prev < t <= now
        assert!(!crossed(1000.0, 1100.0, 1000.0));                 // already passed
        assert!(!crossed(0.0, 1500.0, 1000.0));                    // a second or more: a seek
        assert!(!crossed(1100.0, 900.0, 1000.0));                  // backwards

        let lanes = vec![Lane::Message(MessageLane { name: "M".into(), targets: vec!["A".into()], muted: false, messages: vec![
            Message { t_ms: 1000, address: "/m".into(), args: vec![Arg::Int(1)] },
            Message { t_ms: 5000, address: "/far".into(), args: vec![] }] })];
        let mut r = Runner::default();
        assert!(r.step(&lanes, 900.0, false).is_empty());          // first step sets the baseline
        assert_eq!(r.step(&lanes, 1000.0, false).len(), 1);        // crosses 1000
        assert!(r.step(&lanes, 1020.0, false).is_empty());         // doesn't fire twice
        assert!(r.step(&lanes, 5100.0, true).is_empty());          // a seek over 5000 fires nothing
        // A loop wrap re-arms: jump back before 1000, then play across it again.
        assert!(r.step(&lanes, 980.0, true).is_empty());
        let s = r.step(&lanes, 1000.0, false);
        assert_eq!(s, vec![Send { targets: vec!["A".into()], address: "/m".into(), args: vec![Arg::Int(1)] }]);
        // Muted lanes and lanes without targets send nothing.
        let mut muted = lanes.clone();
        if let Lane::Message(m) = &mut muted[0] { m.muted = true; }
        let mut r = Runner::default();
        r.step(&muted, 900.0, false);
        assert!(r.step(&muted, 1000.0, false).is_empty());
    }

    #[test]
    fn envelopes_send_on_start_and_on_change() {
        let lanes = vec![Lane::Envelope(env(&[(0, 0.0, Curve::Step), (1000, 1.0, Curve::Step)], ValueType::Int, 0.0, 10.0))];
        let mut r = Runner::default();
        assert_eq!(r.step(&lanes, 0.0, false).len(), 1);           // sent once when playback starts
        assert!(r.step(&lanes, 20.0, false).is_empty());           // unchanged: nothing
        assert_eq!(r.step(&lanes, 1000.0, false)[0].args, vec![Arg::Int(10)]);
        r.reset();
        assert_eq!(r.step(&lanes, 1020.0, false).len(), 1);        // restart sends again
    }

    #[test]
    fn encodes_osc_packets() {
        // /a ,ifs 1 0.5 "hi": every part padded to four bytes, numbers big-endian.
        let p = encode("/a", &[Arg::Int(1), Arg::Float(0.5), Arg::Str("hi".into())]);
        let mut want = b"/a\0\0,ifs\0\0\0\0".to_vec();
        want.extend(1i32.to_be_bytes());
        want.extend(0.5f32.to_be_bytes());
        want.extend(b"hi\0\0");
        assert_eq!(p, want);
        assert_eq!(encode("/abc", &[]), b"/abc\0\0\0\0,\0\0\0".to_vec());
    }

    #[test]
    fn clean_checks_and_sorts() {
        let lanes: Vec<Lane> = serde_json::from_value(json!([
            {"kind": "envelope", "name": " Light ", "address": "/l", "type": "int", "min": 0, "max": 255, "targets": ["b", "A", "B"],
             "points": [{"t_ms": 2000.4, "v": 2.0}, {"t_ms": 10, "v": 0.5, "curve": "step"}]},
            {"kind": "message", "targets": [], "messages": [{"t_ms": 5, "address": "/x", "args": [1, 1.5, "s"]}], "extra": true}
        ])).unwrap();
        let c = clean(lanes).unwrap();
        let Lane::Envelope(e) = &c[0] else { panic!() };
        assert_eq!((e.name.as_str(), e.targets.clone()), ("Light", vec!["A".to_string(), "B".to_string()]));
        assert_eq!(e.points.iter().map(|p| (p.t_ms, p.v)).collect::<Vec<_>>(), [(10, 0.5), (2000, 1.0)]);
        let Lane::Message(m) = &c[1] else { panic!() };
        assert_eq!(m.name, "Lane 2");
        assert_eq!(m.messages[0].args, [Arg::Int(1), Arg::Float(1.5), Arg::Str("s".into())]);
        for bad in [json!({"kind": "envelope", "address": "no slash"}), json!({"kind": "envelope", "address": "/a b"}),
                    json!({"kind": "envelope", "address": "/a", "targets": ["F"]}),
                    json!({"kind": "message", "messages": [{"t_ms": 0, "address": "/a*"}]})] {
            let l: Vec<Lane> = serde_json::from_value(json!([bad])).unwrap();
            assert!(clean(l).is_err(), "{bad}");
        }
        assert!(serde_json::from_value::<Vec<Lane>>(json!([{"kind": "message", "messages": [{"t_ms": -1, "address": "/a"}]}])).is_err());
    }

    #[test]
    fn draft_follows_the_sections() {
        // 120 BPM (500 ms beats), intro 0-16 s, build 16-24 s, drop 24-40 s, outro 40-48 s.
        let a = json!({"duration_ms": 48000.0, "period_ms": 500.0, "first_beat_ms": 0.0, "downbeat_index": 0, "bpm": 120.0, "sections": [
            {"kind": "Intro", "start_ms": 0.0, "end_ms": 16000.0, "energy": 0.3},
            {"kind": "Build", "start_ms": 16000.0, "end_ms": 24000.0, "energy": 0.6},
            {"kind": "Drop", "start_ms": 24000.0, "end_ms": 40000.0, "energy": 0.9},
            {"kind": "Outro", "start_ms": 40000.0, "end_ms": 48000.0, "energy": 0.3}]});
        let lanes = draft(&a, &Row::new()).unwrap();
        let names: Vec<&str> = lanes.iter().map(|l| match l { Lane::Envelope(e) => e.name.as_str(), Lane::Message(m) => m.name.as_str() }).collect();
        assert_eq!(names, ["Intensity", "Scenes", "Strobe", "Pulse"]);
        let Lane::Envelope(int) = &lanes[0] else { panic!() };
        assert_eq!(int.level_at(30000.0), Some(1.0));                 // the drop is the loudest section
        assert!((int.level_at(20000.0).unwrap() - (0.67 + 1.0) / 2.0).abs() < 0.01);   // the build ramps up
        assert_eq!(int.level_at(48000.0), Some(0.0));                 // faded out at the end
        let Lane::Message(sc) = &lanes[1] else { panic!() };
        assert_eq!(sc.messages.iter().map(|m| (m.t_ms, m.args[0].clone())).collect::<Vec<_>>(),
                   [(0, Arg::Str("intro".into())), (16000, Arg::Str("build".into())), (24000, Arg::Str("drop".into())), (40000, Arg::Str("outro".into()))]);
        let Lane::Envelope(pulse) = &lanes[3] else { panic!() };
        // 1 on the beat, falling to 0 over half a beat, then held at 0 until the next beat.
        assert_eq!((pulse.level_at(24000.0), pulse.level_at(24125.0), pulse.level_at(24250.0), pulse.level_at(24400.0)),
                   (Some(1.0), Some(0.5), Some(0.0), Some(0.0)));
        assert_eq!(pulse.level_at(24500.0), Some(1.0));                // the next beat
        assert_eq!(pulse.level_at(12000.0), Some(0.0));                // quiet outside the drop
    }
}
