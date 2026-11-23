//! Sampler kits: contract 0.4 draft 2 (deck001-orchestra docs/contracts_v2.md). DECK001 plays kits through a sampler
//! accessory: a pad box plugged into a deck, or a stand-alone sampler.
//!
//! A kit is an eight-lane drum machine in the spirit of Syndicate's sequencer deck: each lane has one sample and its
//! sound settings (pattern length, direction, rate, pitch, volume, attack / hold / release with a release curve, MONO or
//! POLY, mute), and eight patterns share those lanes, each with a 16-step velocity row per lane. One swing for the kit.
//!
//! Kits live in the library database (table `sampler_kits`, one JSON kit per row), and every edit is one undoable
//! change (undo kind `sampler_kit_restore`, which puts the whole kit back as it was, or removes a kit that was new).
//!
//! A lane's sample comes from any audio file, or from a stretch of a library track: a section, a saved loop or the
//! selection, from the full mix or one stem. It is cut from the source with `decode_native` (or from the stems file)
//! and converted once to what the deck loads without work (16-bit PCM WAV, 44.1 kHz, at most 15 s, mono when both
//! channels are the same; bit for bit when the source already is 16-bit 44.1 kHz, otherwise resampled and dithered
//! once) and kept by the SHA-1 of the WAV's bytes in `<data>/samples/<sha1>.wav`, so the same sound used twice is
//! stored once. The lane remembers where its sample came from (`source`), so the previous / next arrows can step to
//! the neighbouring file in the folder, or to the stretch of the track just before or after.
//!
//! The export writes the card format of 0.4 §2-3 (POCKETDECK/samplers/index.json, <id>.json, samples/<sha1>.wav) for
//! the kits the DJ chose (at most 64); the DKPRP-only fields (where a sample came from, its label, `left_off`) stay here.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha1::{Digest, Sha1};
use std::path::{Path, PathBuf};

use crate::{config, db, stems};

pub const LANES: usize = 8;
pub const PATTERNS: usize = 8;
pub const STEPS: usize = 16;
/// The card's sample format: 44.1 kHz (the deck's fixed output rate), 16-bit, at most 15 s.
pub const RATE: u32 = 44_100;
pub const MAX_SECONDS: u32 = 15;
pub const MAX_FRAMES: usize = (MAX_SECONDS * RATE) as usize;
/// Where the kits go on the card.
pub const CARD_DIR: &str = "POCKETDECK/samplers";
const MAX_SWING: f64 = 0.75;

// ── The kit ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    #[default]
    Forward,
    Reverse,
    Pingpong,
    Random,
}

/// Step length: N sixteenths, D dotted sixteenths (1.5 ×), T triplet sixteenths (2/3 ×).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rate {
    #[default]
    N,
    D,
    T,
}

/// Where a lane's sample came from (DKPRP only; the card has just the WAV).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Source {
    /// Any audio file on this computer.
    File { path: String },
    /// A stretch of a library track: the full mix, or one stem (`drums`, `bass`, `other`, `vocals`). `label` names the
    /// stretch ("Drop", "Loop 2"); without one the times are shown.
    Track {
        track_id: i64,
        start_ms: f64,
        end_ms: f64,
        #[serde(default)]
        stem: Option<String>,
        #[serde(default)]
        label: Option<String>,
    },
}

/// A lane's sound as DKPRP keeps it: the converted WAV in the data folder, by SHA-1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub sha1: String,
    /// What the lane shows: the file name, or the track, stretch and stem.
    pub label: String,
    pub seconds: f64,
    pub channels: u16,
    pub source: Source,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Lane {
    pub name: String,
    pub sample: Option<Sample>,
    /// MONO: a new hit cuts the one before. POLY: tails overlap (up to 8 voices on the deck).
    pub mono: bool,
    pub direction: Direction,
    pub rate: Rate,
    /// Pattern length, 1-16 steps. Lanes of different lengths cycle against each other.
    pub steps: u32,
    /// Semitones, -24..24 (resampling, so the length changes with it).
    pub pitch: f64,
    /// Linear amplitude 0..1; the deck's default is 0.75.
    pub volume: f64,
    pub attack_ms: f64,
    pub hold_ms: f64,
    pub release_ms: f64,
    /// Release curve -1..1: 0 linear, above 0 drops fast, below 0 holds and drops late.
    pub curve: f64,
    pub muted: bool,
}

impl Default for Lane {
    fn default() -> Self {
        Lane { name: String::new(), sample: None, mono: true, direction: Direction::Forward, rate: Rate::N, steps: STEPS as u32,
               pitch: 0.0, volume: 0.75, attack_ms: 0.0, hold_ms: 0.0, release_ms: 200.0, curve: 0.0, muted: false }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pattern {
    pub name: String,
    /// One row per lane (8), 16 velocities each, 0..1 (0 = off).
    pub steps: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Kit {
    pub id: String,
    pub name: String,
    /// 0..0.75: every second step (counted in time, per lane) is late by this share of the lane's step length.
    pub swing: f64,
    /// The pattern the deck starts on, 0..7.
    pub pattern: usize,
    pub lanes: Vec<Lane>,
    pub patterns: Vec<Pattern>,
    /// The DJ left this kit off the stick: exports don't write it (DKPRP only; 0.4 §2 "the DJ chooses").
    pub left_off: bool,
}

fn default_lane_name(n: usize) -> String {
    format!("Lane {}", n + 1)
}

fn pattern_name(n: usize) -> String {
    ((b'A' + n as u8) as char).to_string()
}

/// A kit id as the card names it: `k` and lowercase hex.
pub fn valid_id(id: &str) -> bool {
    id.len() >= 2 && id.len() <= 33 && id.starts_with('k') && id[1..].bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn valid_sha1(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A kit file's name on the card (`k3f9a….json`).
pub fn is_kit_file(name: &str) -> bool {
    name.strip_suffix(".json").is_some_and(valid_id)
}

/// A sample's name on the card (`<sha1>.wav`).
pub fn is_sample_file(name: &str) -> bool {
    name.strip_suffix(".wav").is_some_and(valid_sha1)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn short(s: &str, max: usize) -> String {
    s.trim().chars().take(max).collect::<String>().trim().to_string()
}

/// Put a kit from the UI in the stored shape: exactly 8 lanes and 8 patterns of 8 rows × 16 steps, names trimmed
/// (blank ones get their default), every number in the range the deck uses. Out-of-range values are brought into
/// range rather than refused: they come from sliders and fields.
pub fn clean(mut k: Kit) -> Kit {
    k.name = short(&k.name, 48);
    if k.name.is_empty() {
        k.name = "Kit".into();
    }
    k.swing = round2(k.swing.clamp(0.0, MAX_SWING));
    k.pattern = k.pattern.min(PATTERNS - 1);
    k.lanes.resize_with(LANES, Lane::default);
    for (n, l) in k.lanes.iter_mut().enumerate() {
        l.name = short(&l.name, 24);
        if l.name.is_empty() {
            l.name = default_lane_name(n);
        }
        if l.sample.as_ref().is_some_and(|s| !valid_sha1(&s.sha1)) {
            l.sample = None;
        }
        l.steps = l.steps.clamp(1, STEPS as u32);
        l.pitch = round2(l.pitch.clamp(-24.0, 24.0));
        l.volume = round2(l.volume.clamp(0.0, 1.0));
        l.attack_ms = l.attack_ms.clamp(0.0, 5000.0).round();
        l.hold_ms = l.hold_ms.clamp(0.0, 15000.0).round();
        l.release_ms = l.release_ms.clamp(0.0, 15000.0).round();
        l.curve = round2(l.curve.clamp(-1.0, 1.0));
    }
    k.patterns.resize_with(PATTERNS, Pattern::default);
    for (n, p) in k.patterns.iter_mut().enumerate() {
        p.name = short(&p.name, 16);
        if p.name.is_empty() {
            p.name = pattern_name(n);
        }
        p.steps.resize_with(LANES, Vec::new);
        for row in p.steps.iter_mut() {
            row.resize(STEPS, 0.0);
            for v in row.iter_mut() {
                *v = round2(v.clamp(0.0, 1.0));
            }
        }
    }
    k
}

/// A new, empty kit: 8 lanes with no samples, 8 empty patterns.
pub fn new_kit(id: &str, name: &str) -> Kit {
    clean(Kit { id: id.into(), name: name.into(), ..Default::default() })
}

// ── The card format (§4.1) ───────────────────────────────────────────────────

/// Where a sample goes on the card, as the kit file names it.
pub fn card_sample_path(sha1: &str) -> String {
    format!("/{CARD_DIR}/samples/{sha1}.wav")
}

/// The kit file, exactly §4.1: every lane field, 8 lanes, 8 patterns of 8 rows × 16 velocities. `has_sample` says
/// whether a lane's WAV is on the card; a lane without one has `"sample": ""` (the deck leaves it silent).
pub fn card_json(k: &Kit, has_sample: &dyn Fn(&str) -> bool) -> Value {
    let lanes: Vec<Value> = k.lanes.iter().map(|l| json!({
        "name": l.name,
        "sample": l.sample.as_ref().filter(|s| has_sample(&s.sha1)).map(|s| card_sample_path(&s.sha1)).unwrap_or_default(),
        "mono": l.mono, "direction": l.direction, "rate": l.rate, "steps": l.steps,
        "pitch": l.pitch, "volume": l.volume,
        "attack_ms": l.attack_ms as u32, "hold_ms": l.hold_ms as u32, "release_ms": l.release_ms as u32,
        "curve": l.curve, "muted": l.muted,
    })).collect();
    let patterns: Vec<Value> = k.patterns.iter().map(|p| json!({"name": p.name, "steps": p.steps})).collect();
    json!({"version": 1, "min_reader": 1, "id": k.id, "name": k.name, "swing": k.swing, "pattern": k.pattern, "lanes": lanes, "patterns": patterns})
}

/// Most kits the deck's index lists (0.4 §2); a reader ignores the rest.
pub const MAX_KITS: usize = 64;

/// The kits an export writes: those the DJ hasn't left off, oldest first, at most 64. Also returns the ones over 64.
fn chosen(kits: Vec<Kit>) -> (Vec<Kit>, Vec<Kit>) {
    let mut on: Vec<Kit> = kits.into_iter().filter(|k| !k.left_off).collect();
    let over = if on.len() > MAX_KITS { on.split_off(MAX_KITS) } else { vec![] };
    (on, over)
}

/// Write `bytes` to `path` through a temporary file and a rename (0.4 §2): a pulled stick never has half a file.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// POCKETDECK/samplers/index.json.
pub fn card_index(kits: &[Kit]) -> Value {
    json!({"version": 1, "kits": kits.iter().map(|k| json!({"id": k.id, "name": k.name, "file": format!("/{CARD_DIR}/{}.json", k.id)})).collect::<Vec<_>>()})
}

/// Write the kits the DJ chose (see `chosen`) to the card: the samples (copied once, they are named by their content),
/// the kit files, then the index, each through a temporary file and a rename. Returns the relative paths written
/// (export's `remove_stale` keeps exactly these in POCKETDECK/samplers) and what to tell the DJ (a sample missing from
/// the data folder: its lane is silent on the deck; kits over the 64 the deck lists).
pub fn write_card(root: &Path) -> Result<(Vec<String>, Vec<String>)> {
    let (kits, over) = chosen(kits()?);
    let dir = root.join(CARD_DIR);
    std::fs::create_dir_all(dir.join("samples"))?;
    let (mut written, mut problems) = (vec![], vec![]);
    if !over.is_empty() {
        problems.push(format!("The deck lists {MAX_KITS} kits, so these were left off: {}",
                              over.iter().map(|k| k.name.as_str()).collect::<Vec<_>>().join(", ")));
    }
    let mut on_card = std::collections::HashSet::new();
    for k in &kits {
        for l in &k.lanes {
            let Some(s) = &l.sample else { continue };
            let src = sample_path(&s.sha1);
            if !src.exists() {
                problems.push(format!("Kit {}, {}: the sample {} is missing from the data folder, so the lane is silent", k.name, l.name, s.label));
                continue;
            }
            let rel = format!("{CARD_DIR}/samples/{}.wav", s.sha1);
            if on_card.insert(s.sha1.clone()) {
                let dst = root.join(&rel);
                // Named by content, and only ever renamed into place: a file of the same size there is this sample.
                let same = std::fs::metadata(&dst).ok().zip(std::fs::metadata(&src).ok()).is_some_and(|(d, s)| d.len() == s.len());
                if !same {
                    let tmp = dst.with_extension("part");
                    std::fs::copy(&src, &tmp).with_context(|| format!("copying {}", src.display()))?;
                    std::fs::rename(&tmp, &dst)?;
                }
                written.push(rel);
            }
        }
        let rel = format!("{CARD_DIR}/{}.json", k.id);
        // Compact (a full kit is about 6 KB; pretty-printed the 1024 velocities would triple it against the 64 KB limit).
        write_atomic(&root.join(&rel), serde_json::to_string(&card_json(k, &|sha| on_card.contains(sha)))?.as_bytes())?;
        written.push(rel);
    }
    let rel = format!("{CARD_DIR}/index.json");
    write_atomic(&root.join(&rel), serde_json::to_string(&card_index(&kits))?.as_bytes())?;
    written.push(rel);
    Ok((written, problems))
}

/// For the export plan: every kit with its sounds and whether this export writes it (`on`; `over` when it is past the
/// 64 the deck lists), and the bytes the chosen kits take on the stick (samples, each once, and the kit files).
pub fn plan() -> Value {
    let all = kits().unwrap_or_default();
    let (on, _) = chosen(all.clone());
    let on_ids: std::collections::HashSet<&str> = on.iter().map(|k| k.id.as_str()).collect();
    let mut seen = std::collections::HashSet::new();
    let mut bytes = 0u64;
    for k in &on {
        bytes += serde_json::to_string(&card_json(k, &|_| true)).map(|s| s.len() as u64).unwrap_or(0);
        for s in k.lanes.iter().filter_map(|l| l.sample.as_ref()) {
            if seen.insert(s.sha1.clone()) {
                bytes += std::fs::metadata(sample_path(&s.sha1)).map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    let list: Vec<Value> = all.iter().map(|k| {
        let sounds = k.lanes.iter().filter(|l| l.sample.is_some()).count();
        let missing = k.lanes.iter().filter_map(|l| l.sample.as_ref()).filter(|s| !sample_path(&s.sha1).exists()).count();
        json!({"id": k.id, "name": k.name, "sounds": sounds, "missing": missing,
               "on": on_ids.contains(k.id.as_str()), "over": !k.left_off && !on_ids.contains(k.id.as_str())})
    }).collect();
    json!({"kits": list, "chosen": on.len(), "max": MAX_KITS, "bytes": bytes})
}

// ── Storage (table sampler_kits, see db.rs) ──────────────────────────────────

fn from_row(text: &str) -> Option<Kit> {
    serde_json::from_str::<Kit>(text).ok().map(clean)
}

/// Every kit, oldest first.
pub fn kits() -> Result<Vec<Kit>> {
    let rows = db::query("SELECT kit FROM sampler_kits ORDER BY created, id", &[])?;
    Ok(rows.iter().filter_map(|r| r["kit"].as_str().and_then(from_row)).collect())
}

pub fn kit(id: &str) -> Result<Option<Kit>> {
    Ok(db::one("SELECT kit FROM sampler_kits WHERE id=?", &[json!(id)])?.and_then(|r| r["kit"].as_str().and_then(from_row)))
}

/// Write `new` (None removes the kit) as one logged change whose undo puts the kit back as it was.
fn store(id: &str, new: Option<&Kit>, action: &str, detail: Value) -> Result<i64> {
    db::tx(|c| {
        let before: Option<(String, f64)> = c.query_row("SELECT kit, created FROM sampler_kits WHERE id=?", [id],
                                                      |r| Ok((r.get(0)?, r.get::<_, Option<f64>>(1)?.unwrap_or(0.0)))).ok();
        let created = before.as_ref().map(|b| b.1).unwrap_or_else(db::now);
        match new {
            Some(k) => {
                c.execute("INSERT INTO sampler_kits(id, kit, created) VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET kit=excluded.kit",
                          rusqlite::params![id, serde_json::to_string(k)?, created])?;
            }
            None => {
                c.execute("DELETE FROM sampler_kits WHERE id=?", [id])?;
            }
        }
        let before_kit: Value = before.as_ref().and_then(|b| serde_json::from_str(&b.0).ok()).unwrap_or(Value::Null);
        db::log(c, action, detail, Some(json!({"kind": "sampler_kit_restore", "id": id, "kit": before_kit, "created": created})))
    })
}

/// Undo of a kit change (db::undo): the kit as it was, or no kit when it was new.
pub fn restore_on(c: &rusqlite::Connection, u: &Value) -> Result<()> {
    let id = u["id"].as_str().unwrap_or("");
    c.execute("DELETE FROM sampler_kits WHERE id=?", [id])?;
    if u["kit"].is_object() {
        c.execute("INSERT INTO sampler_kits(id, kit, created) VALUES (?,?,?)",
                  rusqlite::params![id, u["kit"].to_string(), u["created"].as_f64().unwrap_or_else(db::now)])?;
    }
    Ok(())
}

fn new_id() -> Result<String> {
    let mut b = [0u8; 6];
    getrandom::getrandom(&mut b).map_err(|e| anyhow!("No randomness: {e}"))?;
    Ok(format!("k{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>()))
}

/// A new kit. Returns it and the history id for Undo.
pub fn create(name: &str) -> Result<(Kit, i64)> {
    let k = new_kit(&new_id()?, name);
    let hid = store(&k.id, Some(&k), "new_sampler_kit", json!({"id": k.id, "name": k.name}))?;
    Ok((k, hid))
}

/// A copy of a kit under a new id (same samples, settings and patterns).
pub fn duplicate(id: &str) -> Result<(Kit, i64)> {
    let mut k = kit(id)?.ok_or_else(|| anyhow!("That kit no longer exists"))?;
    k.id = new_id()?;
    k.name = short(&format!("{} copy", k.name), 48);
    let hid = store(&k.id, Some(&k), "new_sampler_kit", json!({"id": k.id, "name": k.name}))?;
    Ok((k, hid))
}

/// Save the UI's edit of a kit (settings, names, steps). The samples are not taken from the UI: they change only
/// through `set_sample`, so an edit sent while a sample was being converted can't undo the new sample. Whether the kit
/// goes on the stick changes only through `set_on_stick`.
pub fn update(id: &str, mut edited: Kit) -> Result<(Kit, i64)> {
    let old = kit(id)?.ok_or_else(|| anyhow!("That kit no longer exists"))?;
    edited.id = old.id.clone();
    edited.left_off = old.left_off;
    edited.lanes.resize_with(LANES, Lane::default);
    for (l, o) in edited.lanes.iter_mut().zip(&old.lanes) {
        l.sample = o.sample.clone();
    }
    let k = clean(edited);
    let hid = store(id, Some(&k), "edit_sampler_kit", json!({"id": id, "name": k.name}))?;
    Ok((k, hid))
}

/// The DJ's choice of kits for the export (0.4 §2): `on` false leaves this kit off the stick. One undo.
pub fn set_on_stick(id: &str, on: bool) -> Result<(Kit, i64)> {
    let mut k = kit(id)?.ok_or_else(|| anyhow!("That kit no longer exists"))?;
    k.left_off = !on;
    let hid = store(id, Some(&k), "sampler_kit_on_stick", json!({"id": id, "name": k.name, "on": on}))?;
    Ok((k, hid))
}

pub fn delete(id: &str) -> Result<i64> {
    let k = kit(id)?.ok_or_else(|| anyhow!("That kit no longer exists"))?;
    store(id, None, "delete_sampler_kit", json!({"id": id, "name": k.name}))
}

/// Put a sample on a lane (None clears it; the steps stay). A lane still called "Lane N" is named after its sound.
pub fn set_sample(id: &str, lane: usize, sample: Option<Sample>) -> Result<(Kit, i64)> {
    if lane >= LANES {
        return Err(anyhow!("A kit has lanes 1 to {LANES}"));
    }
    let mut k = kit(id)?.ok_or_else(|| anyhow!("That kit no longer exists"))?;
    let l = &mut k.lanes[lane];
    if let Some(s) = &sample {
        if l.name == default_lane_name(lane) || l.sample.as_ref().is_some_and(|o| short(&lane_name_for(o), 24) == l.name) {
            l.name = short(&lane_name_for(s), 24);
        }
    }
    let action = if sample.is_some() { "sampler_sample" } else { "clear_sampler_sample" };
    l.sample = sample;
    let k = clean(k);
    let hid = store(id, Some(&k), action, json!({"id": id, "lane": lane + 1}))?;
    Ok((k, hid))
}

/// A lane name from a sound: the file name without its ending, or the stretch's name and stem.
fn lane_name_for(s: &Sample) -> String {
    match &s.source {
        Source::File { path } => Path::new(path).file_stem().map(|f| f.to_string_lossy().to_string()).unwrap_or_default(),
        Source::Track { stem, label, .. } => match (label, stem) {
            (Some(l), Some(st)) => format!("{l} {st}"),
            (Some(l), None) => l.clone(),
            (None, Some(st)) => st.clone(),
            (None, None) => "Track".into(),
        },
    }
}

// ── Samples: conversion and storage ──────────────────────────────────────────

pub fn samples_dir() -> PathBuf {
    config::data_dir().join("samples")
}

/// A sample in the data folder. Only a SHA-1 name is ever joined onto the folder.
pub fn sample_path(sha1: &str) -> PathBuf {
    samples_dir().join(format!("{}.wav", if valid_sha1(sha1) { sha1 } else { "invalid" }))
}

/// 16-bit PCM WAV with the plain 44-byte header (RIFF, fmt, data), little-endian, `channels` interleaved.
fn wav_bytes(pcm: &[i16], channels: u16, rate: u32) -> Vec<u8> {
    let data = (pcm.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());                                // plain PCM
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());        // bytes per second
    b.extend_from_slice(&(channels * 2).to_le_bytes());                      // block align
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for s in pcm {
        b.extend_from_slice(&s.to_le_bytes());
    }
    b
}

/// Planar stereo at `rate` to the card's sample (0.4 §2): 44.1 kHz, cut to 15 s (with a 3 ms fade so the cut doesn't
/// click), 16-bit, mono when both channels are the same. A source that is already 16-bit (or less) at 44.1 kHz is
/// written bit for bit: every value then sits on the 16-bit grid (the decoders give `i / 32768`), so it is only
/// scaled back, with no dither (only the fade at a 15 s cut changes values, rounded). Anything else (another rate, or
/// a 24-bit / float / lossy source) is resampled if needed and dithered once (triangular). Returns (WAV bytes,
/// channels, frames).
pub fn card_wav(left: &[f32], right: &[f32], rate: u32) -> Result<(Vec<u8>, u16, usize)> {
    if left.is_empty() || rate == 0 {
        return Err(anyhow!("There is no sound there to use"));
    }
    // Cut before resampling (no work on what is thrown away), then exactly to the cap after.
    let keep = ((MAX_SECONDS as u64 * rate as u64) as usize + 1).min(left.len());
    let cut = left.len() > keep;
    let (l, r) = (&left[..keep], &right[..keep.min(right.len())]);
    let on_grid = |x: &[f32]| x.iter().all(|v| { let s = v * 32768.0; s == s.round() && (-32768.0..=32767.0).contains(&s) });
    let exact = rate == RATE && on_grid(l) && on_grid(r);
    let (mut l, mut r) = if rate == RATE { (l.to_vec(), r.to_vec()) } else {
        (clubcraft_audio::resample::resample_channel(l, rate, RATE), clubcraft_audio::resample::resample_channel(r, rate, RATE))
    };
    r.resize(l.len(), 0.0);
    let cut = cut || l.len() > MAX_FRAMES;
    l.truncate(MAX_FRAMES);
    r.truncate(MAX_FRAMES);
    if cut {
        let fade = (RATE as usize * 3 / 1000).min(l.len());
        let n = l.len();
        for i in 0..fade {
            let g = (fade - 1 - i) as f32 / fade as f32;   // reaches 0 on the last frame
            l[n - fade + i] *= g;
            r[n - fade + i] *= g;
        }
    }
    let mono = l == r;
    let mut seed = 0x1234_5678u32;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed as f32 / u32::MAX as f32 };
    let mut q = |v: f32| {
        let d = if exact { 0.0 } else { rnd() - rnd() };
        (v * 32768.0 + d).round().clamp(-32768.0, 32767.0) as i16
    };
    let pcm: Vec<i16> = if mono { l.iter().map(|v| q(*v)).collect() } else { l.iter().zip(&r).flat_map(|(a, b)| [q(*a), q(*b)]).collect() };
    let channels = if mono { 1 } else { 2 };
    Ok((wav_bytes(&pcm, channels, RATE), channels, l.len()))
}

pub fn sha1_hex(bytes: &[u8]) -> String {
    Sha1::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// `[start_ms, end_ms)` of planar audio at `rate`, at most 15 s from the start (plus a frame for the resampler).
fn slice(left: &[f32], right: &[f32], rate: u32, start_ms: f64, end_ms: f64) -> Result<(Vec<f32>, Vec<f32>)> {
    let frame = |ms: f64| ((ms.max(0.0) / 1000.0 * rate as f64).round() as usize).min(left.len());
    let a = frame(start_ms);
    let b = frame(end_ms).min(a + (MAX_SECONDS * rate) as usize + 1);
    if b <= a {
        return Err(anyhow!("There is no sound there to use"));
    }
    Ok((left[a..b].to_vec(), right[a..b].to_vec()))
}

fn clock(ms: f64) -> String {
    let t = (ms.max(0.0) / 100.0).round() as i64;
    format!("{}:{:02}.{}", t / 600, (t / 10) % 60, t % 10)
}

/// The label a sample from `source` shows (file name; or track title, stretch and stem).
fn label_for(source: &Source) -> Result<String> {
    Ok(match source {
        Source::File { path } => Path::new(path).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| path.clone()),
        Source::Track { track_id, start_ms, end_ms, stem, label } => {
            let t = db::track(*track_id)?.ok_or_else(|| anyhow!("That track is no longer in the library"))?;
            let title = t["title"].as_str().unwrap_or("Track").to_string();
            let what = label.clone().unwrap_or_else(|| format!("{}–{}", clock(*start_ms), clock(*end_ms)));
            match stem { Some(s) => format!("{title} · {what} · {s}"), None => format!("{title} · {what}") }
        }
    })
}

/// Make the card sample for `source` and keep it in the data folder (by SHA-1; the same sound is stored once).
pub fn make_sample(source: &Source, progress: &dyn Fn(f64, &str), cancel: &dyn Fn() -> bool) -> Result<Sample> {
    progress(0.05, "Reading the audio");
    let (left, right, rate) = match source {
        Source::File { path } => {
            let p = Path::new(path);
            if !p.is_file() {
                return Err(anyhow!("The file is missing: {path}"));
            }
            let a = clubcraft_audio::decode::decode_native(p).with_context(|| format!("{path} can't be read as audio"))?;
            let end = a.left.len() as f64 / a.sample_rate.max(1) as f64 * 1000.0;
            let (l, r) = slice(&a.left, &a.right, a.sample_rate, 0.0, end)?;
            (l, r, a.sample_rate)
        }
        Source::Track { track_id, start_ms, end_ms, stem, .. } => {
            let t = db::track(*track_id)?.ok_or_else(|| anyhow!("That track is no longer in the library"))?;
            match stem.as_deref() {
                Some(name) => {
                    let k = stems::STEM_NAMES.iter().position(|s| *s == name).ok_or_else(|| anyhow!("There is no {name} stem"))?;
                    if !stems::stem_file(*track_id).exists() {
                        return Err(anyhow!("This track has no stems yet: make them first, or take the sound from the full mix"));
                    }
                    let mut audio = stems::read_stems(*track_id)?;
                    let (l, r) = std::mem::take(&mut audio[k]);
                    let (l, r) = slice(&l, &r, stems::RATE, *start_ms, *end_ms)?;
                    (l, r, stems::RATE)
                }
                None => {
                    let path = crate::export::usb::track_path(&t);
                    let a = clubcraft_audio::decode::decode_native(&path).with_context(|| format!("{} can't be read as audio", path.display()))?;
                    let (l, r) = slice(&a.left, &a.right, a.sample_rate, *start_ms, *end_ms)?;
                    (l, r, a.sample_rate)
                }
            }
        }
    };
    if cancel() {
        return Err(anyhow!("cancelled"));
    }
    progress(0.6, "Converting to 16-bit 44.1 kHz");
    let (bytes, channels, frames) = card_wav(&left, &right, rate)?;
    let sha1 = sha1_hex(&bytes);
    let out = sample_path(&sha1);
    if !out.exists() {
        std::fs::create_dir_all(samples_dir())?;
        let tmp = out.with_extension("wav.tmp");
        std::fs::write(&tmp, &bytes).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &out)?;
    }
    progress(1.0, "Done");
    Ok(Sample { sha1, label: label_for(source)?, seconds: round2(frames as f64 / RATE as f64), channels, source: source.clone() })
}

/// The previous (`dir` < 0) or next sound after `source`: the neighbouring audio file in the same folder (by name,
/// wrapping round), or the stretch of the track just before or after, of the same length.
pub fn neighbour(source: &Source, dir: i32) -> Result<Source> {
    match source {
        Source::File { path } => {
            let p = Path::new(path);
            let folder = p.parent().ok_or_else(|| anyhow!("That file has no folder"))?;
            let audio = |q: &Path| q.extension().and_then(|e| e.to_str())
                .is_some_and(|e| config::AUDIO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()));
            let mut files: Vec<PathBuf> = std::fs::read_dir(folder).with_context(|| format!("reading {}", folder.display()))?
                .flatten().map(|e| e.path()).filter(|q| q.is_file() && audio(q)).collect();
            files.sort_by_key(|q| q.file_name().map(|f| f.to_string_lossy().to_lowercase()));
            let name = p.file_name();
            let at = files.iter().position(|q| q.file_name() == name);
            if files.is_empty() || (files.len() == 1 && at.is_some()) {
                return Err(anyhow!("There is no other audio file in {}", folder.display()));
            }
            let n = files.len() as i64;
            let next = match at {
                Some(i) => (i as i64 + dir.signum() as i64).rem_euclid(n),
                None => if dir < 0 { n - 1 } else { 0 },
            };
            Ok(Source::File { path: files[next as usize].to_string_lossy().to_string() })
        }
        Source::Track { track_id, start_ms, end_ms, stem, .. } => {
            let len = end_ms - start_ms;
            let t = db::track(*track_id)?.ok_or_else(|| anyhow!("That track is no longer in the library"))?;
            let duration = t["duration"].as_f64().unwrap_or(0.0) * 1000.0;
            let a = start_ms + len * dir.signum() as f64;
            if len <= 0.0 || a < -1.0 || a >= duration - 1.0 {
                return Err(anyhow!("That is the {} of the track", if dir < 0 { "start" } else { "end" }));
            }
            Ok(Source::Track { track_id: *track_id, start_ms: a.max(0.0), end_ms: (a + len).min(duration), stem: stem.clone(), label: None })
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Checks a kit file read back from a card against §4.1. Used here and by the full export test.
    pub(crate) fn assert_card_kit(v: &Value) {
        let keys = |o: &Value| -> Vec<String> { let mut k: Vec<String> = o.as_object().unwrap().keys().cloned().collect(); k.sort(); k };
        assert_eq!(keys(v), ["id", "lanes", "min_reader", "name", "pattern", "patterns", "swing", "version"]);
        assert_eq!((v["version"].as_u64(), v["min_reader"].as_u64()), (Some(1), Some(1)));
        assert!(valid_id(v["id"].as_str().unwrap()) && v["name"].is_string());
        assert!((0.0..=0.75).contains(&v["swing"].as_f64().unwrap()));
        assert!(v["pattern"].as_u64().unwrap() < 8);
        let lanes = v["lanes"].as_array().unwrap();
        assert_eq!(lanes.len(), 8, "exactly 8 lanes");
        for l in lanes {
            assert_eq!(keys(l), ["attack_ms", "curve", "direction", "hold_ms", "mono", "muted", "name", "pitch", "rate", "release_ms", "sample", "steps", "volume"]);
            let s = l["sample"].as_str().unwrap();
            assert!(s.is_empty() || (s.starts_with("/POCKETDECK/samplers/samples/") && is_sample_file(s.rsplit('/').next().unwrap())), "{s}");
            assert!(["forward", "reverse", "pingpong", "random"].contains(&l["direction"].as_str().unwrap()));
            assert!(["n", "d", "t"].contains(&l["rate"].as_str().unwrap()));
            assert!((1..=16).contains(&l["steps"].as_u64().unwrap()));
            assert!(l["mono"].is_boolean() && l["muted"].is_boolean() && l["name"].is_string());
            assert!((-24.0..=24.0).contains(&l["pitch"].as_f64().unwrap()) && (0.0..=1.0).contains(&l["volume"].as_f64().unwrap()));
            assert!((-1.0..=1.0).contains(&l["curve"].as_f64().unwrap()));
            for k in ["attack_ms", "hold_ms", "release_ms"] {
                assert!(l[k].is_u64(), "{k} is a whole number of ms");
            }
        }
        let patterns = v["patterns"].as_array().unwrap();
        assert!((1..=8).contains(&patterns.len()));
        for p in patterns {
            assert_eq!(keys(p), ["name", "steps"]);
            let rows = p["steps"].as_array().unwrap();
            assert_eq!(rows.len(), 8, "8 rows, one per lane");
            for r in rows {
                let r = r.as_array().unwrap();
                assert_eq!(r.len(), 16);
                assert!(r.iter().all(|x| (0.0..=1.0).contains(&x.as_f64().unwrap())));
            }
        }
    }

    /// (channels, rate, bits, frames) from a canonical WAV header, checking the header as the deck reads it.
    pub(crate) fn wav_info(b: &[u8]) -> (u16, u32, u16, usize) {
        assert_eq!((&b[0..4], &b[8..16], &b[36..40]), (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..]));
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        assert_eq!(u16_at(20), 1, "plain PCM");
        assert_eq!(u32_at(4) as usize, b.len() - 8);
        let (ch, rate, bits, data) = (u16_at(22), u32_at(24), u16_at(34), u32_at(40) as usize);
        assert_eq!(data, b.len() - 44);
        assert_eq!(u32_at(28), rate * ch as u32 * 2);
        (ch, rate, bits, data / (2 * ch as usize))
    }

    fn sine(rate: u32, seconds: f64, hz: f32) -> Vec<f32> {
        (0..(rate as f64 * seconds) as usize).map(|i| 0.5 * (i as f32 * hz * std::f32::consts::TAU / rate as f32).sin()).collect()
    }

    #[test]
    fn bit_for_bit_from_a_16_bit_44k_source() {
        // A 16-bit 44.1 kHz stereo WAV (L and R differ), read as the export reads it (decode_native): the sample's data
        // is the file's data, byte for byte (no dither). The same file at 48 kHz is resampled and dithered.
        let dir = std::env::temp_dir().join(format!("dkprp_sampler_bits_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frames = 30_000usize;
        let mut data = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let l = ((i as f32 * 0.031).sin() * 20_000.0) as i16;
            let r = if i % 7 == 0 { -32768 } else { (i as i16).wrapping_mul(37) };
            data.extend_from_slice(&l.to_le_bytes());
            data.extend_from_slice(&r.to_le_bytes());
        }
        for (rate, exact) in [(44_100u32, true), (48_000, false)] {
            let path = dir.join(format!("src{rate}.wav"));
            let mut file = crate::stems::wav_header(2, rate, data.len() as u32);
            file.extend_from_slice(&data);
            std::fs::write(&path, &file).unwrap();
            let a = clubcraft_audio::decode::decode_native(&path).unwrap();
            let (wav, ch, n) = card_wav(&a.left, &a.right, a.sample_rate).unwrap();
            assert_eq!(wav_info(&wav).1, 44_100);
            if exact {
                assert_eq!((ch, n), (2, frames));
                assert!(wav[44..] == data[..], "a 16-bit 44.1 kHz source is written bit for bit");
            } else {
                assert_ne!(n, frames);
            }
        }
        // A mono 16-bit source (L = R) is written as mono, still bit for bit.
        let m: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) / 32768.0).collect();
        let (wav, ch, _) = card_wav(&m, &m, 44_100).unwrap();
        assert_eq!(ch, 1);
        assert!(wav[44..].chunks(2).zip(0..).all(|(b, i)| i16::from_le_bytes([b[0], b[1]]) == i - 500));
        // Off the 16-bit grid (a 24-bit or lossy source): dithered once. Plain rounding would give i everywhere.
        let fine: Vec<f32> = (0..1000).map(|i| (i as f32 + 0.25) / 32768.0).collect();
        let (wav, _, _) = card_wav(&fine, &fine, 44_100).unwrap();
        assert!(wav[44..].chunks(2).zip(0..).any(|(b, i)| i16::from_le_bytes([b[0], b[1]]) != i), "dithered");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn export_writes_the_chosen_kits_at_most_64() {
        let mut all: Vec<Kit> = (0..70).map(|i| new_kit(&format!("k{i:x}"), &format!("Kit {i}"))).collect();
        all[3].left_off = true;
        let (on, over) = chosen(all);
        assert_eq!((on.len(), over.len()), (64, 5));
        assert!(on.iter().all(|k| k.id != "k3") && on[3].id == "k4" && over[0].id == "k41", "oldest first, left-off kits skipped");
        assert!(valid_id("k0") && valid_id(&format!("k{}", "f".repeat(32))) && !valid_id(&format!("k{}", "f".repeat(33))) && !valid_id("k"));
        let long = new_kit("k1", &"x".repeat(60));
        assert_eq!(long.name.chars().count(), 48);
    }

    #[test]
    fn sample_conversion_caps_resamples_and_is_16_bit() {
        // 20 s of 48 kHz stereo: 44.1 kHz, 16-bit, stereo, exactly 15 s.
        let l = sine(48_000, 20.0, 440.0);
        let r: Vec<f32> = l.iter().map(|v| -v).collect();
        let (wav, ch, frames) = card_wav(&l, &r, 48_000).unwrap();
        assert_eq!(wav_info(&wav), (2, 44_100, 16, 15 * 44_100));
        assert_eq!((ch, frames), (2, MAX_FRAMES));
        // The cut fades out: the last frame is silent but for the dither.
        let last: Vec<i16> = wav[wav.len() - 4..].chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        assert!(last.iter().all(|v| v.abs() <= 1), "fade at the cut: {last:?}");
        // The same signal in both channels is mono; 22.05 kHz is resampled (twice the frames).
        let m = sine(22_050, 1.0, 220.0);
        let (wav, ch, frames) = card_wav(&m, &m, 22_050).unwrap();
        assert_eq!((wav_info(&wav).0, wav_info(&wav).1, ch), (1, 44_100, 1));
        assert!((frames as i64 - 44_100).abs() <= 2, "{frames}");
        // Already 44.1 kHz and short: the samples are kept, within the dither (two steps).
        let s = sine(44_100, 1.0, 1000.0);
        let (wav, _, frames) = card_wav(&s, &s, 44_100).unwrap();
        assert_eq!(frames, 44_100);
        for i in (0..frames).step_by(101) {
            let v = i16::from_le_bytes([wav[44 + 2 * i], wav[45 + 2 * i]]) as f32;
            assert!((v - s[i] * 32767.0).abs() <= 2.0, "{i}");
        }
        assert!(card_wav(&[], &[], 44_100).is_err());
        // Named by content: the same bytes, the same name.
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
    }

    #[test]
    fn kit_json_has_the_card_shape() {
        let mut k = new_kit("k3f9a01", " House kit ");
        k.lanes[0].name = "Kick".into();
        k.lanes[0].sample = Some(Sample { sha1: "1b2c".repeat(10), label: "kick.wav".into(), seconds: 0.4, channels: 1,
                                          source: Source::File { path: "C:/x/kick.wav".into() } });
        k.lanes[1].sample = Some(Sample { sha1: "ab".repeat(20), label: "gone.wav".into(), seconds: 1.0, channels: 2,
                                          source: Source::File { path: "C:/x/gone.wav".into() } });
        k.patterns[0].steps[0] = [1.0, 0.0, 0.0, 0.0].repeat(4);
        let v = card_json(&k, &|sha| sha.starts_with("1b2c"));
        tests::assert_card_kit(&v);
        assert_eq!((v["name"].as_str(), v["lanes"][0]["name"].as_str()), (Some("House kit"), Some("Kick")));
        assert_eq!(v["lanes"][0]["sample"], format!("/POCKETDECK/samplers/samples/{}.wav", "1b2c".repeat(10)));
        assert_eq!(v["lanes"][1]["sample"], "", "a sample that isn't on the card leaves the lane empty");
        assert_eq!(v["lanes"][0], json!({"name": "Kick", "sample": format!("/POCKETDECK/samplers/samples/{}.wav", "1b2c".repeat(10)), "mono": true,
            "direction": "forward", "rate": "n", "steps": 16, "pitch": 0.0, "volume": 0.75, "attack_ms": 0, "hold_ms": 0, "release_ms": 200,
            "curve": 0.0, "muted": false}), "the defaults of §4.1");
        assert_eq!(v["patterns"][0]["steps"][0], json!([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]));
        assert_eq!(v["patterns"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap()).collect::<String>(), "ABCDEFGH");
        assert_eq!(card_index(&[k.clone()]), json!({"version": 1, "kits": [{"id": "k3f9a01", "name": "House kit", "file": "/POCKETDECK/samplers/k3f9a01.json"}]}));
        assert!(is_kit_file("k3f9a01.json") && !is_kit_file("index.json") && !is_kit_file("K3F.json"));
        assert!(is_sample_file(&format!("{}.wav", "ab".repeat(20))) && !is_sample_file("kick.wav"));
    }

    #[test]
    fn clean_pads_and_brings_values_into_range() {
        let k: Kit = serde_json::from_value(json!({"id": "k1", "name": "", "swing": 2.0, "pattern": 12,
            "lanes": [{"name": "  ", "steps": 0, "pitch": 30, "volume": 1.5, "attack_ms": 9000.4, "release_ms": -5, "curve": -3,
                       "sample": {"sha1": "../../evil", "label": "x", "seconds": 1, "channels": 1, "source": {"kind": "file", "path": "x"}}},
                      {"name": "Snare", "direction": "pingpong", "rate": "t", "steps": 12}],
            "patterns": [{"name": "", "steps": [[0.5, 3, -1], []]}], "unknown": true})).unwrap();
        let k = clean(k);
        assert_eq!((k.name.as_str(), k.swing, k.pattern), ("Kit", 0.75, 7));
        assert_eq!((k.lanes.len(), k.patterns.len()), (8, 8));
        let l = &k.lanes[0];
        assert_eq!((l.name.as_str(), l.steps, l.pitch, l.volume, l.attack_ms, l.release_ms, l.curve), ("Lane 1", 1, 24.0, 1.0, 5000.0, 0.0, -1.0));
        assert!(l.sample.is_none(), "only a SHA-1 names a sample file");
        assert_eq!((k.lanes[1].direction, k.lanes[1].rate, k.lanes[1].steps), (Direction::Pingpong, Rate::T, 12));
        assert_eq!(k.lanes[7].name, "Lane 8");
        assert_eq!(&k.patterns[0].steps[0][..4], &[0.5, 1.0, 0.0, 0.0]);
        assert!(k.patterns.iter().all(|p| p.steps.len() == 8 && p.steps.iter().all(|r| r.len() == 16)));
        assert_eq!(k.patterns[7].name, "H");
        assert!(serde_json::from_value::<Kit>(json!({"lanes": [{"direction": "sideways"}]})).is_err());
    }

    #[test]
    fn previous_and_next_file_in_the_folder() {
        let dir = std::env::temp_dir().join(format!("dkprp_sampler_nb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["b kick.WAV", "a clap.mp3", "notes.txt", "c hat.flac"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let src = |f: &str| Source::File { path: dir.join(f).to_string_lossy().to_string() };
        let name = |s: Source| match s { Source::File { path } => Path::new(&path).file_name().unwrap().to_string_lossy().to_string(), _ => panic!() };
        assert_eq!(name(neighbour(&src("b kick.WAV"), 1).unwrap()), "c hat.flac");
        assert_eq!(name(neighbour(&src("b kick.WAV"), -1).unwrap()), "a clap.mp3");
        assert_eq!(name(neighbour(&src("c hat.flac"), 1).unwrap()), "a clap.mp3", "wraps round");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The parts that use the library database: run from export's full test (the database location is process-wide).
    /// Makes a kit with a sound from `track_id`'s drums stem and one from a file, checks every edit undoes, and returns
    /// the kit's id for the export round trip.
    pub(crate) fn data_test(tmp: &Path, track_id: i64) -> String {
        let (k, hid_new) = create("House kit").unwrap();
        assert_eq!(kits().unwrap().iter().filter(|x| x.id == k.id).count(), 1);
        // An edit: lane settings and steps. The UI's copy of a sample is ignored.
        let mut e = k.clone();
        e.lanes[0].name = "Kick".into();
        e.lanes[0].release_ms = 350.0;
        e.lanes[2].sample = Some(Sample { sha1: "ab".repeat(20), label: "sneaked in".into(), seconds: 1.0, channels: 1, source: Source::File { path: "x".into() } });
        e.patterns[0].steps[0] = [1.0, 0.0, 0.0, 0.0].repeat(4);
        e.swing = 0.2;
        let (k2, hid_edit) = update(&k.id, e).unwrap();
        assert_eq!((k2.lanes[0].release_ms, k2.swing, k2.patterns[0].steps[0][4]), (350.0, 0.2, 1.0));
        assert!(k2.lanes[2].sample.is_none(), "samples change only through set_sample");
        assert!(db::undo(hid_edit).unwrap());
        assert_eq!(kit(&k.id).unwrap().unwrap(), k, "undo puts the kit back as it was");
        let (_, _) = update(&k.id, k2.clone()).unwrap();

        // A sound from the track: its drums stem, 0.5-1.0 s; then the next stretch of the same length.
        let drop = Source::Track { track_id, start_ms: 500.0, end_ms: 1000.0, stem: Some("drums".into()), label: Some("Drop".into()) };
        let s = make_sample(&drop, &|_, _| {}, &|| false).unwrap();
        assert!((s.seconds - 0.5).abs() < 0.01 && sample_path(&s.sha1).exists(), "{s:?}");
        // Cut from the stems file (16-bit, 44.1 kHz): the stem's samples, bit for bit.
        let (dl, dr) = stems::read_stems(track_id).unwrap()[0].clone();
        assert_eq!(stems::STEM_NAMES[0], "drums");
        let want: Vec<i16> = if s.channels == 1 { dl[22_050..44_100].iter().map(|v| (v * 32768.0) as i16).collect() } else {
            dl[22_050..44_100].iter().zip(&dr[22_050..44_100]).flat_map(|(a, b)| [(a * 32768.0) as i16, (b * 32768.0) as i16]).collect() };
        let got: Vec<i16> = std::fs::read(sample_path(&s.sha1)).unwrap()[44..].chunks(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        assert!(got == want, "a stem slice is the stems file's samples, bit for bit");
        let (k3, hid_sample) = set_sample(&k.id, 1, Some(s.clone())).unwrap();
        assert_eq!((k3.lanes[1].name.as_str(), k3.lanes[0].name.as_str()), ("Drop drums", "Kick"), "a default lane name follows its sound");
        let Source::Track { start_ms, end_ms, label, .. } = neighbour(&drop, 1).unwrap() else { panic!() };
        assert_eq!((start_ms, end_ms, label), (1000.0, 1500.0, None));
        assert!(neighbour(&drop, -1).unwrap() != drop && neighbour(&Source::Track { track_id, start_ms: 0.0, end_ms: 500.0, stem: None, label: None }, -1).is_err());
        assert!(db::undo(hid_sample).unwrap());
        assert!(kit(&k.id).unwrap().unwrap().lanes[1].sample.is_none(), "undo removes the sample");
        set_sample(&k.id, 1, Some(s)).unwrap();
        // A sound from a file of 20 s: kept to 15 s. And the full mix of the track.
        let long = tmp.join("long.wav");
        std::fs::write(&long, crate::testaudio::wav(48_000, &sine(48_000, 20.0, 100.0))).unwrap();
        let f = make_sample(&Source::File { path: long.to_string_lossy().to_string() }, &|_, _| {}, &|| false).unwrap();
        assert_eq!(wav_info(&std::fs::read(sample_path(&f.sha1)).unwrap()), (1, 44_100, 16, MAX_FRAMES));
        set_sample(&k.id, 0, Some(f)).unwrap();
        let mix = make_sample(&Source::Track { track_id, start_ms: 2000.0, end_ms: 2468.75, stem: None, label: None }, &|_, _| {}, &|| false).unwrap();
        set_sample(&k.id, 3, Some(mix)).unwrap();
        assert!(make_sample(&Source::File { path: tmp.join("nope.wav").to_string_lossy().to_string() }, &|_, _| {}, &|| false).is_err());

        // Delete and undo; a new kit's undo removes it.
        let hid_del = delete(&k.id).unwrap();
        assert!(kit(&k.id).unwrap().is_none());
        assert!(db::undo(hid_del).unwrap());
        assert_eq!(kit(&k.id).unwrap().unwrap().lanes[0].name, "Kick");
        let (other, hid_other) = create("").unwrap();
        assert_eq!(other.name, "Kit");
        assert!(db::undo(hid_other).unwrap());
        assert!(kit(&other.id).unwrap().is_none());
        let _ = hid_new;
        k.id
    }
}
