//! Importing tracks and organising them: tags, artwork, playlists, cues.

use anyhow::Result;
use lofty::prelude::*;
use lofty::tag::ItemKey;
use rusqlite::params;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use crate::config;
use crate::db::{self, Row};

pub fn ext(p: &Path) -> String {
    p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase()
}

pub fn is_audio(p: &Path) -> bool {
    config::AUDIO_EXTENSIONS.contains(&ext(p).as_str())
}

#[derive(Default)]
pub struct Tags {
    pub title: String,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub comment: Option<String>,
    pub year: Option<u32>,
    pub track_number: Option<u32>,
    pub duration: Option<f64>,
    pub sample_rate: Option<u32>,
    pub bitrate: Option<u32>,
}

/// Title, artist etc. from the file's own tags (falls back to the filename).
pub fn read_tags(path: &Path) -> Tags {
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut info = Tags { title: stem.clone(), ..Default::default() };
    let Ok(f) = lofty::read_from_path(path) else { return info };
    let p = f.properties();
    info.duration = Some(p.duration().as_secs_f64());
    info.sample_rate = p.sample_rate();
    info.bitrate = p.audio_bitrate().or(p.overall_bitrate());
    if let Some(t) = f.primary_tag().or_else(|| f.first_tag()) {
        let s = |x: Option<std::borrow::Cow<str>>| x.map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        info.title = s(t.title()).unwrap_or(stem);
        info.artist = s(t.artist()).or_else(|| t.get_string(&ItemKey::AlbumArtist).map(str::to_string));
        info.album = s(t.album());
        info.genre = s(t.genre());
        // Some stores write a literal "0" as the comment; that means no comment.
        info.comment = s(t.comment()).filter(|c| c != "0");
        info.year = t.year();
        info.track_number = t.track();
    }
    info
}

/// Save embedded cover art as <artwork dir>/<id>.jpg; returns the path.
fn extract_artwork(path: &Path, track_id: i64) -> Option<String> {
    let f = lofty::read_from_path(path).ok()?;
    let data = f.tags().iter().flat_map(|t| t.pictures()).next()?.data().to_vec();
    let img = image::load_from_memory(&data).ok()?.thumbnail(500, 500).to_rgb8();
    let out = config::artwork_dir().join(format!("{track_id}.jpg"));
    save_jpeg(&img, &out, 88).ok()?;
    Some(out.to_string_lossy().to_string())
}

pub fn save_jpeg(img: &image::RgbImage, out: &Path, quality: u8) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, quality).encode_image(img)?;
    Ok(())
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if is_audio(&p) {
            out.push(p);
        }
    }
}

/// What adding music did: new tracks, ones that were already in the library (removed ones come back), and the
/// files or paths that couldn't be added, each with a plain reason.
#[derive(Debug, Default)]
pub struct ImportReport {
    pub added: Vec<i64>,
    pub already: usize,
    pub restored: usize,
    pub not_music: usize,
    pub failed: Vec<(String, String)>,
}

impl ImportReport {
    /// One plain sentence for the job list, e.g. "Added 3 tracks. 1 already in the library."
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        let n = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        if !self.added.is_empty() {
            parts.push(format!("Added {}.", n(self.added.len(), "track", "tracks")));
        }
        if self.restored > 0 {
            parts.push(format!("{} back in the library.", n(self.restored, "removed track", "removed tracks")));
        }
        if self.already > 0 {
            parts.push(format!("{} already in the library.", n(self.already, "track", "tracks")));
        }
        if self.not_music > 0 {
            parts.push(format!("Skipped {} that {} music.", n(self.not_music, "file", "files"), if self.not_music == 1 { "isn't" } else { "aren't" }));
        }
        if !self.failed.is_empty() {
            let list: Vec<String> = self.failed.iter().take(5).map(|(p, why)| {
                let name = Path::new(p).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| p.clone());
                format!("{name} ({why})")
            }).collect();
            let more = if self.failed.len() > 5 { format!(" and {} more", self.failed.len() - 5) } else { String::new() };
            parts.push(format!("Couldn't add {}: {}{more}.", n(self.failed.len(), "item", "items"), list.join(", ")));
        }
        if parts.is_empty() {
            return "No music found.".into();
        }
        parts.join(" ")
    }
}

/// Add files, or every audio file inside folders. Returns new track ids; fails on the first file that can't be added.
pub fn import_paths(paths: &[String]) -> Result<Vec<i64>> {
    let r = import_files(paths, &|_, _| {}, &|| false)?;
    if let Some((p, why)) = r.failed.first() {
        anyhow::bail!("{p}: {why}");
    }
    Ok(r.added)
}

/// Add files, or every audio file inside folders, one by one: a file that can't be added is listed in the report
/// and the rest still go in. `progress(fraction, file name)`; `cancelled()` stops between files.
pub fn import_files(paths: &[String], progress: &dyn Fn(f64, &str), cancelled: &dyn Fn() -> bool) -> Result<ImportReport> {
    let mut r = ImportReport::default();
    let mut files = Vec::new();
    for p in paths {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            walk(&pb, &mut files);
        } else if !pb.exists() {
            r.failed.push((p.clone(), "not found".into()));
        } else if is_audio(&pb) {
            files.push(pb);
        } else {
            r.not_music += 1;
        }
    }
    files.sort();
    let total = files.len().max(1) as f64;
    for (i, f) in files.into_iter().enumerate() {
        if cancelled() {
            break;
        }
        progress(i as f64 / total, &f.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
        let shown = f.to_string_lossy().to_string();
        match import_file(&f) {
            Ok(Added::New(tid)) => r.added.push(tid),
            Ok(Added::Restored) => r.restored += 1,
            Ok(Added::Already) => r.already += 1,
            Err(e) => r.failed.push((shown, plain_reason(&e))),
        }
    }
    if !r.added.is_empty() {
        db::tx(|c| db::log(c, "import", json!({"count": r.added.len()}), Some(json!({"kind": "none"}))))?;
    }
    Ok(r)
}

enum Added { New(i64), Restored, Already }

fn import_file(f: &Path) -> Result<Added> {
    let f = std::fs::canonicalize(f).unwrap_or_else(|_| f.to_path_buf());
    let path = clean_path(&f);
    if let Some(existing) = db::one("SELECT id, deleted FROM tracks WHERE path=?", &[json!(path)])? {
        if existing["deleted"].as_i64() == Some(1) {
            db::tx(|c| Ok(c.execute("UPDATE tracks SET deleted=0 WHERE id=?", [existing["id"].as_i64()])?))?;
            return Ok(Added::Restored);
        }
        return Ok(Added::Already);
    }
    let size = std::fs::metadata(&f)?.len() as i64;
    // Open it once, so a file that can't be read fails here, not in the library later.
    std::fs::File::open(&f)?;
    let t = read_tags(&f);
    let tid = db::tx(|c| {
        c.execute("INSERT INTO tracks(path, title, artist, album, genre, comment, year, track_number,
                   duration, sample_rate, bitrate, file_size, added_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  params![path, t.title, t.artist, t.album, t.genre, t.comment, t.year, t.track_number,
                          t.duration, t.sample_rate, t.bitrate, size, db::now()])?;
        Ok(c.last_insert_rowid())
    })?;
    if let Some(art) = extract_artwork(&f, tid) {
        db::tx(|c| Ok(c.execute("UPDATE tracks SET artwork=? WHERE id=?", params![art, tid])?))?;
    }
    Ok(Added::New(tid))
}

/// A reason a person can act on, rather than an OS error code.
fn plain_reason(e: &anyhow::Error) -> String {
    match e.downcast_ref::<std::io::Error>().map(std::io::Error::kind) {
        Some(std::io::ErrorKind::NotFound) => "not found".into(),
        Some(std::io::ErrorKind::PermissionDenied) => "no permission to read it".into(),
        _ => format!("{e:#}").chars().take(160).collect(),
    }
}

/// canonicalize() gives \\?\C:\... on Windows; store the plain form, as before.
fn clean_path(p: &Path) -> String {
    let s = p.to_string_lossy().to_string();
    s.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(s)
}

/// Hide tracks from the library. Files are never deleted. Undoable.
pub fn remove_tracks(ids: &[i64]) -> Result<i64> {
    db::tx(|c| {
        c.execute(&format!("UPDATE tracks SET deleted=1 WHERE id IN ({})", db::marks(ids.len())),
                  rusqlite::params_from_iter(ids))?;
        db::log(c, "remove_tracks", json!({"ids": ids}), Some(json!({"kind": "undelete", "ids": ids})))
    })
}

// ── Playlists ────────────────────────────────────────────────────────────────

pub fn playlist_tree() -> Result<Vec<Row>> {
    let mut rows = db::query("SELECT * FROM playlists ORDER BY parent_id, sort, name", &[])?;
    let counts = db::query("SELECT playlist_id, COUNT(*) n FROM playlist_tracks GROUP BY playlist_id", &[])?;
    for r in &mut rows {
        let n = match r.get("rule").and_then(Value::as_str) {
            Some(rule) => json!(smart_track_ids(rule)?.len()),
            None => counts.iter().find(|c| c["playlist_id"] == r["id"]).map(|c| c["n"].clone()).unwrap_or(json!(0)),
        };
        r.insert("count".into(), n);
        // The rule as JSON, not a string, so the UI edits it as it is.
        let rule = r.get("rule").and_then(Value::as_str).and_then(|s| serde_json::from_str::<Value>(s).ok());
        r.insert("rule".into(), rule.unwrap_or(Value::Null));
    }
    Ok(rows)
}

/// The rule of a smart playlist (JSON text), or None for an ordinary one.
pub fn playlist_rule(pid: i64) -> Result<Option<String>> {
    Ok(db::one("SELECT rule FROM playlists WHERE id=?", &[json!(pid)])?.and_then(|r| r.get("rule").and_then(Value::as_str).map(str::to_string)))
}

// ── Search filters (the search box) and smart playlist rules: one filter ─────────

/// A library filter. The search box writes it as text (`Filter::parse`): words, `-word` to leave out, and
/// `field:value` filters; a smart playlist's rule (JSON) holds the same, plus an optional `query` in the search
/// box's syntax. Every part must match.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Filter {
    /// Each word must be in title, artist, album, genre, comment or key.
    pub words: Vec<String>,
    /// None of these may be.
    pub without: Vec<String>,
    /// (field, text): the field contains the text (artist, title, album, genre, comment).
    pub contains: Vec<(String, String)>,
    pub bpm: (Option<f64>, Option<f64>),
    pub energy: (Option<f64>, Option<f64>),
    pub rating: (Option<f64>, Option<f64>),
    pub year: (Option<f64>, Option<f64>),
    /// Camelot codes (after the deck's key shift) or key names ("Am").
    pub keys: Vec<String>,
    pub moods: Vec<String>,
    pub intents: Vec<String>,
    pub added_days: Option<f64>,
    /// Facts a track must have / must not have (see FACTS).
    pub has: Vec<String>,
    pub not: Vec<String>,
    /// Cue sources (rekordbox, serato): the track has cues imported from one of them.
    pub sources: Vec<String>,
}

/// What `has:` / `no:` / `is:` can ask about.
pub const FACTS: &[&str] = &["cues", "hotcues", "memory", "loops", "imported", "stems", "artwork", "analysed", "grid", "mixpoints",
                             "vocals", "missing", "edited", "rated"];

/// "120-128", "120+", ">120", "<128", "126" (a single value: ± `exact_slack`).
fn range(v: &str, exact_slack: f64) -> Option<(Option<f64>, Option<f64>)> {
    let v = v.trim();
    let num = |s: &str| s.trim().parse::<f64>().ok().filter(|x| x.is_finite());
    if let Some(x) = v.strip_suffix('+').and_then(num) { return Some((Some(x), None)); }
    if let Some(x) = v.strip_prefix(">=").or_else(|| v.strip_prefix('>')).and_then(num) { return Some((Some(x), None)); }
    if let Some(x) = v.strip_prefix("<=").or_else(|| v.strip_prefix('<')).and_then(num) { return Some((None, Some(x))); }
    if let Some((a, b)) = v.split_once('-').filter(|(a, _)| !a.is_empty()) {
        let (a, b) = (num(a)?, num(b)?);
        return Some((Some(a.min(b)), Some(a.max(b))));
    }
    num(v).map(|x| (Some(x - exact_slack), Some(x + exact_slack)))
}

/// Camelot neighbours that mix: same, ±1 on the wheel, the relative major / minor.
pub fn compatible_keys(code: &str) -> Vec<String> {
    let code = code.trim().to_uppercase();
    let (n, l) = code.split_at(code.len().saturating_sub(1));
    let Ok(n) = n.parse::<i64>() else { return vec![code] };
    if !(1..=12).contains(&n) || !(l == "A" || l == "B") { return vec![code]; }
    let wrap = |x: i64| (x - 1).rem_euclid(12) + 1;
    let other = if l == "A" { "B" } else { "A" };
    vec![format!("{n}{l}"), format!("{}{l}", wrap(n - 1)), format!("{}{l}", wrap(n + 1)), format!("{n}{other}")]
}

/// Search box words: quotes keep a phrase together.
fn tokens(q: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (vec![], String::new(), false);
    for ch in q.chars() {
        match ch {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => { if !cur.is_empty() { out.push(std::mem::take(&mut cur)); } }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

impl Filter {
    /// The search box's text. Unknown `x:y` is an ordinary word (so "12:30" still searches).
    pub fn parse(q: &str) -> Filter {
        let mut f = Filter::default();
        for tok in tokens(q) {
            let lower = tok.to_lowercase();
            if let Some(w) = lower.strip_prefix('-').filter(|w| !w.is_empty() && !w.starts_with(|c: char| c.is_ascii_digit())) {
                f.without.push(w.to_string());
                continue;
            }
            let Some((k, v)) = lower.split_once(':').filter(|(_, v)| !v.is_empty()) else {
                f.words.push(lower);
                continue;
            };
            let list = || v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect::<Vec<_>>();
            let ok = match k {
                "bpm" | "tempo" => range(v, 0.5).map(|r| f.bpm = r).is_some(),
                "energy" => range(v, 0.0).map(|r| f.energy = r).is_some(),
                "rating" | "stars" => range(v, 0.0).map(|r| f.rating = r).is_some(),
                "year" => range(v, 0.0).map(|r| f.year = r).is_some(),
                "key" => {
                    for k in list() {
                        match k.strip_suffix('~').or_else(|| k.strip_suffix('+')) {
                            Some(base) => f.keys.extend(compatible_keys(base)),
                            None => f.keys.push(k.to_uppercase()),
                        }
                    }
                    true
                }
                "mood" => { f.moods.extend(list()); true }
                "intent" => { f.intents.extend(list()); true }
                "artist" | "title" | "album" | "genre" | "comment" => { f.contains.push((k.to_string(), v.to_string())); true }
                "added" => {
                    let (n, unit) = v.split_at(v.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(v.len()));
                    let days = n.parse::<f64>().ok().map(|n| n * match unit { "w" => 7.0, "m" => 30.0, "y" => 365.0, _ => 1.0 });
                    days.map(|d| f.added_days = Some(d)).is_some()
                }
                "has" | "is" if FACTS.contains(&v) => { f.has.push(v.to_string()); true }
                "is" if v == "unanalysed" || v == "unanalyzed" => { f.not.push("analysed".into()); true }
                "is" if v == "analyzed" => { f.has.push("analysed".into()); true }
                "no" | "not" if FACTS.contains(&v) => { f.not.push(v.to_string()); true }
                "source" | "from" => { f.sources.extend(list()); true }
                _ => false,
            };
            if !ok {
                f.words.push(lower);
            }
        }
        f
    }

    /// A smart playlist's rule: text, bpm_min/max, energy_min/max, rating_min/max, year_min/max, keys, moods,
    /// intents, stems (true), genre, added_days, has, not, sources. Its `query` is a second filter
    /// (`Filter::parse`) that must match too.
    pub fn from_rule(r: &Value) -> Filter {
        let mut f = Filter::parse(r["text"].as_str().unwrap_or(""));
        let num = |k: &str| r[k].as_f64();
        let pair = |a: &str, b: &str, cur: (Option<f64>, Option<f64>)| (num(a).or(cur.0), num(b).or(cur.1));
        f.bpm = pair("bpm_min", "bpm_max", f.bpm);
        f.energy = pair("energy_min", "energy_max", f.energy);
        f.rating = pair("rating_min", "rating_max", f.rating);
        f.year = pair("year_min", "year_max", f.year);
        let list = |k: &str| -> Vec<String> { r[k].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default() };
        f.keys.extend(list("keys").into_iter().map(|k| k.to_uppercase()));
        f.moods.extend(list("moods"));
        f.intents.extend(list("intents"));
        f.has.extend(list("has"));
        f.not.extend(list("not"));
        f.sources.extend(list("sources"));
        if r["stems"].as_bool() == Some(true) { f.has.push("stems".into()); }
        if let Some(g) = r["genre"].as_str().filter(|g| !g.trim().is_empty()) { f.contains.push(("genre".into(), g.trim().to_lowercase())); }
        if let Some(d) = num("added_days") { f.added_days = Some(d); }
        f
    }

    pub fn is_empty(&self) -> bool {
        *self == Filter::default()
    }

    /// Does a row of `filter_rows` match?
    pub fn matches(&self, t: &Row) -> bool {
        let s = |k: &str| t.get(k).and_then(Value::as_str).unwrap_or("").to_lowercase();
        let n = |k: &str| t.get(k).and_then(Value::as_f64);
        let within = |v: Option<f64>, (lo, hi): (Option<f64>, Option<f64>)| {
            (lo.is_none() && hi.is_none()) || v.is_some_and(|v| lo.is_none_or(|l| v >= l) && hi.is_none_or(|h| v <= h))
        };
        if !within(n("bpm"), self.bpm) || !within(n("energy"), self.energy) || !within(n("year"), self.year) { return false; }
        if (self.rating.0.is_some() || self.rating.1.is_some()) && !within(Some(n("rating").unwrap_or(0.0)), self.rating) { return false; }
        if !self.words.is_empty() || !self.without.is_empty() {
            let text = ["title", "artist", "album", "genre", "comment", "camelot", "musical_key", "shifted_camelot"].iter().map(|k| s(k)).collect::<Vec<_>>().join(" ");
            if !self.words.iter().all(|w| text.contains(w.as_str())) || self.without.iter().any(|w| text.contains(w.as_str())) { return false; }
        }
        if !self.contains.iter().all(|(k, v)| s(k).contains(v.as_str())) { return false; }
        if !self.keys.is_empty() {
            let shifted = crate::analysis::shifted_key(t.get("camelot").and_then(Value::as_str), t.get("key_shift").and_then(Value::as_i64).unwrap_or(0));
            let (code, name) = match &shifted {
                Some((c, nm)) => (c.to_uppercase(), nm.to_uppercase()),
                None => (s("camelot").to_uppercase(), s("musical_key").to_uppercase()),
            };
            if code.is_empty() || !self.keys.iter().any(|k| *k == code || *k == name) { return false; }
        }
        if !self.moods.is_empty() && !self.moods.iter().any(|m| m.eq_ignore_ascii_case(&s("mood"))) { return false; }
        if !self.intents.is_empty() {
            let i = Some(s("intent")).filter(|i| !i.is_empty()).unwrap_or_else(|| "mix".into());
            if !self.intents.iter().any(|x| x.eq_ignore_ascii_case(&i)) { return false; }
        }
        if let Some(d) = self.added_days {
            if n("added_at").is_none_or(|a| a < db::now() - d * 86_400.0) { return false; }
        }
        let fact = |f: &str| -> bool {
            let count = |k: &str| n(k).unwrap_or(0.0) > 0.0;
            match f {
                "cues" => count("hot_n") || count("mem_n"),
                "hotcues" => count("hot_n"),
                "memory" => count("mem_n"),
                "loops" => count("loop_n"),
                "imported" => !s("cue_sources").is_empty(),
                "stems" => s("stems") == "done",
                "artwork" => t.get("artwork").is_some_and(|v| !v.is_null()),
                "analysed" => n("analysed_at").is_some(),
                "grid" => n("grid_ok_at").is_some(),
                "mixpoints" => n("mix_in_ms").is_some() || n("mix_out_ms").is_some(),
                "vocals" => n("first_vocal_ms").is_some(),
                "missing" => !Path::new(t.get("path").and_then(Value::as_str).unwrap_or("")).exists(),
                "edited" => !matches!(s("edited").as_str(), "" | "[]"),
                "rated" => n("rating").unwrap_or(0.0) > 0.0,
                _ => true,
            }
        };
        if !self.has.iter().all(|f| fact(f)) || self.not.iter().any(|f| fact(f)) { return false; }
        if !self.sources.is_empty() {
            let have = s("cue_sources");
            if !self.sources.iter().any(|x| have.split(',').any(|h| h == x.to_lowercase())) { return false; }
        }
        true
    }
}

/// The columns `Filter::matches` reads, for every track in the library.
pub fn filter_rows() -> Result<Vec<Row>> {
    db::query("SELECT id, path, title, artist, album, genre, comment, year, bpm, energy, rating, camelot, musical_key, key_shift, mood, \
               intent, stems, artwork, added_at, analysed_at, grid_ok_at, mix_in_ms, mix_out_ms, first_vocal_ms, edited, \
               (SELECT COUNT(*) FROM cues WHERE track_id=tracks.id AND slot>0) hot_n, \
               (SELECT COUNT(*) FROM cues WHERE track_id=tracks.id AND slot=0) mem_n, \
               (SELECT COUNT(*) FROM cues WHERE track_id=tracks.id AND end_ms IS NOT NULL) loop_n, \
               (SELECT group_concat(DISTINCT source) FROM cues WHERE track_id=tracks.id AND source IS NOT NULL) cue_sources \
               FROM tracks WHERE deleted=0", &[])
}

/// Ids of the tracks every filter matches.
pub fn matching_ids(filters: &[&Filter]) -> Result<std::collections::HashSet<i64>> {
    let mut rows = filter_rows()?;
    rows.iter_mut().for_each(crate::analysis::add_shifted_key);
    Ok(rows.iter().filter(|t| filters.iter().all(|f| f.matches(t))).filter_map(|t| t["id"].as_i64()).collect())
}

/// A smart playlist's tracks: every library track the rule matches (`Filter::from_rule`, and its `query`), by
/// tempo then title.
pub fn smart_track_ids(rule: &str) -> Result<Vec<i64>> {
    let r: Value = serde_json::from_str(rule).unwrap_or(json!({}));
    let (a, b) = (Filter::from_rule(&r), Filter::parse(r["query"].as_str().unwrap_or("")));
    let ids = matching_ids(&[&a, &b])?;
    let mut rows = db::query("SELECT id, title, bpm FROM tracks WHERE deleted=0", &[])?;
    rows.retain(|t| t["id"].as_i64().is_some_and(|i| ids.contains(&i)));
    rows.sort_by(|a, b| a["bpm"].as_f64().unwrap_or(0.0).total_cmp(&b["bpm"].as_f64().unwrap_or(0.0))
        .then_with(|| a["title"].as_str().unwrap_or("").to_lowercase().cmp(&b["title"].as_str().unwrap_or("").to_lowercase())));
    Ok(rows.iter().filter_map(|t| t["id"].as_i64()).collect())
}

/// Set or clear a playlist's rule (an ordinary playlist becomes smart and vice versa; its own tracks are dropped).
pub fn set_playlist_rule(pid: i64, rule: Option<&Value>) -> Result<()> {
    let text = rule.filter(|r| r.is_object()).map(|r| r.to_string());
    db::tx(|c| {
        c.execute("UPDATE playlists SET rule=? WHERE id=?", params![text, pid])?;
        if text.is_some() {
            c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pid])?;
        }
        db::log(c, "playlist_rule", json!({"playlist_id": pid, "smart": text.is_some()}), None)
    })?;
    Ok(())
}

pub fn create_playlist(name: &str, parent_id: i64, is_folder: bool) -> Result<Row> {
    let name = if name.trim().is_empty() { "Untitled" } else { name.trim() };
    let id = db::tx(|c| {
        let sort: i64 = c.query_row("SELECT COALESCE(MAX(sort),0)+1 FROM playlists WHERE parent_id=?", [parent_id], |r| r.get(0))?;
        c.execute("INSERT INTO playlists(name, parent_id, is_folder, sort) VALUES (?,?,?,?)",
                  params![name, parent_id, is_folder as i64, sort])?;
        let id = c.last_insert_rowid();
        db::log(c, "create_playlist", json!({"id": id, "name": name}), None)?;
        Ok(id)
    })?;
    Ok(db::one("SELECT * FROM playlists WHERE id=?", &[json!(id)])?.unwrap_or_default())
}

pub fn rename_playlist(pid: i64, name: &str) -> Result<()> {
    db::tx(|c| Ok(c.execute("UPDATE playlists SET name=? WHERE id=?", params![name, pid])?))?;
    Ok(())
}

/// Deletes a playlist (and anything inside a folder). Tracks stay in the library.
pub fn delete_playlist(pid: i64) -> Result<()> {
    db::tx(|c| {
        let (mut ids, mut todo) = (vec![], vec![pid]);
        while let Some(p) = todo.pop() {
            ids.push(p);
            let mut st = c.prepare("SELECT id FROM playlists WHERE parent_id=?")?;
            todo.extend(st.query_map([p], |r| r.get::<_, i64>(0))?.flatten());
        }
        let q = db::marks(ids.len());
        c.execute(&format!("DELETE FROM playlist_tracks WHERE playlist_id IN ({q})"), rusqlite::params_from_iter(&ids))?;
        c.execute(&format!("DELETE FROM playlists WHERE id IN ({q})"), rusqlite::params_from_iter(&ids))?;
        db::log(c, "delete_playlist", json!({"ids": ids}), None)
    })?;
    Ok(())
}

pub fn playlist_track_ids(pid: i64) -> Result<Vec<i64>> {
    if let Some(rule) = playlist_rule(pid)? {
        return smart_track_ids(&rule);
    }
    Ok(db::query("SELECT track_id FROM playlist_tracks WHERE playlist_id=? ORDER BY position", &[json!(pid)])?
        .iter().filter_map(|r| r["track_id"].as_i64()).collect())
}

/// Replace the playlist's order (used for add, remove and reorder). Undoable.
pub fn set_playlist_tracks(pid: i64, track_ids: &[i64], action: &str) -> Result<i64> {
    if playlist_rule(pid)?.is_some() {
        anyhow::bail!("A smart playlist fills itself from its rule: edit the rule instead");
    }
    let before = playlist_track_ids(pid)?;
    db::tx(|c| {
        c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pid])?;
        for (i, t) in track_ids.iter().enumerate() {
            c.execute("INSERT INTO playlist_tracks VALUES (?,?,?)", params![pid, t, i as i64])?;
        }
        db::log(c, action, json!({"playlist_id": pid, "count": track_ids.len()}),
                Some(json!({"kind": "playlist_restore", "playlist_id": pid, "tracks": before})))
    })
}

pub fn add_to_playlist(pid: i64, track_ids: &[i64]) -> Result<i64> {
    let mut ids = playlist_track_ids(pid)?;
    for t in track_ids {
        if !ids.contains(t) {
            ids.push(*t);
        }
    }
    set_playlist_tracks(pid, &ids, "add_to_playlist")
}

// ── Cues ─────────────────────────────────────────────────────────────────────

pub fn cues(track_id: i64) -> Result<Vec<Row>> {
    db::query("SELECT * FROM cues WHERE track_id=? ORDER BY slot=0, slot, start_ms", &[json!(track_id)])
}

/// Replace a track's cues. Each cue: slot (0-8), start_ms, optional end_ms / label / auto / source.
/// `source` (an imported cue's program) is kept only while the cue is as it was imported: a cue the DJ moves,
/// resizes or renames is the DJ's own from then on (contract 0.2: edited cues become `user`).
pub fn set_cues(track_id: i64, new: &[Value]) -> Result<i64> {
    if db::is_locked(track_id) {
        return Err(anyhow::anyhow!(db::LOCKED_MESSAGE));
    }
    let before = cues(track_id)?;
    let mut seen = vec![];
    let mut clean = vec![];
    for q in new {
        let slot = q["slot"].as_i64().unwrap_or(0);
        if slot != 0 && seen.contains(&slot) {
            continue;
        }
        seen.push(slot);
        let start = q["start_ms"].as_f64().ok_or_else(|| anyhow::anyhow!("cue needs start_ms"))? as i64;
        let end = q["end_ms"].as_f64().map(|v| v as i64);
        let label = q["label"].as_str().map(str::to_string);
        let source = q["source"].as_str().filter(|src| before.iter().any(|b| {
            b["source"].as_str() == Some(*src) && b["slot"].as_i64() == Some(slot) && b["start_ms"].as_i64() == Some(start)
                && b["end_ms"].as_i64() == end && b["label"].as_str() == label.as_deref()
        })).map(str::to_string);
        clean.push((slot, start, end, label, q["auto"].as_i64().unwrap_or(0), source));
    }
    db::tx(|c| {
        c.execute("DELETE FROM cues WHERE track_id=?", [track_id])?;
        for (slot, start, end, label, auto, source) in &clean {
            c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,?,?,?,?)",
                      params![track_id, slot, start, end, label, auto, source])?;
        }
        db::log(c, "edit_cues", json!({"track_id": track_id, "count": clean.len()}),
                Some(json!({"kind": "cues_restore", "track_id": track_id, "cues": before})))
    })
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    #[test]
    fn search_text_becomes_filters() {
        let f = Filter::parse(r#"deep "nu disco" bpm:120-124 key:8a~ rating:4+ has:cues no:stems -remix added:2w source:serato 12:30"#);
        assert_eq!(f.words, ["deep", "nu disco", "12:30"]);
        assert_eq!(f.without, ["remix"]);
        assert_eq!(f.bpm, (Some(120.0), Some(124.0)));
        assert_eq!(f.keys, ["8A", "7A", "9A", "8B"]);
        assert_eq!(f.rating, (Some(4.0), None));
        assert_eq!((f.has.clone(), f.not.clone(), f.added_days, f.sources.clone()), (vec!["cues".to_string()], vec!["stems".to_string()], Some(14.0), vec!["serato".to_string()]));
        assert_eq!(Filter::parse("bpm:126").bpm, (Some(125.5), Some(126.5)));
        assert_eq!(Filter::parse("bpm:<100").bpm, (None, Some(100.0)));
        assert_eq!(Filter::parse("key:12B~").keys, ["12B", "11B", "1B", "12A"]);
        assert_eq!(Filter::parse("bpm:fast").words, ["bpm:fast"]);    // not a number: an ordinary word
        assert!(Filter::parse("").is_empty());
    }

    #[test]
    fn rules_and_rows() {
        let row = |v: Value| v.as_object().unwrap().clone();
        let t = row(json!({"id": 1, "title": "Night Drive", "artist": "Ana", "genre": "Deep House", "bpm": 122.0, "energy": 6, "rating": 4,
                           "camelot": "8A", "musical_key": "Am", "key_shift": 0, "hot_n": 2, "mem_n": 0, "loop_n": 1, "cue_sources": "serato",
                           "added_at": db::now() - 3.0 * 86_400.0, "analysed_at": 1.0, "stems": "none"}));
        for (q, want) in [("night", true), ("night -drive", false), ("genre:house bpm:120-124", true), ("key:9A~", true), ("key:Am", true),
                          ("key:3B", false), ("rating:5", false), ("has:loops is:analysed", true), ("has:stems", false), ("no:memory", true),
                          ("added:2d", false), ("added:1w", true), ("source:rekordbox", false), ("source:serato", true), ("energy:7+", false)] {
            assert_eq!(Filter::parse(q).matches(&t), want, "{q}");
        }
        let r = Filter::from_rule(&json!({"bpm_min": 120, "bpm_max": 125, "keys": ["8a"], "genre": "house", "rating_min": 3, "has": ["hotcues"]}));
        assert!(r.matches(&t));
        assert!(!Filter::from_rule(&json!({"stems": true})).matches(&t));
    }
}

/// Filters and smart playlists on the real database (called from usb.rs's database test, which has one
/// analysed track with hot cue A and a memory cue by then), and a bulk edit with one undo.
#[cfg(test)]
pub fn filter_test(_tmp: &Path) {
    let ids = matching_ids(&[&Filter::parse("has:hotcues has:memory is:analysed no:loops")]).unwrap();
    assert!(!ids.is_empty());
    let id = *ids.iter().next().unwrap();
    assert!(!matching_ids(&[&Filter::parse("no:cues")]).unwrap().contains(&id));
    let pl = create_playlist("Has cues", 0, false).unwrap()["id"].as_i64().unwrap();
    set_playlist_rule(pl, Some(&json!({"query": "has:cues -nothingmatchesthis"}))).unwrap();
    assert!(playlist_track_ids(pl).unwrap().contains(&id));
    set_playlist_rule(pl, Some(&json!({"query": "has:cues", "bpm_min": 300}))).unwrap();
    assert!(playlist_track_ids(pl).unwrap().is_empty(), "rule and query must both match");
    delete_playlist(pl).unwrap();
    // Bulk edit: one history entry, one undo for all.
    let before = db::track(id).unwrap().unwrap();
    let f = |v: Value| v.as_object().unwrap().clone();
    let hid = db::update_tracks(&[(id, f(json!({"genre": "Bulk", "rating": 3})))]).unwrap().unwrap();
    assert!(matching_ids(&[&Filter::parse("genre:bulk rating:3")]).unwrap().contains(&id));
    assert!(db::update_tracks(&[(id, f(json!({"rating": 9})))]).is_err());
    db::undo(hid).unwrap();
    let after = db::track(id).unwrap().unwrap();
    assert_eq!((&after["genre"], &after["rating"]), (&before["genre"], &before["rating"]));
}

/// Adding music one file at a time (the import job): a missing path or a non-music file doesn't stop the rest,
/// a second add finds the track already there, and a removed track comes back.
#[cfg(test)]
pub fn import_files_test(tmp: &Path) {
    let dir = tmp.join("import_job");
    std::fs::create_dir_all(&dir).unwrap();
    let song = dir.join("Job Song.wav");
    let y = crate::testaudio::music(44100, 5.0, 124.0, 0.1, crate::testaudio::A_MINOR);
    std::fs::write(&song, crate::testaudio::wav(44100, &y)).unwrap();
    std::fs::write(dir.join("notes.txt"), "not music").unwrap();
    let s = |p: &Path| p.to_string_lossy().to_string();
    let missing = s(&dir.join("Gone.wav"));
    let r = import_files(&[s(&song), s(&dir.join("notes.txt")), missing.clone()], &|_, _| {}, &|| false).unwrap();
    assert_eq!((r.added.len(), r.not_music, r.failed.len()), (1, 1, 1), "{r:?}");
    assert_eq!(r.failed[0], (missing.clone(), "not found".to_string()));
    assert_eq!(r.summary(), "Added 1 track. Skipped 1 file that isn't music. Couldn't add 1 item: Gone.wav (not found).");
    assert!(import_paths(&[missing]).is_err(), "import_paths fails on a file it can't add");
    let again = import_files(&[s(&dir)], &|_, _| {}, &|| false).unwrap();
    assert_eq!((again.added.len(), again.already, again.summary().as_str()), (0, 1, "1 track already in the library."));
    remove_tracks(&r.added).unwrap();
    assert_eq!(import_files(&[s(&song)], &|_, _| {}, &|| false).unwrap().restored, 1);
    assert_eq!(import_files(&[], &|_, _| {}, &|| false).unwrap().summary(), "No music found.");
}
