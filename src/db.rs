//! The library database (SQLite). One file, no server. Same file and schema as
//! the old Python app, so an existing library carries over.
//!
//! Tables
//!   tracks          one row per audio file
//!   cues            hot cues (slot 1-8) and memory cues (slot 0) per track
//!   playlists       folders and playlists (a tree via parent_id)
//!   playlist_tracks which tracks are in which playlist, in order
//!   history         every edit, so changes can be undone and audited
//!   osc_lanes       show automation: the OSC lanes of a track, as JSON (src/osc.rs, docs/OSC.md)
//!   sampler_kits    DECK001 sampler kits, one JSON kit per row (src/sampler.rs, firmware FOUR_DECKS_DESIGN §4.1)

use anyhow::Result;
use rusqlite::types::{Value as Sql, ValueRef};
use rusqlite::{params, params_from_iter, Connection};
use serde_json::{json, Map, Value};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::config;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS tracks (
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,
  title TEXT, artist TEXT, album TEXT, genre TEXT, comment TEXT,
  year INTEGER, track_number INTEGER,
  duration REAL, sample_rate INTEGER, bitrate INTEGER, file_size INTEGER,
  bpm REAL, musical_key TEXT, camelot TEXT, energy INTEGER,
  rating INTEGER DEFAULT 0, color INTEGER DEFAULT 0,
  artwork TEXT,
  added_at REAL, analysed_at REAL,
  stems TEXT DEFAULT 'none',          -- none | queued | running | done | failed
  deleted INTEGER DEFAULT 0           -- soft delete, so it can be undone
);
CREATE TABLE IF NOT EXISTS cues (
  id INTEGER PRIMARY KEY,
  track_id INTEGER NOT NULL REFERENCES tracks(id),
  slot INTEGER NOT NULL,              -- 1-8 hot cue A-H, 0 memory cue
  start_ms INTEGER NOT NULL,
  end_ms INTEGER,                     -- set for loops
  label TEXT,
  auto INTEGER DEFAULT 0              -- placed by analysis, not by the user
  -- source TEXT (added below): the program an imported cue came from
);
CREATE TABLE IF NOT EXISTS playlists (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  parent_id INTEGER DEFAULT 0,
  is_folder INTEGER DEFAULT 0,
  sort INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS playlist_tracks (
  playlist_id INTEGER NOT NULL,
  track_id INTEGER NOT NULL,
  position INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY,
  at REAL, action TEXT, detail TEXT, undo TEXT
);
CREATE TABLE IF NOT EXISTS osc_lanes (
  track_id INTEGER PRIMARY KEY REFERENCES tracks(id),
  lanes TEXT NOT NULL                 -- JSON list of lanes, the format of docs/OSC.md section 1
);
CREATE TABLE IF NOT EXISTS sampler_kits (
  id TEXT PRIMARY KEY,                -- k + hex, also the kit's file name on the card
  kit TEXT NOT NULL,                  -- JSON: lanes, samples (by SHA-1), patterns (src/sampler.rs Kit)
  created REAL                        -- keeps kits in the order they were made
);
CREATE INDEX IF NOT EXISTS cues_track ON cues(track_id);
CREATE INDEX IF NOT EXISTS pt_playlist ON playlist_tracks(playlist_id, position);
";

pub type Row = Map<String, Value>;

static CONN: OnceLock<Mutex<Connection>> = OnceLock::new();

/// The one shared connection. Holding the guard is the transaction lock.
pub fn conn() -> MutexGuard<'static, Connection> {
    CONN.get_or_init(|| {
        config::ensure_dirs().expect("can't create the data folder");
        let c = Connection::open(config::db_path()).expect("can't open the library database");
        // Exclusive locking before WAL: SQLite then keeps the WAL index in ordinary memory
        // instead of shared memory, which network and redirected folders can't map
        // ("disk I/O error"). The app has one connection, and this also stops a second copy
        // of the app from using the same library at the same time.
        c.pragma_update(None, "locking_mode", "EXCLUSIVE").expect("can't open the library database");
        c.pragma_update(None, "journal_mode", "WAL").expect("can't open the library database");
        c.execute_batch(SCHEMA).unwrap();
        // Columns added after the first schema (older libraries get them here, empty).
        // grid_offset_ms / downbeat_shift: the user's beat grid nudge on top of the analysis grid.
        // key_shift: semitones the deck shifts the track's key by when it plays it (the file is not changed).
        // mood / mood_manual / mood_conf / mood_features / mood_emb (the embedding, f32 little endian): see mood.rs.
        // lufs: integrated loudness; lead_s / tail_s: seconds of near silence at the start / end (analysis::quiet_edges).
        // edited: JSON list of the analysed values you changed by hand ("bpm", "key", "energy"): a re-analysis keeps them.
        for (col, decl) in [("grid_offset_ms", "REAL DEFAULT 0"), ("downbeat_shift", "INTEGER DEFAULT 0"), ("key_shift", "INTEGER DEFAULT 0"),
                            ("mood", "TEXT"), ("mood_manual", "INTEGER DEFAULT 0"), ("mood_conf", "REAL"), ("mood_features", "TEXT"),
                            ("mood_emb", "BLOB"),
                            ("edited", "TEXT"), ("lufs", "REAL"), ("lead_s", "REAL"), ("tail_s", "REAL"),
                            // mix_in_ms / mix_out_ms: where the DJ mixes this track in and out; NULL = the analysed points.
                            ("mix_in_ms", "REAL"), ("mix_out_ms", "REAL"),
                            // intent: how the DJ will use the track (mix | vocal | remix | section | backup), which decides what
                            // is prepared for it; grid_ok_at: when the DJ confirmed the beat grid by ear.
                            ("intent", "TEXT DEFAULT 'mix'"), ("grid_ok_at", "REAL"),
                            // stems_range: JSON [start_ms, end_ms] when the stems file covers only that range (silence outside).
                            ("stems_range", "TEXT"),
                            // stem_quality: JSON from quality::assess (grade good|usable|poor, measures, notes) for the stems file.
                            ("stem_quality", "TEXT"),
                            // clip_pct: share of samples at full scale (%), from the analysis / levels pass.
                            ("clip_pct", "REAL"),
                            // first_vocal_ms: where the singing starts (vocal map, needs stems); NULL = unknown or none.
                            ("first_vocal_ms", "REAL"),
                            // beats_per_bar: the time signature's beats (3 or 4 from the analysis, or the DJ's choice, 2-12).
                            ("beats_per_bar", "INTEGER"),
                            // practice: JSON of what the DJ set in the practice panel (tempo, transpose, click, stem mixer); NULL = defaults.
                            ("practice", "TEXT"),
                            // grid_source: "pulse" | "clubcraft"; grid_disagreement: JSON {pulse_bpm, clubcraft_bpm, ratio} when
                            // the two trackers disagreed on the tempo; tempo_doubt / bar_doubt: Pulse's chance (0-1) that its
                            // tempo / bar line is wrong (pulse.rs). All from the analysis.
                            ("grid_source", "TEXT"), ("grid_disagreement", "TEXT"), ("tempo_doubt", "REAL"), ("bar_doubt", "REAL"),
                            // stems_model: the model that made the stems file (htdemucs, BS-RoFormer SW, NEEDLE001); NULL = before this.
                            ("stems_model", "TEXT"),
                            // locked: 1 = the DJ has checked this track; its grid, cues and mix points refuse changes
                            // (LOCKED_FIELDS, library::set_cues, grid::apply) until it is unlocked.
                            ("locked", "INTEGER")] {
            let has: bool = c.prepare("SELECT 1 FROM pragma_table_info('tracks') WHERE name=?").unwrap()
                .exists([col]).unwrap();
            if !has {
                c.execute_batch(&format!("ALTER TABLE tracks ADD COLUMN {col} {decl}")).unwrap();
            }
        }
        // cues.source: the program an imported cue came from ("rekordbox", "serato"; import.rs); NULL = made in DKPRP.
        let has_source: bool = c.prepare("SELECT 1 FROM pragma_table_info('cues') WHERE name='source'").unwrap().exists([]).unwrap();
        if !has_source {
            c.execute_batch("ALTER TABLE cues ADD COLUMN source TEXT").unwrap();
        }
        // Smart playlists: a rule (JSON, see library::smart_track_ids) fills the playlist from the library.
        let has_rule: bool = c.prepare("SELECT 1 FROM pragma_table_info('playlists') WHERE name='rule'").unwrap().exists([]).unwrap();
        if !has_rule {
            c.execute_batch("ALTER TABLE playlists ADD COLUMN rule TEXT").unwrap();
        }
        // Stems from the Python app were separate MP3s; the new format is one 8-channel WAV.
        // MP3 encoder delay makes the old files drift from the track, so they must be remade.
        let mut st = c.prepare("SELECT id FROM tracks WHERE stems='done'").unwrap();
        let ids: Vec<i64> = st.query_map([], |r| r.get(0)).unwrap().flatten().collect();
        drop(st);
        for id in ids {
            if !crate::stems::has_stems(id) {
                c.execute("UPDATE tracks SET stems='none' WHERE id=?", [id]).unwrap();
            }
        }
        c.execute("UPDATE tracks SET stems='none' WHERE stems IN ('queued','running')", []).unwrap();
        // A "0" comment came from the tag, not the user (see library::read_tags).
        c.execute("UPDATE tracks SET comment=NULL WHERE trim(comment)='0'", []).unwrap();
        Mutex::new(c)
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

/// Run a block of writes as one transaction.
pub fn tx<T>(f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
    let mut c = conn();
    let t = c.transaction()?;
    let out = f(&t)?;
    t.commit()?;
    Ok(out)
}

pub fn json_to_sql(v: &Value) -> Sql {
    match v {
        Value::Null => Sql::Null,
        Value::Bool(b) => Sql::Integer(*b as i64),
        Value::Number(n) => n.as_i64().map(Sql::Integer).unwrap_or_else(|| Sql::Real(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => Sql::Text(s.clone()),
        other => Sql::Text(other.to_string()),
    }
}

pub fn query_on(c: &Connection, sql: &str, args: &[Value]) -> Result<Vec<Row>> {
    let mut st = c.prepare(sql)?;
    let names: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
    let mut rows = st.query(params_from_iter(args.iter().map(json_to_sql)))?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let mut m = Map::new();
        for (i, n) in names.iter().enumerate() {
            let v = match r.get_ref(i)? {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(x) => json!(x),
                ValueRef::Real(x) => json!(x),
                ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
                ValueRef::Blob(_) => Value::Null,
            };
            m.insert(n.clone(), v);
        }
        out.push(m);
    }
    Ok(out)
}

pub fn query(sql: &str, args: &[Value]) -> Result<Vec<Row>> {
    query_on(&conn(), sql, args)
}

pub fn one(sql: &str, args: &[Value]) -> Result<Option<Row>> {
    Ok(query(sql, args)?.into_iter().next())
}

pub fn track(id: i64) -> Result<Option<Row>> {
    one("SELECT * FROM tracks WHERE id=?", &[json!(id)])
}

pub fn log(c: &Connection, action: &str, detail: Value, undo: Option<Value>) -> Result<i64> {
    c.execute("INSERT INTO history(at, action, detail, undo) VALUES (?,?,?,?)",
              params![now(), action, detail.to_string(), undo.map(|u| u.to_string())])?;
    Ok(c.last_insert_rowid())
}

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
}

/// "?,?,?" for an IN (...) list.
pub fn marks(n: usize) -> String {
    vec!["?"; n].join(",")
}

const TRACK_EDITABLE: &[&str] = &["title", "artist", "album", "genre", "comment", "year", "rating", "color", "bpm", "musical_key",
                                    "grid_offset_ms", "downbeat_shift", "key_shift", "mood", "mood_manual", "camelot", "energy", "edited",
                                    "mix_in_ms", "mix_out_ms", "intent", "grid_ok_at", "beats_per_bar", "practice", "locked"];
/// What a locked track refuses to change: the prepared data the deck plays from. Tags, rating, mood and intent stay
/// editable (they change how the track is found, not how it plays).
const LOCKED_FIELDS: &[&str] = &["bpm", "musical_key", "camelot", "grid_offset_ms", "downbeat_shift", "key_shift", "mix_in_ms",
                                 "mix_out_ms", "grid_ok_at", "beats_per_bar"];
pub const LOCKED_MESSAGE: &str = "This track is locked. Unlock it to change its grid, cues or mix points.";

/// Whether the DJ locked this track (see LOCKED_FIELDS).
pub fn is_locked(track_id: i64) -> bool {
    one("SELECT locked FROM tracks WHERE id=?", &[json!(track_id)]).ok().flatten().is_some_and(|r| r["locked"] == json!(1))
}
pub const INTENTS: &[&str] = &["mix", "vocal", "remix", "section", "backup"];

/// The deck's key shift range, semitones either way (deck-stretch DS_MAX_SHIFT).
pub const MAX_KEY_SHIFT: i64 = 12;

/// The editable fields of an edit, checked (key shift in range, a known intent); unknown fields are dropped.
fn checked_fields(fields: &Row) -> Result<Vec<(String, Value)>> {
    let mut fields = fields.clone();
    if let Some(v) = fields.get("key_shift") {
        // A whole number of semitones within the deck's range, or the edit is refused.
        let n = v.as_i64().filter(|n| n.abs() <= MAX_KEY_SHIFT)
            .ok_or_else(|| anyhow::anyhow!("Key shift is a whole number of semitones between -{MAX_KEY_SHIFT} and +{MAX_KEY_SHIFT}"))?;
        fields.insert("key_shift".into(), json!(n));
    }
    if let Some(v) = fields.get("intent") {
        if !v.as_str().is_some_and(|s| INTENTS.contains(&s)) {
            return Err(anyhow::anyhow!("Intent is one of {}", INTENTS.join(", ")));
        }
    }
    if let Some(v) = fields.get("rating") {
        if !v.is_null() && !v.as_i64().is_some_and(|n| (0..=5).contains(&n)) {
            return Err(anyhow::anyhow!("Rating is 0 to 5 stars"));
        }
    }
    Ok(fields.into_iter().filter(|(k, _)| TRACK_EDITABLE.contains(&k.as_str())).collect())
}

/// Writes checked fields to one track; returns the old values.
fn write_fields(c: &Connection, id: i64, fields: &[(String, Value)]) -> Result<Map<String, Value>> {
    let before = query_on(c, "SELECT * FROM tracks WHERE id=?", &[json!(id)])?.pop().unwrap_or_default();
    // A locked track keeps its prepared data; the edit that locks or unlocks it is always let through.
    if before.get("locked") == Some(&json!(1)) && !fields.iter().any(|(k, _)| k == "locked") && fields.iter().any(|(k, _)| LOCKED_FIELDS.contains(&k.as_str())) {
        return Err(anyhow::anyhow!(LOCKED_MESSAGE));
    }
    // Column names come from TRACK_EDITABLE only, so formatting them in is safe.
    let sets = fields.iter().map(|(k, _)| format!("{k}=?")).collect::<Vec<_>>().join(", ");
    let mut args: Vec<Value> = fields.iter().map(|(_, v)| v.clone()).collect();
    args.push(json!(id));
    c.execute(&format!("UPDATE tracks SET {sets} WHERE id=?"), params_from_iter(args.iter().map(json_to_sql)))?;
    Ok(fields.iter().map(|(k, _)| (k.clone(), before.get(k).cloned().unwrap_or(Value::Null))).collect())
}

pub fn update_track(id: i64, fields: &Row) -> Result<()> {
    let fields = checked_fields(fields)?;
    if fields.is_empty() {
        return Ok(());
    }
    tx(|c| {
        let old = write_fields(c, id, &fields)?;
        let mut detail = Map::new();
        detail.insert("id".into(), json!(id));
        for (k, v) in &fields {
            detail.insert(k.clone(), v.clone());
        }
        log(c, "edit_track", Value::Object(detail), Some(json!({"kind": "track_fields", "id": id, "fields": old})))
    })?;
    Ok(())
}

/// Edits several tracks at once (each with its own fields, e.g. after analysis::apply_user_edits) as one
/// change with one undo. Returns the history id, or None when nothing was editable.
pub fn update_tracks(items: &[(i64, Row)]) -> Result<Option<i64>> {
    let mut checked = vec![];
    for (id, f) in items {
        let f = checked_fields(f)?;
        if !f.is_empty() {
            checked.push((*id, f));
        }
    }
    if checked.is_empty() {
        return Ok(None);
    }
    let names: Vec<String> = {
        let mut n: Vec<String> = checked.iter().flat_map(|(_, f)| f.iter().map(|(k, _)| k.clone())).collect();
        n.sort();
        n.dedup();
        n
    };
    tx(|c| {
        let mut undo = vec![];
        for (id, f) in &checked {
            undo.push(json!({"id": id, "fields": write_fields(c, *id, f)?}));
        }
        log(c, "edit_tracks", json!({"count": checked.len(), "fields": names}), Some(json!({"kind": "tracks_fields", "items": undo})))
    }).map(Some)
}

fn restore_fields(c: &Connection, id: &Value, fields: &Value) -> Result<()> {
    let f = fields.as_object().cloned().unwrap_or_default();
    let f: Vec<_> = f.iter().filter(|(k, _)| TRACK_EDITABLE.contains(&k.as_str())).collect();
    if !f.is_empty() {
        let sets = f.iter().map(|(k, _)| format!("{k}=?")).collect::<Vec<_>>().join(", ");
        let mut args: Vec<Sql> = f.iter().map(|(_, v)| json_to_sql(v)).collect();
        args.push(json_to_sql(id));
        c.execute(&format!("UPDATE tracks SET {sets} WHERE id=?"), params_from_iter(args))?;
    }
    Ok(())
}

/// Reverse one logged change. The reversal is itself logged.
pub fn undo(history_id: i64) -> Result<bool> {
    let Some(row) = one("SELECT * FROM history WHERE id=?", &[json!(history_id)])? else { return Ok(false) };
    let Some(u) = row["undo"].as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()) else { return Ok(false) };
    tx(|c| {
        match u["kind"].as_str().unwrap_or("") {
            "track_fields" => restore_fields(c, &u["id"], &u["fields"])?,
            "tracks_fields" => {
                for it in u["items"].as_array().cloned().unwrap_or_default() {
                    restore_fields(c, &it["id"], &it["fields"])?;
                }
            }
            "import_restore" => crate::import::undo_on(c, &u)?,
            "grid_undo" => { crate::grid::undo_on(c, u["track_id"].as_i64().unwrap_or(0))?; }
            "undelete" => {
                let ids = u["ids"].as_array().cloned().unwrap_or_default();
                c.execute(&format!("UPDATE tracks SET deleted=0 WHERE id IN ({})", marks(ids.len())),
                          params_from_iter(ids.iter().map(json_to_sql)))?;
            }
            "playlist_restore" => {
                let pid = u["playlist_id"].as_i64().unwrap_or(0);
                c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pid])?;
                for (i, t) in u["tracks"].as_array().cloned().unwrap_or_default().iter().enumerate() {
                    c.execute("INSERT INTO playlist_tracks VALUES (?,?,?)", params![pid, t.as_i64(), i as i64])?;
                }
            }
            "cues_restore" => {
                let tid = u["track_id"].as_i64().unwrap_or(0);
                c.execute("DELETE FROM cues WHERE track_id=?", [tid])?;
                for q in u["cues"].as_array().cloned().unwrap_or_default() {
                    c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,?,?,?,?)",
                              params![tid, q["slot"].as_i64(), q["start_ms"].as_i64(), q["end_ms"].as_i64(),
                                      q["label"].as_str(), q["auto"].as_i64().unwrap_or(0), q["source"].as_str()])?;
                }
            }
            "osc_lanes_restore" => {
                // The lanes as they were before the change (an empty list: the track had none).
                let tid = u["track_id"].as_i64().unwrap_or(0);
                c.execute("DELETE FROM osc_lanes WHERE track_id=?", [tid])?;
                if u["lanes"].as_array().is_some_and(|l| !l.is_empty()) {
                    c.execute("INSERT INTO osc_lanes(track_id, lanes) VALUES (?,?)", params![tid, u["lanes"].to_string()])?;
                }
                crate::osc::touch();             // a playing preview picks up the restored lanes
            }
            "sampler_kit_restore" => crate::sampler::restore_on(c, &u)?,
            _ => {}
        }
        c.execute("UPDATE history SET undo=NULL WHERE id=?", [history_id])?;
        log(c, "undo", json!({"history_id": history_id, "action": row["action"]}), None)?;
        Ok(true)
    })
}
