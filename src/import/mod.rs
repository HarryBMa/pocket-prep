//! Import cue points, loops and playlists from rekordbox and Serato (task 1.8).
//!
//! 1. `read` a library (rekordbox.rs: the collection XML; serato.rs: a `_Serato_` folder) into `Library`.
//! 2. `plan` matches its tracks to DKPRP's library and says what would change, without writing anything.
//! 3. `apply` writes it as one undoable change (history kind `import_restore`).
//!
//! Rules
//! - A track is matched by its path, then by file name and size (a library that moved or came from another
//!   computer), then in the folders the DJ points at. Tracks that can't be found are listed, not guessed.
//! - Cues the DJ set in DKPRP are never replaced (merge, the default): an imported hot cue only takes an empty
//!   slot or one held by an automatic cue; a slot the DJ already used is reported as a conflict. Memory cues
//!   and loops are added unless the same one is there. "Replace" swaps a track's cues for the imported ones
//!   (only tracks the import has cues for; one undo).
//! - Imported cues carry their source (`cues.source` = "rekordbox" / "serato"; contract 0.2 `source:
//!   "imported"`). Importing again replaces the cues that came from the same source and leaves the rest; a cue
//!   the DJ edits in DKPRP stops being imported (library::set_cues).
//! - Playlists go into a folder "From rekordbox" / "From Serato"; importing again refreshes the playlists of
//!   the same name there.
//! - Cues go into the stick through the normal export (ANLZ hot / memory cues, loops as loops), so CDJs and
//!   DECK001 read them as they read any DKPRP cue.

pub mod rekordbox;
pub mod serato;
#[cfg(test)]
pub mod synthetic_test;

use anyhow::{anyhow, Result};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::db::{self, Row};
use crate::library;

/// A cue as DKPRP stores it: slot 1-8 = hot cue A-H, 0 = memory cue; `end_ms` set for a loop.
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub slot: i64,
    pub start_ms: i64,
    pub end_ms: Option<i64>,
    pub label: Option<String>,
}

/// A track in the other program's library.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Track {
    pub path: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub size: Option<u64>,
    pub duration_s: Option<f64>,
    pub cues: Vec<Cue>,
}

/// The playlist tree; playlist entries are indexes into `Library::tracks`.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Folder { name: String, children: Vec<Node> },
    Playlist { name: String, tracks: Vec<usize> },
}

#[derive(Debug, Default)]
pub struct Library {
    pub source: &'static str,
    pub tracks: Vec<Track>,
    pub playlists: Vec<Node>,
    /// Things skipped while reading, for the report.
    pub notes: Vec<String>,
}

impl Library {
    fn label(&self) -> &'static str {
        if self.source == "serato" { "Serato" } else { "rekordbox" }
    }
    fn in_playlists(&self) -> HashSet<usize> {
        fn walk(n: &[Node], out: &mut HashSet<usize>) {
            for x in n {
                match x {
                    Node::Folder { children, .. } => walk(children, out),
                    Node::Playlist { tracks, .. } => out.extend(tracks),
                }
            }
        }
        let mut s = HashSet::new();
        walk(&self.playlists, &mut s);
        s
    }
}

/// Which tracks that DKPRP doesn't have yet get added to the library.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Add {
    None,
    InPlaylists,
    All,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub add: Add,
    pub cues: bool,
    pub replace_cues: bool,
    pub playlists: bool,
    /// Folders to look in for tracks that aren't where the other program says.
    pub search: Vec<PathBuf>,
}

impl Options {
    pub fn from_json(v: &Value) -> Options {
        Options {
            add: match v["add"].as_str().unwrap_or("playlists") {
                "none" => Add::None,
                "all" => Add::All,
                _ => Add::InPlaylists,
            },
            cues: v["cues"].as_bool().unwrap_or(true),
            replace_cues: v["cue_mode"].as_str() == Some("replace"),
            playlists: v["playlists"].as_bool().unwrap_or(true),
            search: v["search"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(PathBuf::from).collect()).unwrap_or_default(),
        }
    }
}

/// Reads `kind` ("rekordbox": the XML file, "serato": the `_Serato_` folder).
pub fn read(kind: &str, path: &Path, progress: &dyn Fn(f64, &str)) -> Result<Library> {
    match kind {
        "rekordbox" => rekordbox::read(path),
        "serato" => serato::read(path, progress),
        _ => Err(anyhow!("Unknown library type {kind:?} (rekordbox or serato)")),
    }
}

/// Where the other program's libraries usually are on this computer.
pub fn find_libraries() -> Value {
    json!({"serato": serato::find_libraries()})
}

// ── Matching tracks ──────────────────────────────────────────────────────────

/// Lower case, composed accents: a Mac writes "ä" as "a" + combining dots in paths, Windows as one character.
fn fold(s: &str) -> String {
    icu_normalizer::ComposingNormalizerBorrowed::new_nfc().normalize(s).to_lowercase()
}

fn path_key(p: &str) -> String {
    fold(&p.strip_prefix(r"\\?\").unwrap_or(p).replace('\\', "/"))
}

fn file_name(p: &str) -> String {
    fold(p.rsplit(['/', '\\']).next().unwrap_or(p))
}

#[derive(Debug, Clone, PartialEq)]
enum Found {
    /// Already in DKPRP's library; how it was matched.
    Library(i64, &'static str),
    /// On disk but not in the library.
    File(String),
    Missing,
}

struct Matcher {
    by_path: HashMap<String, i64>,
    by_name_size: HashMap<(String, u64), i64>,
    by_name: HashMap<String, Vec<i64>>,
    /// Files in the search folders, by lower-case name.
    search: HashMap<String, Vec<PathBuf>>,
}

impl Matcher {
    fn new(c: &Connection, search: &[PathBuf]) -> Result<Matcher> {
        let mut m = Matcher { by_path: HashMap::new(), by_name_size: HashMap::new(), by_name: HashMap::new(), search: HashMap::new() };
        for r in db::query_on(c, "SELECT id, path, file_size FROM tracks WHERE deleted=0", &[])? {
            let (id, path) = (r["id"].as_i64().unwrap_or(0), r["path"].as_str().unwrap_or(""));
            m.by_path.insert(path_key(path), id);
            if let Some(sz) = r["file_size"].as_u64() {
                m.by_name_size.entry((file_name(path), sz)).or_insert(id);
            }
            m.by_name.entry(file_name(path)).or_default().push(id);
        }
        fn walk(d: &Path, out: &mut HashMap<String, Vec<PathBuf>>, depth: usize) {
            let Ok(rd) = std::fs::read_dir(d) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if depth < 12 {
                        walk(&p, out, depth + 1);
                    }
                } else if library::is_audio(&p) {
                    out.entry(file_name(&p.to_string_lossy())).or_default().push(p);
                }
            }
        }
        for d in search {
            walk(d, &mut m.search, 0);
        }
        Ok(m)
    }

    fn find(&self, t: &Track) -> Found {
        if let Some(id) = self.by_path.get(&path_key(&t.path)) {
            return Found::Library(*id, "path");
        }
        let name = file_name(&t.path);
        if let Some(id) = t.size.and_then(|sz| self.by_name_size.get(&(name.clone(), sz))) {
            return Found::Library(*id, "name and size");
        }
        if Path::new(&t.path).is_file() {
            return Found::File(t.path.clone());
        }
        if let Some(cands) = self.search.get(&name) {
            let size_ok = |p: &PathBuf| t.size.is_none_or(|sz| std::fs::metadata(p).map(|m| m.len()) .ok() == Some(sz));
            let hits: Vec<&PathBuf> = cands.iter().filter(|p| size_ok(p)).collect();
            if hits.len() == 1 || (t.size.is_some() && !hits.is_empty()) {
                let p = hits[0].to_string_lossy().to_string();
                return match self.by_path.get(&path_key(&p)) {
                    Some(id) => Found::Library(*id, "search folder"),
                    None => Found::File(p),
                };
            }
        }
        // No size to go by (rare): a file name that only one library track has.
        if t.size.is_none() {
            if let Some([id]) = self.by_name.get(&name).map(Vec::as_slice) {
                return Found::Library(*id, "name");
            }
        }
        Found::Missing
    }
}

// ── Merging cues ─────────────────────────────────────────────────────────────

/// What merging one track's imported cues into its DKPRP cues gives.
#[derive(Debug, Default, PartialEq)]
pub struct Merge {
    /// The track's cues afterwards (rows as library::set_cues / the cues table take them).
    pub cues: Vec<Value>,
    pub added: usize,
    pub same: usize,
    /// Automatic cues that gave their slot to an imported one.
    pub replaced_auto: usize,
    /// DKPRP cues dropped in replace mode.
    pub removed: usize,
    /// Hot cue slots the DJ already uses for something else: (slot, imported ms, DKPRP ms).
    pub conflicts: Vec<(i64, i64, i64)>,
    pub past_end: usize,
}

impl Merge {
    pub fn changed(&self) -> bool {
        self.added > 0 || self.replaced_auto > 0 || self.removed > 0
    }
}

fn row_of(c: &Cue, source: &str) -> Value {
    json!({"slot": c.slot, "start_ms": c.start_ms, "end_ms": c.end_ms, "label": c.label, "auto": 0, "source": source})
}

pub fn merge(ours: &[Row], theirs: &[Cue], source: &str, replace: bool, duration_ms: Option<i64>) -> Merge {
    let mut m = Merge::default();
    let theirs: Vec<&Cue> = theirs.iter().filter(|c| {
        let ok = duration_ms.is_none_or(|d| c.start_ms < d);
        if !ok { m.past_end += 1; }
        ok
    }).collect();
    let near = |a: Option<i64>, b: Option<i64>| match (a, b) { (Some(a), Some(b)) => (a - b).abs() <= 1, (None, None) => true, _ => false };
    let ours_rows: Vec<Value> = ours.iter().map(|r| Value::Object(r.clone())).collect();
    if replace {
        if theirs.is_empty() {
            m.cues = ours_rows;
            return m;
        }
        m.removed = ours.len();
        m.cues = theirs.iter().map(|c| row_of(c, source)).collect();
        m.added = theirs.len();
        return m;
    }
    // Cues from an earlier import from the same program are replaced by this one (re-import updates them).
    let earlier: Vec<Value> = ours_rows.iter().filter(|r| r["source"].as_str() == Some(source)).cloned().collect();
    let mut out: Vec<Value> = ours_rows.into_iter().filter(|r| r["source"].as_str() != Some(source)).collect();
    let same_as = |r: &Value, c: &Cue| near(r["start_ms"].as_i64(), Some(c.start_ms)) && near(r["end_ms"].as_i64(), c.end_ms);
    for c in theirs {
        let was_there = earlier.iter().any(|r| r["slot"].as_i64() == Some(c.slot) && same_as(r, c));
        if c.slot > 0 {
            match out.iter().position(|r| r["slot"].as_i64() == Some(c.slot)) {
                None => {
                    out.push(row_of(c, source));
                    if was_there { m.same += 1 } else { m.added += 1 }
                }
                Some(i) if same_as(&out[i], c) => m.same += 1,
                Some(i) if out[i]["auto"].as_i64() == Some(1) => {
                    out[i] = row_of(c, source);
                    m.replaced_auto += 1;
                }
                Some(i) => m.conflicts.push((c.slot, c.start_ms, out[i]["start_ms"].as_i64().unwrap_or(0))),
            }
        } else if out.iter().any(|r| r["slot"].as_i64() == Some(0) && same_as(r, c)) {
            m.same += 1;
        } else {
            out.push(row_of(c, source));
            if was_there { m.same += 1 } else { m.added += 1 }
        }
    }
    // An earlier imported cue the program no longer has is gone from DKPRP too.
    let kept = |e: &Value| out.iter().any(|o| o["slot"] == e["slot"] && o["start_ms"] == e["start_ms"] && o["end_ms"] == e["end_ms"] && o["source"] == e["source"]);
    m.removed = earlier.iter().filter(|e| !kept(e)).count();
    m.cues = out;
    m
}

// ── Plan and apply ───────────────────────────────────────────────────────────

struct Resolved {
    found: Vec<Found>,
    /// Indexes of tracks to add to the library.
    to_add: Vec<usize>,
}

fn resolve(c: &Connection, lib: &Library, o: &Options) -> Result<Resolved> {
    let m = Matcher::new(c, &o.search)?;
    let found: Vec<Found> = lib.tracks.iter().map(|t| m.find(t)).collect();
    let wanted = match o.add {
        Add::None => HashSet::new(),
        Add::InPlaylists if o.playlists => lib.in_playlists(),
        Add::InPlaylists => HashSet::new(),
        Add::All => (0..lib.tracks.len()).collect(),
    };
    let mut to_add: Vec<usize> = found.iter().enumerate().filter(|(i, f)| matches!(f, Found::File(_)) && wanted.contains(i)).map(|(i, _)| i).collect();
    to_add.sort();
    Ok(Resolved { found, to_add })
}

fn track_label(t: &Track) -> String {
    match (&t.artist, &t.title) {
        (Some(a), Some(ti)) => format!("{a} - {ti}"),
        (_, Some(ti)) => ti.clone(),
        _ => t.path.rsplit(['/', '\\']).next().unwrap_or(&t.path).to_string(),
    }
}

/// Cue merges for the tracks that are (or will be) in the library: (library id, import index, merge).
fn merges(c: &Connection, lib: &Library, ids: &[(usize, i64)], o: &Options) -> Result<Vec<(i64, usize, Merge)>> {
    let mut out = vec![];
    if !o.cues {
        return Ok(out);
    }
    for (i, id) in ids {
        let t = &lib.tracks[*i];
        let ours = db::query_on(c, "SELECT slot, start_ms, end_ms, label, auto, source FROM cues WHERE track_id=? ORDER BY slot=0, slot, start_ms", &[json!(id)])?;
        if t.cues.is_empty() && !ours.iter().any(|r| r["source"].as_str() == Some(lib.source)) {
            continue;
        }
        let dur = db::query_on(c, "SELECT duration FROM tracks WHERE id=?", &[json!(id)])?.first()
            .and_then(|r| r["duration"].as_f64()).or(t.duration_s).filter(|d| *d > 0.0).map(|d| (d * 1000.0) as i64);
        out.push((*id, *i, merge(&ours, &t.cues, lib.source, o.replace_cues, dur)));
    }
    Ok(out)
}

fn count_playlists(n: &[Node]) -> (usize, usize) {
    n.iter().fold((0, 0), |(p, f), x| match x {
        Node::Folder { children, .. } => { let (a, b) = count_playlists(children); (p + a, f + b + 1) }
        Node::Playlist { .. } => (p + 1, f),
    })
}

/// What an import would do, without writing anything.
pub fn plan(lib: &Library, o: &Options) -> Result<Value> {
    let c = db::conn();
    let r = resolve(&c, lib, o)?;
    let in_lib: Vec<(usize, i64)> = r.found.iter().enumerate().filter_map(|(i, f)| match f { Found::Library(id, _) => Some((i, *id)), _ => None }).collect();
    let ms = merges(&c, lib, &in_lib, o)?;
    drop(c);
    // Tracks that will be added have no DKPRP cues yet: all their cues are new.
    let new_cues: usize = r.to_add.iter().map(|i| lib.tracks[*i].cues.len()).sum();
    let by_how = |how: &str| r.found.iter().filter(|f| matches!(f, Found::Library(_, h) if *h == how)).count();
    let missing: Vec<Value> = r.found.iter().enumerate().filter(|(_, f)| **f == Found::Missing)
        .map(|(i, _)| json!({"title": track_label(&lib.tracks[i]), "path": lib.tracks[i].path})).collect();
    let not_added = r.found.iter().enumerate().filter(|(i, f)| matches!(f, Found::File(_)) && !r.to_add.contains(i)).count();
    let conflicts: Vec<Value> = ms.iter().flat_map(|(id, i, m)| m.conflicts.iter().map(move |(slot, theirs, ours)| json!({
        "track_id": id, "title": track_label(&lib.tracks[*i]), "slot": slot, "theirs_ms": theirs, "ours_ms": ours}))).collect();
    let (pl, folders) = count_playlists(&lib.playlists);
    Ok(json!({
        "source": lib.source, "label": lib.label(),
        "tracks": lib.tracks.len(),
        "in_library": in_lib.len(),
        "matched_by": {"path": by_how("path"), "name_and_size": by_how("name and size"), "search_folder": by_how("search folder"), "name": by_how("name")},
        "to_add": r.to_add.len(),
        "not_added": not_added,
        "missing": missing.len(),
        "missing_list": missing.iter().take(200).collect::<Vec<_>>(),
        "cues": {
            "in_import": lib.tracks.iter().map(|t| t.cues.len()).sum::<usize>(),
            "tracks_changed": ms.iter().filter(|(_, _, m)| m.changed()).count() + r.to_add.iter().filter(|i| !lib.tracks[**i].cues.is_empty()).count(),
            "added": ms.iter().map(|(_, _, m)| m.added).sum::<usize>() + new_cues,
            "same": ms.iter().map(|(_, _, m)| m.same).sum::<usize>(),
            "replaced_auto": ms.iter().map(|(_, _, m)| m.replaced_auto).sum::<usize>(),
            "removed": ms.iter().map(|(_, _, m)| m.removed).sum::<usize>(),
            "past_end": ms.iter().map(|(_, _, m)| m.past_end).sum::<usize>(),
            "conflicts": conflicts.len(),
            "conflict_list": conflicts.iter().take(200).collect::<Vec<_>>(),
        },
        "playlists": if o.playlists { pl } else { 0 }, "folders": if o.playlists { folders } else { 0 },
        "into_folder": format!("From {}", lib.label()),
        "notes": lib.notes,
    }))
}

/// Writes the import. Returns the summary (as `plan`) plus `undo` (history id) and `added_ids`.
pub fn apply(lib: &Library, o: &Options, progress: &dyn Fn(f64, &str)) -> Result<Value> {
    let summary = plan(lib, o)?;
    // 1. New tracks (reads their tags and artwork; outside the main transaction, as library::import_paths does).
    let r = { let c = db::conn(); resolve(&c, lib, o)? };
    let paths: Vec<String> = r.to_add.iter().filter_map(|i| match &r.found[*i] { Found::File(p) => Some(p.clone()), _ => None }).collect();
    progress(0.85, &format!("Adding {} tracks", paths.len()));
    // A track the DJ removed earlier (or an undone import hid) comes back rather than being added anew:
    // undo has to hide those again too.
    let ids_where = |deleted: i64| -> Result<HashSet<i64>> {
        Ok(db::query("SELECT id FROM tracks WHERE deleted=?", &[json!(deleted)])?.iter().filter_map(|r| r["id"].as_i64()).collect())
    };
    let hidden = ids_where(1)?;
    let mut added_ids = if paths.is_empty() { vec![] } else { library::import_paths(&paths)? };
    if !paths.is_empty() && !hidden.is_empty() {
        let shown = ids_where(0)?;
        let mut back: Vec<i64> = hidden.intersection(&shown).copied().collect();
        back.sort();
        added_ids.extend(back);
    }
    progress(0.95, "Writing cues and playlists");
    // 2. Everything else as one change.
    let source = lib.source;
    let hid = db::tx(|c| {
        let r = resolve(c, lib, o)?;
        let ids: Vec<(usize, i64)> = r.found.iter().enumerate().filter_map(|(i, f)| match f { Found::Library(id, _) => Some((i, *id)), _ => None }).collect();
        let id_of: HashMap<usize, i64> = ids.iter().copied().collect();
        let mut undo_cues = vec![];
        for (id, _, m) in merges(c, lib, &ids, o)? {
            if !m.changed() {
                continue;
            }
            let before = db::query_on(c, "SELECT slot, start_ms, end_ms, label, auto, source FROM cues WHERE track_id=?", &[json!(id)])?;
            c.execute("DELETE FROM cues WHERE track_id=?", [id])?;
            for q in &m.cues {
                c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,?,?,?,?)",
                          params![id, q["slot"].as_i64(), q["start_ms"].as_i64(), q["end_ms"].as_i64(), q["label"].as_str(),
                                  q["auto"].as_i64().unwrap_or(0), q["source"].as_str()])?;
            }
            undo_cues.push(json!({"track_id": id, "cues": before}));
        }
        let (mut created, mut restored) = (vec![], vec![]);
        if o.playlists && !lib.playlists.is_empty() {
            let root = folder(c, 0, &format!("From {}", lib.label()), &mut created)?;
            write_nodes(c, root, &lib.playlists, &id_of, &mut created, &mut restored)?;
        }
        let detail = json!({"source": source, "tracks_added": added_ids.len(), "tracks_with_cues": undo_cues.len(), "playlists_created": created.len()});
        db::log(c, "import_library", detail, Some(json!({"kind": "import_restore", "cues": undo_cues, "created": created,
                                                          "playlists": restored, "tracks": added_ids})))
    })?;
    let mut out = summary;
    out["undo"] = json!(hid);
    out["added_ids"] = json!(added_ids);
    Ok(out)
}

fn folder(c: &Connection, parent: i64, name: &str, created: &mut Vec<i64>) -> Result<i64> {
    if let Some(r) = db::query_on(c, "SELECT id FROM playlists WHERE parent_id=? AND name=? AND is_folder=1", &[json!(parent), json!(name)])?.first() {
        return Ok(r["id"].as_i64().unwrap_or(0));
    }
    let sort: i64 = c.query_row("SELECT COALESCE(MAX(sort),0)+1 FROM playlists WHERE parent_id=?", [parent], |r| r.get(0))?;
    c.execute("INSERT INTO playlists(name, parent_id, is_folder, sort) VALUES (?,?,1,?)", params![name, parent, sort])?;
    created.push(c.last_insert_rowid());
    Ok(c.last_insert_rowid())
}

fn write_nodes(c: &Connection, parent: i64, nodes: &[Node], id_of: &HashMap<usize, i64>, created: &mut Vec<i64>, restored: &mut Vec<Value>) -> Result<()> {
    for n in nodes {
        match n {
            Node::Folder { name, children } => {
                let f = folder(c, parent, name, created)?;
                write_nodes(c, f, children, id_of, created, restored)?;
            }
            Node::Playlist { name, tracks } => {
                let mut seen = HashSet::new();
                let ids: Vec<i64> = tracks.iter().filter_map(|i| id_of.get(i)).copied().filter(|id| seen.insert(*id)).collect();
                let existing = db::query_on(c, "SELECT id, rule FROM playlists WHERE parent_id=? AND name=? AND is_folder=0", &[json!(parent), json!(name)])?;
                let pid = match existing.iter().find(|r| r["rule"].is_null()) {
                    Some(r) => {
                        let pid = r["id"].as_i64().unwrap_or(0);
                        let before: Vec<i64> = db::query_on(c, "SELECT track_id FROM playlist_tracks WHERE playlist_id=? ORDER BY position", &[json!(pid)])?
                            .iter().filter_map(|r| r["track_id"].as_i64()).collect();
                        restored.push(json!({"playlist_id": pid, "tracks": before}));
                        pid
                    }
                    None => {
                        let sort: i64 = c.query_row("SELECT COALESCE(MAX(sort),0)+1 FROM playlists WHERE parent_id=?", [parent], |r| r.get(0))?;
                        c.execute("INSERT INTO playlists(name, parent_id, is_folder, sort) VALUES (?,?,0,?)", params![name, parent, sort])?;
                        created.push(c.last_insert_rowid());
                        c.last_insert_rowid()
                    }
                };
                c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pid])?;
                for (pos, t) in ids.iter().enumerate() {
                    c.execute("INSERT INTO playlist_tracks VALUES (?,?,?)", params![pid, t, pos as i64])?;
                }
            }
        }
    }
    Ok(())
}

/// Undo of `apply` (db::undo, kind `import_restore`): cues back as they were, new playlists gone, refreshed
/// playlists back to their old tracks, added tracks hidden again (their files are untouched, as always).
pub fn undo_on(c: &Connection, u: &Value) -> Result<()> {
    for t in u["cues"].as_array().into_iter().flatten() {
        let tid = t["track_id"].as_i64().unwrap_or(0);
        c.execute("DELETE FROM cues WHERE track_id=?", [tid])?;
        for q in t["cues"].as_array().into_iter().flatten() {
            c.execute("INSERT INTO cues(track_id, slot, start_ms, end_ms, label, auto, source) VALUES (?,?,?,?,?,?,?)",
                      params![tid, q["slot"].as_i64(), q["start_ms"].as_i64(), q["end_ms"].as_i64(), q["label"].as_str(),
                              q["auto"].as_i64().unwrap_or(0), q["source"].as_str()])?;
        }
    }
    for p in u["playlists"].as_array().into_iter().flatten() {
        let pid = p["playlist_id"].as_i64().unwrap_or(0);
        c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [pid])?;
        for (i, t) in p["tracks"].as_array().into_iter().flatten().enumerate() {
            c.execute("INSERT INTO playlist_tracks VALUES (?,?,?)", params![pid, t.as_i64(), i as i64])?;
        }
    }
    for id in u["created"].as_array().into_iter().flatten().filter_map(Value::as_i64) {
        c.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", [id])?;
        c.execute("DELETE FROM playlists WHERE id=?", [id])?;
    }
    for id in u["tracks"].as_array().into_iter().flatten().filter_map(Value::as_i64) {
        c.execute("UPDATE tracks SET deleted=1 WHERE id=?", [id])?;
    }
    Ok(())
}

#[cfg(test)]
fn cue(slot: i64, ms: i64, end: Option<i64>) -> Cue {
    Cue { slot, start_ms: ms, end_ms: end, label: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(v: Value) -> Row {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn merge_never_touches_the_djs_own_cues() {
        let ours = [
            row(json!({"slot": 1, "start_ms": 1000, "end_ms": null, "label": "Mine", "auto": 0, "source": null})),
            row(json!({"slot": 2, "start_ms": 5000, "end_ms": null, "label": "Drop", "auto": 1, "source": null})),
            row(json!({"slot": 0, "start_ms": 8000, "end_ms": null, "label": null, "auto": 0, "source": null})),
        ];
        let theirs = [cue(1, 1500, None), cue(2, 6000, None), cue(3, 9000, None), cue(0, 8001, None), cue(0, 12000, Some(14000)), cue(4, 999_999, None)];
        let m = merge(&ours, &theirs, "serato", false, Some(300_000));
        assert_eq!(m.conflicts, [(1, 1500, 1000)]);          // the DJ's hot cue A stays
        assert_eq!((m.added, m.same, m.replaced_auto, m.past_end), (2, 1, 1, 1));
        let slots: Vec<(i64, i64, Option<&str>)> = m.cues.iter().map(|r| (r["slot"].as_i64().unwrap(), r["start_ms"].as_i64().unwrap(), r["source"].as_str())).collect();
        assert_eq!(slots, [(1, 1000, None), (2, 6000, Some("serato")), (0, 8000, None), (3, 9000, Some("serato")), (0, 12000, Some("serato"))]);
        assert!(m.changed());
        // Nothing new: no change.
        let m2 = merge(&m.cues.iter().map(|v| row(v.clone())).collect::<Vec<_>>(), &theirs, "serato", false, Some(300_000));
        assert!(!m2.changed(), "{m2:?}");
        assert_eq!(m2.cues.len(), m.cues.len());
    }

    #[test]
    fn reimport_updates_its_own_cues_and_replace_mode_swaps_them() {
        let ours = [
            row(json!({"slot": 1, "start_ms": 1000, "end_ms": null, "label": null, "auto": 0, "source": "rekordbox"})),
            row(json!({"slot": 0, "start_ms": 3000, "end_ms": null, "label": null, "auto": 0, "source": "rekordbox"})),
            row(json!({"slot": 2, "start_ms": 2000, "end_ms": null, "label": "Mine", "auto": 0, "source": null})),
        ];
        // rekordbox moved hot cue A and dropped the memory cue.
        let m = merge(&ours, &[cue(1, 1200, None)], "rekordbox", false, None);
        let got: Vec<(i64, i64)> = m.cues.iter().map(|r| (r["slot"].as_i64().unwrap(), r["start_ms"].as_i64().unwrap())).collect();
        assert_eq!(got, [(2, 2000), (1, 1200)]);
        assert_eq!((m.added, m.removed), (1, 2));
        // Another program's import leaves rekordbox's cues alone.
        let m = merge(&ours, &[cue(3, 4000, None)], "serato", false, None);
        assert_eq!(m.cues.len(), 4);
        // Replace: only the imported cues remain.
        let m = merge(&ours, &[cue(5, 100, None)], "serato", true, None);
        assert_eq!((m.cues.len(), m.removed), (1, 3));
        let m = merge(&ours, &[], "serato", true, None);
        assert_eq!(m.cues.len(), 3, "replace with nothing imported keeps the track's cues");
    }

    #[test]
    fn options_default_to_the_safe_choices() {
        let o = Options::from_json(&json!({}));
        assert_eq!((o.add, o.cues, o.replace_cues, o.playlists), (Add::InPlaylists, true, false, true));
        assert!(Options::from_json(&json!({"cue_mode": "replace"})).replace_cues);
    }
}

/// End-to-end on the real library database (called from usb.rs's database test: the database location is
/// process-wide, so every test that uses it runs inside that one test). Imports the real rekordbox XML and
/// Serato folder against copies of their audio, checks matching, cue merging, playlists and undo, then
/// exports and reads the stick back with rekordcrate.
#[cfg(test)]
pub fn library_test(tmp: &Path) {
    use crate::export::usb;
    // The grid fixes (grid.rs) need the library database too: they run here, on a track of their own.
    crate::grid::library_test(tmp);
    crate::suggest::library_test(tmp);
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/import");
    // Audio files where the two libraries say they are (generated; names and folders as in the libraries).
    let music = tmp.join("import_music");
    let wav = |p: &Path, secs: f64| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let y = crate::testaudio::music(44100, secs, 124.0, 0.1, crate::testaudio::A_MINOR);
        std::fs::write(p, crate::testaudio::wav(44100, &y)).unwrap();
    };
    // rekordbox: the XML points at C:/Music/PioneerDJ/..., which isn't here: found through a search folder.
    let rb_dir = music.join("PioneerDJ").join("Demo Tracks");
    let xml = std::fs::read_to_string(data.join("rekordbox/database.xml")).unwrap()
        .replace("Demo%20Track%201.mp3", "Demo%20Track%201.wav").replace("Demo%20Track%202.mp3", "Demo%20Track%202.wav");
    let mut lib = rekordbox::parse(&xml).unwrap();
    for t in &mut lib.tracks {
        t.size = None; // our stand-in files have other sizes than rekordbox's
    }
    wav(&rb_dir.join("Demo Track 1.wav"), 60.0);
    wav(&rb_dir.join("Demo Track 2.wav"), 60.0);
    // One track is already in DKPRP, with the DJ's own hot cue A.
    let have = library::import_paths(&[rb_dir.join("Demo Track 2.wav").to_string_lossy().to_string()]).unwrap()[0];
    library::set_cues(have, &[json!({"slot": 1, "start_ms": 777, "label": "Mine"})]).unwrap();
    // Demo Track 2 gets two hot cues in rekordbox (the test XML has memory cues only): A conflicts, B is free.
    let i2 = lib.tracks.iter().position(|t| t.title.as_deref() == Some("Demo Track 2")).unwrap();
    lib.tracks[i2].cues.push(cue(1, 1_000, None));
    lib.tracks[i2].cues.push(Cue { slot: 2, start_ms: 4_000, end_ms: Some(8_000), label: Some("Loop".into()) });
    let o = Options { add: Add::InPlaylists, cues: true, replace_cues: false, playlists: true, search: vec![music.clone()] };
    let p = plan(&lib, &o).unwrap();
    assert_eq!((p["in_library"].as_u64(), p["to_add"].as_u64(), p["missing"].as_u64()), (Some(1), Some(1), Some(4)), "{p}");
    assert_eq!(p["cues"]["conflicts"], json!(1), "{p}");
    let before_tracks = db::query("SELECT COUNT(*) n FROM tracks WHERE deleted=0", &[]).unwrap()[0]["n"].as_i64().unwrap();
    let r = apply(&lib, &o, &|_, _| {}).unwrap();
    let added = r["added_ids"].as_array().unwrap().iter().filter_map(Value::as_i64).collect::<Vec<_>>();
    assert_eq!(added.len(), 1);
    let cues_of = |id: i64| library::cues(id).unwrap().iter()
        .map(|q| (q["slot"].as_i64().unwrap(), q["start_ms"].as_i64().unwrap(), q["source"].as_str().map(str::to_string))).collect::<Vec<_>>();
    // The DJ's hot cue A stayed; rekordbox's loop went into the free slot B; the memory cues came in.
    let c2 = cues_of(have);
    assert!(c2.contains(&(1, 777, None)) && c2.contains(&(2, 4_000, Some("rekordbox".into()))), "{c2:?}");
    assert_eq!(c2.iter().filter(|c| c.0 == 0).count(), 4, "{c2:?}");
    assert_eq!(cues_of(added[0]).len(), 4);
    // Playlists under "From rekordbox", with only the tracks that exist.
    let tree = library::playlist_tree().unwrap();
    let root = tree.iter().find(|p| p["name"] == "From rekordbox" && p["parent_id"] == 0).unwrap()["id"].as_i64().unwrap();
    let pl1 = tree.iter().find(|p| p["name"] == "Playlist1" && p["parent_id"] == root).unwrap()["id"].as_i64().unwrap();
    assert_eq!(library::playlist_track_ids(pl1).unwrap().len(), 2);
    // Importing again changes nothing and makes no second folder.
    let again = plan(&lib, &o).unwrap();
    assert_eq!((again["to_add"].as_u64(), again["cues"]["added"].as_u64()), (Some(0), Some(0)), "{again}");
    apply(&lib, &o, &|_, _| {}).unwrap();
    assert_eq!(library::playlist_tree().unwrap().iter().filter(|p| p["name"] == "From rekordbox").count(), 1);

    // Serato: the real database and crates, the files next to the copied _Serato_ folder.
    let sdir = tmp.join("serato_drive");
    copy_dir(&data.join("serato/usb_drive"), &sdir);
    let db_tracks = serato::parse_database(&std::fs::read(sdir.join("_Serato_/database V2")).unwrap()).unwrap();
    for t in &db_tracks {
        wav(&sdir.join(&t.path).with_extension("wav"), 30.0);
    }
    let mut slib = serato::read(&sdir.join("_Serato_"), &|_, _| {}).unwrap();
    for t in &mut slib.tracks {
        let name = Path::new(&t.path).file_name().unwrap().to_owned();
        t.path = sdir.join(name).with_extension("wav").to_string_lossy().to_string();
        t.size = None;
        t.cues = vec![cue(1, 2_000, None), Cue { slot: 0, start_ms: 3_000, end_ms: Some(5_000), label: Some("Loop 1".into()) }];
    }
    let so = Options { add: Add::All, ..o.clone() };
    let sr = apply(&slib, &so, &|_, _| {}).unwrap();
    assert_eq!(sr["added_ids"].as_array().unwrap().len(), 4, "{sr}");
    let tree = library::playlist_tree().unwrap();
    let sroot = tree.iter().find(|p| p["name"] == "From Serato").unwrap()["id"].as_i64().unwrap();
    let fh = tree.iter().find(|p| p["name"] == "French House" && p["parent_id"] == sroot).unwrap()["id"].as_i64().unwrap();
    assert_eq!(library::playlist_track_ids(fh).unwrap().len(), 2);

    // A stick with the imported cues reads back: hot cue B as a loop, memory cues and loops in the ANLZ files.
    let card = tmp.join("import_card");
    let s = usb::export_to(&card.to_string_lossy(), Some(&[pl1, fh][..]), false, &|_, _| {}, &|| false).unwrap();
    assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
    let anlz = usb::read_back_cues(&card).unwrap();
    let have_title = db::track(have).unwrap().unwrap()["title"].as_str().unwrap().to_string();
    let (hot, mem) = &anlz[&have_title];
    assert!(hot.contains(&(1, 777, None)) && hot.contains(&(2, 4_000, Some(8_000))), "{hot:?}");
    assert_eq!(mem.len(), 4, "{mem:?}");
    assert!(anlz.values().any(|(h, m)| h.contains(&(1, 2_000, None)) && m.contains(&(0, 3_000, Some(5_000)))), "{anlz:?}");

    // Undo puts it all back: cues, playlists, added tracks.
    db::undo(sr["undo"].as_i64().unwrap()).unwrap();
    assert!(library::playlist_tree().unwrap().iter().all(|p| p["name"] != "From Serato"));
    db::undo(r["undo"].as_i64().unwrap()).unwrap();
    assert_eq!(cues_of(have), [(1, 777, None)]);
    assert!(library::playlist_tree().unwrap().iter().all(|p| p["name"] != "Playlist1" || p["parent_id"] != root));
    let after_tracks = db::query("SELECT COUNT(*) n FROM tracks WHERE deleted=0", &[]).unwrap()[0]["n"].as_i64().unwrap();
    assert_eq!(after_tracks, before_tracks);
}

#[cfg(test)]
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}
