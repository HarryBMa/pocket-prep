//! The local web server behind the app window (axum). Same /api/* routes as the
//! old Python app, so the UI in ui/ is unchanged.
//!
//! Only listens on 127.0.0.1, and rejects requests whose Host header isn't the
//! local address (stops websites using DNS rebinding to reach it).

use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Path as P, Query, Request};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;
use tauri_plugin_dialog::DialogExt;
use tower::ServiceExt;

use crate::db::{self, Row};
use crate::export::usb;
use crate::{analysis, config, controllers, convert, deck_link, firmware, import, jobs, library, midi, modelcheck, models, mood, osc, oscpilot, player, roformer, sampler, sets, stems, transitions, vocals};

pub static APP: OnceLock<tauri::AppHandle> = OnceLock::new();

#[derive(rust_embed::Embed)]
#[folder = "ui/"]
struct Ui;

pub const TRACK_COLUMNS: &str = "id, path, title, artist, album, genre, year, duration, bpm, musical_key, camelot, energy, \
    rating, color, comment, stems, analysed_at, added_at, artwork IS NOT NULL AS has_artwork, grid_offset_ms, downbeat_shift, key_shift, \
    mood, mood_manual, mood_conf, edited, lufs, lead_s, tail_s, mix_in_ms, mix_out_ms, intent, grid_ok_at, \
    stems_range, stem_quality, stems_model, clip_pct, first_vocal_ms, bitrate, sample_rate, beats_per_bar, practice, grid_source, grid_disagreement, tempo_doubt, bar_doubt, (SELECT COUNT(*) FROM cues WHERE cues.track_id = tracks.id AND slot > 0) AS hot_cues";

// ── Errors ───────────────────────────────────────────────────────────────────

/// Errors go back as {"detail": "..."}, which the UI shows in a toast.
pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"detail": self.1}))).into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("{:#}", e.into()))
    }
}

fn not_found(msg: &str) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, msg.into())
}

type R = Result<Json<Value>, ApiError>;

/// Database and file work is blocking; keep it off the async threads.
async fn blocking(f: impl FnOnce() -> Result<Value, ApiError> + Send + 'static) -> R {
    Ok(Json(tokio::task::spawn_blocking(f).await.map_err(anyhow::Error::from)??))
}

fn ids(v: &Value, key: &str) -> Vec<i64> {
    v[key].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default()
}

fn track_or_404(tid: i64) -> Result<Row, ApiError> {
    let mut t = db::one(&format!("SELECT {TRACK_COLUMNS} FROM tracks WHERE id=?"), &[json!(tid)])?.ok_or_else(|| not_found("No such track"))?;
    analysis::add_shifted_key(&mut t);
    Ok(t)
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

fn title_of(tid: i64) -> String {
    db::track(tid).ok().flatten().and_then(|t| t["title"].as_str().map(str::to_string)).unwrap_or_else(|| tid.to_string())
}

fn queue_analysis(track_ids: &[i64]) -> Vec<i64> {
    track_ids.iter().filter(|t| !jobs::pending_for(**t, "analyse")).map(|&tid| {
        jobs::submit("analyse", &format!("Analyse: {}", title_of(tid)), "cpu", Some(tid), move |h| {
            analysis::analyse(tid, &|f, m| h.progress(f, m))?;
            Ok(None)
        })
    }).collect()
}

/// Startup housekeeping as a visible job: convert 0.2-era WAV stems to FLAC, then
/// re-analyse outdated tracks (after, so the analysis can use the converted stems).
pub fn startup_jobs() {
    jobs::submit("stems", "Convert stems to FLAC", "io", None, |h| {
        // Moods follow the current MOODS table and your hand-picked moods.
        db::tx(mood::refresh)?;
        h.progress(0.1, "Converting");
        let n = stems::migrate_wav_stems()?;
        queue_outdated_analysis();
        Ok(Some(json!({"converted": n})))
    });
    // Loudness and near-silent start/end for tracks analysed before those were measured.
    jobs::submit("levels", "Loudness and silence check", "cpu", None, |h| Ok(Some(analysis::backfill_levels(h)?)));
    // Mood embeddings for tracks analysed before the model was installed (a no-op when there is nothing to do).
    jobs::submit("mood", "Mood model", "cpu", None, |h| Ok(Some(crate::embed::backfill(h)?)));
}

/// Re-analyse tracks whose analysis predates the current analysis::VERSION.
fn queue_outdated_analysis() {
    let ids: Vec<i64> = db::query("SELECT id FROM tracks WHERE deleted=0 AND analysed_at IS NOT NULL", &[]).unwrap_or_default()
        .iter().filter_map(|r| r["id"].as_i64())
        .filter(|&id| analysis::load_analysis(id).and_then(|a| a["version"].as_i64()).unwrap_or(0) < analysis::VERSION)
        .collect();
    queue_analysis(&ids);
}

// Stems in the order the intent asks for: a section first (small), then vocal layers, remixes, and
// plain mixes last; a backup track only when asked for by hand (it is in the list, so it goes last).
const INTENT_ORDER: &[&str] = &["section", "vocal", "remix", "mix", "backup"];
fn intent_rank(tid: i64) -> usize {
    let intent = db::track(tid).ok().flatten().and_then(|t| t.get("intent").and_then(|v| v.as_str()).map(str::to_string)).unwrap_or("mix".into());
    INTENT_ORDER.iter().position(|i| *i == intent).unwrap_or(3)
}
fn queue_stems(track_ids: &[i64]) -> anyhow::Result<Vec<i64>> {
    queue_stems_range(track_ids, None, false)
}
/// `range_ms`: separate only that part of each track (a section), with context; the file stays whole.
/// `force` separates again even when stems exist (a poor grade; a new run can come out differently).
fn queue_stems_range(track_ids: &[i64], range_ms: Option<(f64, f64)>, force: bool) -> anyhow::Result<Vec<i64>> {
    // No model check: without htdemucs, stems are made with NEEDLE001, which is built in (stems::Engine::chosen).
    if let Some((a, b)) = range_ms { if !(b > a && a >= 0.0) { anyhow::bail!("The range is empty"); } }
    let mut ordered: Vec<i64> = track_ids.to_vec();
    ordered.sort_by_key(|&t| intent_rank(t));
    let mut out = vec![];
    for &tid in &ordered {
        if jobs::pending_for(tid, "stems") {
            continue;
        }
        // Already made: the whole track, or exactly this range. Nothing is separated twice.
        if let Some(t) = db::track(tid)? {
            let have_range: Option<(f64, f64)> = t.get("stems_range").and_then(Value::as_str).and_then(|s| serde_json::from_str::<Vec<f64>>(s).ok())
                .filter(|v| v.len() == 2).map(|v| (v[0], v[1]));
            let done = t.get("stems").and_then(Value::as_str) == Some("done") && stems::has_stems(tid);
            let same = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1.0 && (a.1 - b.1).abs() < 1.0;
            if !force && done && (have_range.is_none() || range_ms.is_some_and(|r| same(r, have_range.unwrap()))) {
                continue;
            }
        }
        db::tx(|c| Ok(c.execute("UPDATE tracks SET stems='queued' WHERE id=?", [tid])?))?;
        let label = match range_ms { Some((a, b)) => format!("Stems {}–{}: {}", clock_ms(a), clock_ms(b), title_of(tid)), None => format!("Stems: {}", title_of(tid)) };
        // A section goes to the front of the gpu lane in effect: it is small, and the intent order already puts it first.
        out.push(jobs::submit("stems", &label, "gpu", Some(tid), move |h| {
            stems::separate(tid, range_ms, &|f, m| h.progress(f, m), &|| h.cancelled())?;
            Ok(None)
        }));
    }
    Ok(out)
}
fn clock_ms(ms: f64) -> String { let s = (ms / 1000.0).round() as i64; format!("{}:{:02}", s / 60, s % 60) }

// ── Tracks ───────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct TrackQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    playlist: i64,
}

async fn list_tracks(Query(tq): Query<TrackQuery>) -> R {
    blocking(move || {
        let mut tracks = if tq.playlist != 0 {
            let all = db::query(&format!("SELECT {TRACK_COLUMNS} FROM tracks WHERE deleted=0"), &[])?;
            library::playlist_track_ids(tq.playlist)?.iter().filter_map(|i| all.iter().find(|r| r["id"] == json!(i)).cloned()).collect()
        } else {
            db::query(&format!("SELECT {TRACK_COLUMNS} FROM tracks WHERE deleted=0 ORDER BY added_at DESC, id DESC"), &[])?
        };
        tracks.iter_mut().for_each(analysis::add_shifted_key);
        for t in tracks.iter_mut() {
            let (id, path) = (t["id"].as_i64().unwrap_or(0), PathBuf::from(t["path"].as_str().unwrap_or("")));
            if let Some(m) = convert::state(id, &path).as_object() {
                m.iter().for_each(|(k, v)| { t.insert(k.clone(), v.clone()); });
            }
            t.insert("file_missing".into(), json!(!path.exists()));
        }
        // Words and field:value filters (library::Filter: bpm:120-128 key:8A~ has:cues ...).
        let f = library::Filter::parse(&tq.q);
        if !f.is_empty() {
            let ids = library::matching_ids(&[&f])?;
            tracks.retain(|t| t["id"].as_i64().is_some_and(|i| ids.contains(&i)));
        }
        Ok(json!(tracks))
    }).await
}

async fn get_track(P(tid): P<i64>) -> R {
    blocking(move || {
        let mut t = track_or_404(tid)?;
        let a = analysis::load_analysis(tid);
        t.insert("cues".into(), json!(library::cues(tid)?));
        t.insert("mood_why".into(), db::tx(|c| mood::explain(c, tid))?);
        t.insert("phrases".into(), a.as_ref().map(|a| a["phrases"].clone()).unwrap_or(Value::Null));
        // Mix points: the DJ's where set, else the analysed ones (mix_auto says which).
        for k in ["mix_in_ms", "mix_out_ms"] {
            let own = t.get(k).and_then(Value::as_f64);
            let auto = a.as_ref().and_then(|a| a[k].as_f64());
            t.insert(k.into(), json!(own.or(auto)));
            t.insert(format!("{k}_auto"), json!(own.is_none()));
            t.insert(format!("{k}_analysed"), json!(auto));
        }
        // Phrase sections (intro, build, drop...) for the phrase strip under the waveform.
        t.insert("sections".into(), a.as_ref().map(|a| a["sections"].clone()).unwrap_or(json!([])));
        // What the stems said about the singing (vocals.rs): first vocal and the sung phrases, or null.
        t.insert("vocals".into(), vocals::load(tid).unwrap_or(Value::Null));
        // The grid as the deck will get it: the analysis grid plus the user's nudge.
        let analysed = a.clone();
        let a = a.map(|a| analysis::user_grid(&a, &t));
        // Half / double / bar line fixes: undo steps in the grid's history, and the other tempo when PULSE001 doubts it.
        t.insert("grid_fix".into(), a.as_ref().zip(analysed.as_ref()).map(|(g, a)| crate::grid::status(tid, a, g)).unwrap_or(Value::Null));
        t.insert("grid".into(), a.as_ref().map(|a| json!({
            "bpm": a["bpm"], "first_beat_ms": a["first_beat_ms"], "period_ms": a["period_ms"],
            "downbeat_index": a["downbeat_index"], "beats_per_bar": a["beats_per_bar"], "duration_ms": a["duration_ms"]})).unwrap_or(Value::Null));
        let mut names: Vec<&str> = if stems::stem_file(tid).exists() { stems::STEM_NAMES.to_vec() } else { vec![] };
        names.sort();
        t.insert("stem_files".into(), json!(names));
        let pls: Vec<Value> = db::query("SELECT DISTINCT playlist_id FROM playlist_tracks WHERE track_id=?", &[json!(tid)])?
            .into_iter().map(|r| r["playlist_id"].clone()).collect();
        t.insert("playlists".into(), json!(pls));
        if let Some(m) = convert::state(tid, &PathBuf::from(t["path"].as_str().unwrap_or(""))).as_object() {
            m.iter().for_each(|(k, v)| { t.insert(k.clone(), v.clone()); });
        }
        t.insert("deck_copy_bytes".into(), json!(t["path"].as_str().and_then(|p| convert::existing(tid, std::path::Path::new(p))).and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len())));
        Ok(json!(t))
    }).await
}

async fn get_waveform(P(tid): P<i64>) -> R {
    blocking(move || {
        let a = analysis::load_analysis(tid).ok_or_else(|| not_found("Not analysed yet"))?;
        Ok(json!({"detail": a["waveforms"]["pwv5"], "duration_ms": a["duration_ms"]}))
    }).await
}

/// Serve a file with Range support, so the player can seek.
async fn serve_file(path: PathBuf, req: Request) -> Response {
    if !path.exists() {
        return not_found("File missing").into_response();
    }
    match tower_http::services::ServeFile::new(path).oneshot(req).await {
        Ok(r) => r.into_response(),
        Err(e) => ApiError::from(anyhow::anyhow!(e.to_string())).into_response(),
    }
}

async fn get_audio(P(tid): P<i64>, req: Request) -> Response {
    let path = db::track(tid).ok().flatten().and_then(|t| t["path"].as_str().map(PathBuf::from)).unwrap_or_default();
    serve_file(path, req).await
}

async fn get_artwork(P(tid): P<i64>, req: Request) -> Response {
    let path = db::track(tid).ok().flatten().and_then(|t| t["artwork"].as_str().map(PathBuf::from)).unwrap_or_default();
    serve_file(path, req).await
}

/// Stem waveforms for the track panel: 150 columns per second (like the PWV5 detail waveform), base64.
async fn get_stem_peaks(P(tid): P<i64>) -> R {
    blocking(move || {
        if !stems::has_stems(tid) {
            return Err(not_found("No stems for this track"));
        }
        use base64::Engine;
        let p = stems::peaks(tid, 150.0)?;
        let b64 = |v: &Vec<u8>| base64::engine::general_purpose::STANDARD.encode(v);
        Ok(json!({"cols_per_s": 150, "names": stems::STEM_NAMES,
                  "peaks": stems::STEM_NAMES.iter().zip(&p).map(|(n, v)| (n.to_string(), json!(b64(v)))).collect::<serde_json::Map<_, _>>()}))
    }).await
}

async fn get_stem(P((tid, name)): P<(i64, String)>, req: Request) -> Response {
    match tokio::task::spawn_blocking(move || stems::stem_preview(tid, &name)).await {
        Ok(Ok(path)) => serve_file(path, req).await,
        _ => not_found("No such stem").into_response(),
    }
}

async fn patch_track(P(tid): P<i64>, Json(fields): Json<Row>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let mut fields = fields;
        analysis::apply_user_edits(tid, &mut fields)?;
        db::update_track(tid, &fields)?;
        if fields.contains_key("mood") || fields.contains_key("mood_manual") {
            db::tx(mood::refresh)?;       // a hand-picked mood also teaches the others
        }
        let last = db::one("SELECT id FROM history ORDER BY id DESC LIMIT 1", &[])?.map(|r| r["id"].clone());
        Ok(json!({"track": track_or_404(tid)?, "undo": last}))
    }).await
}

/// Edit several tracks at once: `{ids, fields}`; one change, one undo.
async fn patch_tracks(Json(b): Json<Value>) -> R {
    blocking(move || {
        let fields = b["fields"].as_object().cloned().ok_or_else(|| anyhow::anyhow!("fields is required"))?;
        let mut items = vec![];
        for id in ids(&b, "ids") {
            track_or_404(id)?;
            let mut f = fields.clone();
            analysis::apply_user_edits(id, &mut f)?;
            items.push((id, f));
        }
        let undo = db::update_tracks(&items)?;
        if fields.contains_key("mood") || fields.contains_key("mood_manual") {
            db::tx(mood::refresh)?;
        }
        Ok(json!({"updated": items.len(), "undo": undo}))
    }).await
}

// ── Import from rekordbox / Serato (import.rs) ───────────────────────────────

fn import_args(b: &Value) -> anyhow::Result<(String, PathBuf, import::Options)> {
    let kind = b["kind"].as_str().unwrap_or("").to_string();
    let path = b["path"].as_str().map(str::trim).filter(|p| !p.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Choose the rekordbox XML file or the _Serato_ folder"))?;
    Ok((kind, PathBuf::from(path), import::Options::from_json(b)))
}

async fn import_libraries() -> R {
    blocking(|| Ok(import::find_libraries())).await
}

/// What an import would do (nothing is written).
async fn import_preview(Json(b): Json<Value>) -> R {
    blocking(move || {
        let (kind, path, o) = import_args(&b)?;
        let lib = import::read(&kind, &path, &|_, _| {})?;
        Ok(import::plan(&lib, &o)?)
    }).await
}

/// Runs the import as a job; its result is the summary with `undo`.
async fn import_apply(Json(b): Json<Value>) -> R {
    blocking(move || {
        let (kind, path, o) = import_args(&b)?;
        let title = format!("Import from {}", if kind == "serato" { "Serato" } else { "rekordbox" });
        let job = jobs::submit("import_library", &title, "io", None, move |h| {
            let lib = import::read(&kind, &path, &|f, m| h.progress(f, m))?;
            let r = import::apply(&lib, &o, &|f, m| h.progress(f, m))?;
            let added: Vec<i64> = r["added_ids"].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
            if !added.is_empty() && config::load_settings()["auto_analyse"].as_bool().unwrap_or(true) {
                queue_analysis(&added);
            }
            Ok(Some(r))
        });
        Ok(json!({"job": job}))
    }).await
}

async fn put_cues(P(tid): P<i64>, Json(cues): Json<Vec<Value>>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let hid = library::set_cues(tid, &cues)?;
        Ok(json!({"cues": library::cues(tid)?, "undo": hid}))
    }).await
}

/// Suggested cues for a track (suggest.rs): runs the phrase model, and the vocal stage when the track has stems.
async fn get_suggestions(P(tid): P<i64>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        Ok(crate::suggest::list_json(tid)?)
    }).await
}

/// `{"confirm": [{rule, start_ms}, ...]}` (an empty list = all of them), `{"reject": [...]}` or `{"reset": true}`
/// (offer the rejected ones again). Returns the suggestions that are left, the track's cues and, for a confirm,
/// the undo id and how many hot-cue suggestions became memory cues because the slots were full.
async fn post_suggestions(P(tid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let list = |k: &str| b[k].as_array().cloned();
        let mut out = json!({});
        if let Some(which) = list("confirm") {
            out = crate::suggest::confirm(tid, &which)?;
        } else if let Some(which) = list("reject") {
            out["rejected"] = json!(crate::suggest::reject(tid, &which)?);
        } else if b["reset"] == json!(true) {
            crate::suggest::reset(tid)?;
        }
        out["cues"] = json!(library::cues(tid)?);
        let rest = crate::suggest::list_json(tid)?;
        for (k, v) in rest.as_object().into_iter().flatten() {
            out[k] = v.clone();
        }
        Ok(out)
    }).await
}

/// One-press grid fixes (grid.rs): {"fix": "double" | "halve" | "bar"}. One undo step each.
async fn post_grid_fix(P(tid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let fix = crate::grid::Fix::from_name(b["fix"].as_str().unwrap_or("")).ok_or_else(|| anyhow::anyhow!("fix is double, halve, bar or other_bar"))?;
        Ok(json!({"undo": crate::grid::apply(tid, fix)?}))
    }).await
}

// ── Show automation: OSC lanes (src/osc.rs, docs/OSC.md) ─────────────────────

async fn get_osc(P(tid): P<i64>) -> R {
    // The page loads a track's lanes before it can play it, so the audition thread is started here (it sleeps while off).
    osc::start();
    blocking(move || { track_or_404(tid)?; Ok(json!({"lanes": osc::lanes(tid)?})) }).await
}

/// Replace the track's lanes (the editor sends the whole list after each edit); one undo per call.
async fn put_osc(P(tid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let lanes: Vec<osc::Lane> = serde_json::from_value(b["lanes"].clone())
            .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("These OSC lanes can't be read: {e}")))?;
        let (lanes, hid) = osc::set_lanes(tid, lanes, "edit_osc_lanes").map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
        Ok(json!({"lanes": lanes, "undo": hid}))
    }).await
}

/// Draft lanes from the analysis and add them to the track's lanes (nothing is replaced; Undo removes them).
async fn draft_osc(P(tid): P<i64>) -> R {
    blocking(move || {
        track_or_404(tid)?;
        let (lanes, added, hid) = osc::add_draft(tid).map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
        Ok(json!({"lanes": lanes, "added": added, "undo": hid}))
    }).await
}

/// The browser player's state (track, position, playing, rate, seek), for audition when the page's own <audio> plays.
/// The practice player needs no reports: osc.rs reads its position directly.
async fn osc_audition(Json(b): Json<Value>) -> Json<Value> {
    osc::report(b["track_id"].as_i64().unwrap_or(0), b["position_ms"].as_f64().unwrap_or(0.0), b["playing"].as_bool().unwrap_or(false),
                b["rate"].as_f64().unwrap_or(1.0), b["seek"].as_bool().unwrap_or(false));
    Json(json!({"ok": true}))
}

// ── Sampler kits for DECK001's sampler accessory (src/sampler.rs, contract 0.4) ──

fn bad(e: anyhow::Error) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, e.to_string())
}

async fn sampler_kits() -> R {
    blocking(|| Ok(json!({"kits": sampler::kits()?}))).await
}

/// A new kit `{name}`, or a copy of one `{from: id}`. Undo removes it.
async fn sampler_new(Json(b): Json<Value>) -> R {
    blocking(move || {
        let (kit, hid) = match b["from"].as_str() {
            Some(id) => sampler::duplicate(id).map_err(bad)?,
            None => sampler::create(b["name"].as_str().unwrap_or("")).map_err(bad)?,
        };
        Ok(json!({"kit": kit, "undo": hid}))
    }).await
}

/// Save the editor's copy of a kit (`{kit}`: names, lane settings, steps, swing); one undo per call. Samples change only
/// through the lane's sample route.
async fn sampler_put(P(id): P<String>, Json(b): Json<Value>) -> R {
    blocking(move || {
        let kit: sampler::Kit = serde_json::from_value(b["kit"].clone())
            .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("This kit can't be read: {e}")))?;
        let (kit, hid) = sampler::update(&id, kit).map_err(bad)?;
        Ok(json!({"kit": kit, "undo": hid}))
    }).await
}

async fn sampler_delete(P(id): P<String>) -> R {
    blocking(move || Ok(json!({"undo": sampler::delete(&id).map_err(bad)?}))).await
}

/// Whether the next exports write this kit (`{on}`); the Export view's kit list. One undo.
async fn sampler_on_stick(P(id): P<String>, Json(b): Json<Value>) -> R {
    blocking(move || {
        let (kit, hid) = sampler::set_on_stick(&id, b["on"].as_bool().unwrap_or(true)).map_err(bad)?;
        Ok(json!({"kit": kit, "undo": hid}))
    }).await
}

/// A lane's sound. `{source}` (a file, or a stretch of a track) converts it as a job (queued, running, done); its result
/// carries `undo`. `{step: -1 | 1}` does the same with the previous / next file in the folder, or the stretch of the
/// track before / after. `{clear: true}` empties the lane at once (the steps stay).
async fn sampler_sample(P((id, lane)): P<(String, usize)>, Json(b): Json<Value>) -> R {
    blocking(move || {
        let kit = sampler::kit(&id)?.ok_or_else(|| not_found("That kit no longer exists"))?;
        if lane >= sampler::LANES {
            return Err(bad(anyhow::anyhow!("A kit has lanes 1 to {}", sampler::LANES)));
        }
        if b["clear"].as_bool() == Some(true) {
            let (kit, hid) = sampler::set_sample(&id, lane, None).map_err(bad)?;
            return Ok(json!({"kit": kit, "undo": hid}));
        }
        let source: sampler::Source = match b["step"].as_i64() {
            Some(step) => {
                let s = kit.lanes[lane].sample.as_ref().ok_or_else(|| bad(anyhow::anyhow!("Load a sound on this lane first")))?;
                sampler::neighbour(&s.source, step as i32).map_err(bad)?
            }
            None => serde_json::from_value(b["source"].clone())
                .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("That sound can't be used: {e}")))?,
        };
        let title = format!("Sampler {}, {}: new sound", kit.name, kit.lanes[lane].name);
        let job = jobs::submit("sampler_sample", &title, "io", None, move |h| {
            let sample = sampler::make_sample(&source, &|f, m| h.progress(f, m), &|| h.cancelled())?;
            let label = sample.label.clone();
            let (_, hid) = sampler::set_sample(&id, lane, Some(sample))?;
            Ok(Some(json!({"kit_id": id, "lane": lane, "label": label, "undo": hid})))
        });
        Ok(json!({"job": job}))
    }).await
}

/// A converted sample, for audition in the page.
async fn sampler_audio(P(sha1): P<String>, req: Request) -> Response {
    serve_file(sampler::sample_path(&sha1), req).await
}

// ── Tablet control: the OSC/PILOT layout for DECK001 (src/oscpilot.rs, docs/OSCPILOT.md) ─

/// The deck's host for the layout's destination A, from Settings → OSC "DECK001 IP address". None (blank) writes the
/// placeholder address, which OSC/PILOT lets you change.
fn deck_host() -> Option<String> {
    oscpilot::host_from_address(config::load_settings()["osc_deck_address"].as_str().unwrap_or(""))
}

/// From the desktop window: a native save dialog, answering `{"saved": path}` (`{"saved": null}` when cancelled).
/// In a browser there is no dialog: it answers `{"unavailable": true}` and the page downloads the GET instead.
async fn save_oscpilot() -> R {
    let Some(app) = APP.get().cloned() else { return Ok(Json(json!({"unavailable": true}))) };
    blocking(move || {
        let Some(path) = app.dialog().file().set_file_name("DECK001.plt").add_filter("OSC/PILOT project", &["plt"])
            .blocking_save_file().and_then(|p| p.into_path().ok()) else { return Ok(json!({"saved": null})) };
        std::fs::write(&path, oscpilot::deck001_layout_bytes(deck_host().as_deref()))?;
        Ok(json!({"saved": path.to_string_lossy()}))
    }).await
}

async fn get_oscpilot() -> Response {
    ([(header::CONTENT_TYPE, "application/json"), (header::CONTENT_DISPOSITION, "attachment; filename=\"DECK001.plt\"")],
     oscpilot::deck001_layout_bytes(deck_host().as_deref())).into_response()
}

/// Adding music (the + button, drops on the window) runs as a job in its own lane, so it shows queued, running and
/// done or failed. A file that can't be added doesn't stop the rest; the job then fails naming them, and Retry
/// (`retry_job`) tries only those again.
async fn import_files(Json(b): Json<Value>) -> R {
    let paths: Vec<String> = b["paths"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
    if paths.is_empty() {
        return Err(ApiError(StatusCode::BAD_REQUEST, "Nothing to add".into()));
    }
    Ok(Json(json!({"job": submit_import(paths)})))
}

fn import_title(paths: &[String]) -> String {
    let name = |p: &String| std::path::Path::new(p).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| p.clone());
    match paths {
        [one] => format!("Add {}", name(one)),
        [first, rest @ ..] => format!("Add {} and {} more", name(first), rest.len()),
        [] => "Add music".into(),
    }
}

fn submit_import(paths: Vec<String>) -> i64 {
    let title = import_title(&paths);
    let retry = json!({"paths": paths});
    jobs::submit_retryable("import", &title, "import", None, Some(retry), move |h| {
        let r = library::import_files(&paths, &|f, m| h.progress(f, m), &|| h.cancelled())?;
        if !r.added.is_empty() && config::load_settings()["auto_analyse"].as_bool().unwrap_or(true) {
            queue_analysis(&r.added);
        }
        let summary = r.summary();
        if !r.failed.is_empty() {
            h.set_retry(json!({"paths": r.failed.iter().map(|(p, _)| p).collect::<Vec<_>>()}));
            anyhow::bail!(summary);
        }
        h.progress(1.0, &summary);
        Ok(Some(json!({"imported": r.added.len(), "ids": r.added, "already": r.already, "restored": r.restored})))
    })
}

async fn remove_tracks(Json(b): Json<Value>) -> R {
    blocking(move || Ok(json!({"undo": library::remove_tracks(&ids(&b, "ids"))?}))).await
}

/// "Convert for the deck" (src/convert.rs): 16-bit FLAC copies the deck can play. With "remove": true it deletes the
/// copies, so the original is exported again.
async fn convert_tracks(Json(b): Json<Value>) -> R {
    blocking(move || {
        let ids = ids(&b, "ids");
        if b["remove"].as_bool().unwrap_or(false) {
            ids.iter().for_each(|&id| convert::remove(id));
            return Ok(json!({"removed": ids.len()}));
        }
        let jobs: Vec<i64> = ids.iter().filter(|t| !jobs::pending_for(**t, "convert")).map(|&tid| {
            jobs::submit("convert", &format!("Convert for the deck: {}", title_of(tid)), "cpu", Some(tid), move |h| {
                let out = convert::convert(tid, &|f, m| h.progress(f, m), &|| h.cancelled())?;
                Ok(Some(json!({"bytes": std::fs::metadata(out)?.len()})))
            })
        }).collect();
        Ok(json!({"jobs": jobs}))
    }).await
}

async fn analyse_tracks(Json(b): Json<Value>) -> R {
    blocking(move || Ok(json!({"jobs": queue_analysis(&ids(&b, "ids"))}))).await
}

async fn make_stems(Json(b): Json<Value>) -> R {
    blocking(move || {
        let range = b["range_ms"].as_array().and_then(|r| Some((r.first()?.as_f64()?, r.get(1)?.as_f64()?)));
        Ok(json!({"jobs": queue_stems_range(&ids(&b, "ids"), range, b.get("force").and_then(Value::as_bool).unwrap_or(false))?}))
    }).await
}

/// What follows `from` well: every analysed track (or `to`) scored as the next track, best first,
/// with the reasons (transitions.rs). Keyed by track id for the list's "mixes with" filter.
async fn transitions_from(Json(b): Json<Value>) -> R {
    blocking(move || {
        let from_id = b["from"].as_i64().ok_or_else(|| anyhow::anyhow!("from is required"))?;
        let only = ids(&b, "to");
        let rows = db::query(&format!("SELECT {TRACK_COLUMNS} FROM tracks WHERE deleted=0"), &[])?;
        let from = rows.iter().find(|r| r["id"] == json!(from_id)).and_then(transitions::side).ok_or_else(|| anyhow::anyhow!("That track isn't analysed yet"))?;
        let mut results: Vec<Value> = rows.iter().filter(|r| r["id"] != json!(from_id) && (only.is_empty() || r["id"].as_i64().is_some_and(|i| only.contains(&i))))
            .filter_map(transitions::side).map(|to| transitions::score(&from, &to)).collect();
        results.sort_by(|a, b| b["score"].as_f64().unwrap_or(0.0).total_cmp(&a["score"].as_f64().unwrap_or(0.0)));
        Ok(json!({"from": from_id, "results": results}))
    }).await
}

// ── The practice player (player.rs) ──────────────────────────────────────────

/// The state of the player: what is loaded, where it is, the tempo, the mixer. Cheap: read from a snapshot.
async fn player_state() -> R {
    Ok(Json(json!(player::player().snapshot())))
}

/// Try to open the output device (the page asks once at start-up): `available` says whether the engine plays.
async fn player_open() -> R {
    blocking(|| { let _ = player::player().rate(); Ok(json!(player::player().snapshot())) }).await
}

async fn player_cmd(c: player::Command) -> R {
    blocking(move || { player::player().command(c)?; Ok(json!(player::player().snapshot())) }).await
}

/// Load a track into the player: its original mix, or its four stems with `stems: true` (when it has them), from
/// `position_ms`, playing when `play` is set. Decoding takes a second or two; the audio thread is not blocked.
async fn player_load(Json(b): Json<Value>) -> R {
    blocking(move || {
        let id = b["track_id"].as_i64().ok_or_else(|| anyhow::anyhow!("track_id is required"))?;
        let want_stems = b["stems"].as_bool().unwrap_or(false);
        let position = b["position_ms"].as_f64().unwrap_or(0.0);
        let p = player::player();
        let rate = p.rate()?;
        let (song, stems_loaded) = player::build_song(id, rate, want_stems)?;
        let beats = player::beats_for(id, song.duration_secs(), rate);
        let same = p.snapshot().track_id == Some(id);
        p.load(id, song, beats, position, stems_loaded)?;
        if !same { p.command(player::Command::Loop(None))?; }
        if b["play"].as_bool().unwrap_or(false) { p.command(player::Command::Play)?; }
        Ok(json!(p.snapshot()))
    }).await
}

async fn player_seek(Json(b): Json<Value>) -> R {
    player_cmd(player::Command::SeekMs(b["ms"].as_f64().unwrap_or(0.0))).await
}

/// Tempo (0.25-2), semitones (-24..24), master gain, loop ({start_ms, end_ms} or null), click, vocal shift, engine
/// ("deck" or "signalsmith").
async fn player_set(Json(b): Json<Value>) -> R {
    blocking(move || {
        let p = player::player();
        if let Some(v) = b["tempo"].as_f64() { p.command(player::Command::Tempo(v as f32))?; }
        if let Some(v) = b["semitones"].as_f64() { p.command(player::Command::Semitones(v as f32))?; }
        if let Some(v) = b["gain"].as_f64() { p.command(player::Command::Gain(v as f32))?; }
        if let Some(l) = b.get("loop") {
            let range = match (l["start_ms"].as_f64(), l["end_ms"].as_f64()) { (Some(a), Some(z)) if z > a => Some([a, z]), _ => None };
            p.command(player::Command::Loop(range))?;
        }
        if let Some(c) = b.get("click") {
            p.command(player::Command::Click { on: c["on"].as_bool(), count_in: c["count_in"].as_bool(), gain: c["gain"].as_f64().map(|g| g as f32),
                                               sound: c["sound"].as_str().map(str::to_string), channels: c["channels"].as_str().map(str::to_string) })?;
        }
        if let Some(v) = b.get("vocal") {
            p.command(player::Command::VocalShift { formants: v["formants"].as_bool().unwrap_or(false), tonality_limit: v["tonality_limit"].as_bool().unwrap_or(false) })?;
        }
        if let Some(v) = b["engine"].as_str() {
            let deck = match v { "deck" => true, "signalsmith" => false, _ => return Err(ApiError(StatusCode::BAD_REQUEST, "engine is deck or signalsmith".into())) };
            p.command(player::Command::StretchEngine { deck })?;
        }
        Ok(json!(p.snapshot()))
    }).await
}

/// One stem of the mixer: gain (0-4), pan (-1..1), mute, solo, pitch_lock, offset_ms.
async fn player_stem(Json(b): Json<Value>) -> R {
    let name = b["name"].as_str().unwrap_or("").to_string();
    player_cmd(player::Command::Stem { name, gain: b["gain"].as_f64().map(|v| v as f32), pan: b["pan"].as_f64().map(|v| v as f32), mute: b["mute"].as_bool(),
                                      solo: b["solo"].as_bool(), pitch_lock: b["pitch_lock"].as_bool(), offset_ms: b["offset_ms"].as_f64() }).await
}

async fn player_devices() -> R {
    blocking(|| Ok(json!({"devices": player::player().devices(), "current": player::player().snapshot().device}))).await
}

/// Choose the output device (`id` null = the system default). The loaded track is decoded again at the new device's
/// rate and put back where it was.
async fn player_device(Json(b): Json<Value>) -> R {
    blocking(move || {
        let p = player::player();
        let before = p.snapshot();
        let was = p.set_device(b["id"].as_str().map(str::to_string))?;
        if let Some(id) = was {
            let rate = p.rate()?;
            let (song, stems_loaded) = player::build_song(id, rate, before.stems_loaded)?;
            let beats = player::beats_for(id, song.duration_secs(), rate);
            p.load(id, song, beats, before.position_ms, stems_loaded)?;
        }
        Ok(json!(p.snapshot()))
    }).await
}

/// A playlist as a set: the order, the transition between each pair, energy curve, time and load (sets.rs).
async fn set_report(P(pid): P<i64>) -> R {
    blocking(move || Ok(sets::report(pid)?)).await
}

/// Reorder a playlist with the planner: `by` = auto | key | tempo | energy. Undoable.
async fn set_order(P(pid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || Ok(json!({"undo": sets::order(pid, b["by"].as_str().unwrap_or("auto"))?}))).await
}

/// Prepare everything the intents ask for, for the given tracks (or the whole library): analysis where
/// missing, stems where the intent wants them, a deck copy where the file won't play. Nothing is redone.
async fn prepare(Json(b): Json<Value>) -> R {
    blocking(move || {
        let wanted = ids(&b, "ids");
        let rows = db::query(&format!("SELECT {TRACK_COLUMNS} FROM tracks WHERE deleted=0"), &[])?;
        let rows: Vec<&Row> = rows.iter().filter(|r| wanted.is_empty() || r["id"].as_i64().is_some_and(|i| wanted.contains(&i))).collect();
        let id = |r: &Row| r["id"].as_i64().unwrap_or(0);
        let analyse: Vec<i64> = rows.iter().filter(|r| r["analysed_at"].is_null()).map(|r| id(r)).collect();
        let stems: Vec<i64> = rows.iter().filter(|r| matches!(r["intent"].as_str(), Some("vocal" | "remix" | "section")) && !matches!(r["stems"].as_str(), Some("done" | "queued" | "running")))
            .map(|r| id(r)).collect();
        let convert: Vec<i64> = rows.iter().filter(|r| r["intent"] != "backup" && r["path"].as_str()
            .is_some_and(|p| crate::convert::state(id(r), std::path::Path::new(p))["deck_problem"].is_string())).map(|r| id(r)).collect();
        let a = queue_analysis(&analyse);
        let s = if stems.is_empty() { vec![] } else { queue_stems(&stems)? };
        // Tracks analysed before automatic cues existed get theirs here (once per track; new analyses do it themselves).
        let analysed: Vec<i64> = rows.iter().filter(|r| !r["analysed_at"].is_null()).map(|r| id(r)).collect();
        if !analysed.is_empty() && !jobs::listing().iter().any(|j| j.kind == "auto_cues" && matches!(j.status.as_str(), "queued" | "running")) {
            jobs::submit("auto_cues", "Automatic cues", "cpu", None, move |h| {
                let mut placed = 0;
                for (i, tid) in analysed.iter().enumerate() {
                    if h.cancelled() { break }
                    h.progress(i as f64 / analysed.len() as f64, &title_of(*tid));
                    placed += crate::suggest::auto_place(*tid, None).unwrap_or(0);
                }
                Ok(Some(json!({"placed": placed})))
            });
        }
        let c: Vec<i64> = convert.iter().filter(|t| !jobs::pending_for(**t, "convert")).map(|&tid| {
            jobs::submit("convert", &format!("Convert for the deck: {}", title_of(tid)), "cpu", Some(tid), move |h| {
                let out = crate::convert::convert(tid, &|f, m| h.progress(f, m), &|| h.cancelled())?;
                Ok(Some(json!({"bytes": std::fs::metadata(out)?.len()})))
            })
        }).collect();
        Ok(json!({"analyse": a.len(), "stems": s.len(), "convert": c.len()}))
    }).await
}

async fn delete_stems(P(tid): P<i64>) -> R {
    blocking(move || { stems::remove(tid)?; Ok(json!({"ok": true})) }).await
}

// ── Playlists ────────────────────────────────────────────────────────────────

async fn get_playlists() -> R {
    blocking(|| Ok(json!(library::playlist_tree()?))).await
}

async fn new_playlist(Json(b): Json<Value>) -> R {
    blocking(move || {
        let p = library::create_playlist(b["name"].as_str().unwrap_or(""), b["parent_id"].as_i64().unwrap_or(0), b["is_folder"].as_bool().unwrap_or(false))?;
        if b["rule"].is_object() {
            library::set_playlist_rule(p["id"].as_i64().unwrap_or(0), Some(&b["rule"]))?;
        }
        Ok(json!(p))
    }).await
}

/// Rename a playlist and / or set its rule (`rule: {...}` makes it smart, `rule: null` makes it ordinary again).
async fn rename_playlist(P(pid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || {
        if let Some(name) = b["name"].as_str() { library::rename_playlist(pid, name)?; }
        if b.get("rule").is_some() { library::set_playlist_rule(pid, b["rule"].as_object().map(|_| &b["rule"]))?; }
        Ok(json!({"ok": true}))
    }).await
}

async fn remove_playlist(P(pid): P<i64>) -> R {
    blocking(move || { library::delete_playlist(pid)?; Ok(json!({"ok": true})) }).await
}

async fn order_playlist(P(pid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || Ok(json!({"undo": library::set_playlist_tracks(pid, &ids(&b, "track_ids"), "edit_playlist")?}))).await
}

async fn add_tracks(P(pid): P<i64>, Json(b): Json<Value>) -> R {
    blocking(move || Ok(json!({"undo": library::add_to_playlist(pid, &ids(&b, "track_ids"))?}))).await
}

// ── Undo / history ───────────────────────────────────────────────────────────

async fn undo(P(hid): P<i64>) -> R {
    blocking(move || {
        if !db::undo(hid)? {
            return Err(ApiError(StatusCode::CONFLICT, "That change can't be undone".into()));
        }
        db::tx(mood::refresh)?;
        Ok(json!({"ok": true}))
    }).await
}

async fn history() -> R {
    blocking(|| Ok(json!(db::query("SELECT id, at, action, detail, undo IS NOT NULL AS can_undo FROM history ORDER BY id DESC LIMIT 200", &[])?))).await
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

async fn get_jobs() -> Json<Value> {
    Json(json!(jobs::listing()))
}

async fn cancel_job(P(id): P<i64>) -> Json<Value> {
    Json(json!({"ok": jobs::cancel(id)}))
}

/// Runs a failed job again (only jobs that kept what they need: imports). The failed one leaves the list.
async fn retry_job(P(id): P<i64>) -> R {
    let Some((kind, retry)) = jobs::take_failed(id) else {
        return Err(ApiError(StatusCode::CONFLICT, "That job can't be retried".into()));
    };
    match kind.as_str() {
        "import" => {
            let paths = retry["paths"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
            Ok(Json(json!({"job": submit_import(paths)})))
        }
        _ => Err(ApiError(StatusCode::CONFLICT, "That job can't be retried".into())),
    }
}

async fn clear_jobs() -> Json<Value> {
    jobs::clear_finished();
    Json(json!({"ok": true}))
}

// ── Export ───────────────────────────────────────────────────────────────────

fn export_args(b: &Value) -> (String, Option<Vec<i64>>, bool) {
    let pls = b["playlist_ids"].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect());
    (b["root"].as_str().unwrap_or("").to_string(), pls, b["include_stems"].as_bool().unwrap_or(true))
}

#[derive(Deserialize)]
struct DriveQuery {
    #[serde(default)]
    all: bool,
}

async fn drives(Query(q): Query<DriveQuery>) -> R {
    blocking(move || Ok(json!(usb::list_drives(q.all)))).await
}

async fn export_plan(Json(b): Json<Value>) -> R {
    blocking(move || {
        let (root, pls, st) = export_args(&b);
        Ok(usb::plan(&root, pls.as_deref(), st)?)
    }).await
}

async fn export(Json(b): Json<Value>) -> R {
    let (root, pls, st) = export_args(&b);
    if root.is_empty() {
        return Err(ApiError(StatusCode::BAD_REQUEST, "Choose where to export".into()));
    }
    let id = jobs::submit("export", &format!("Export to {root}"), "io", None, move |h| {
        Ok(Some(usb::export(&root, pls.as_deref(), st, &|f, m| h.progress(f, m), &|| h.cancelled())?))
    });
    Ok(Json(json!({"job": id})))
}

// ── Deck: DECK001 firmware (Raspberry Pi 4) ──────────────────────────────────

async fn firmware_list() -> R { blocking(|| Ok(firmware::list()?)).await }
async fn firmware_remove(P(name): P<String>) -> R { blocking(move || Ok(firmware::remove(&name)?)).await }
async fn firmware_to_stick(Json(b): Json<Value>) -> R {
    let (name, root) = (b["name"].as_str().unwrap_or("").to_string(), PathBuf::from(b["root"].as_str().unwrap_or("")));
    blocking(move || Ok(firmware::put_on_stick(&name, &root)?)).await
}
/// Add a firmware ZIP: {"path"} (a dropped file) or a multipart "file" upload. The deck reads the file NAME, so the
/// upload keeps its base name (never a path from the request).
async fn firmware_add(req: Request) -> R {
    let is_json = req.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|v| v.starts_with("application/json"));
    if is_json {
        let Json(b): Json<Value> = Json::from_request(req, &()).await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
        let path = PathBuf::from(b["path"].as_str().unwrap_or(""));
        return blocking(move || Ok(firmware::add(&path)?)).await;
    }
    let mut form = Multipart::from_request(req, &()).await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    while let Some(field) = form.next_field().await.map_err(anyhow::Error::from)? {
        if field.name() != Some("file") { continue; }
        let name = std::path::Path::new(field.file_name().unwrap_or("firmware.zip")).file_name()
            .map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "firmware.zip".into());
        let dir = std::env::temp_dir().join(format!("dkprp_fw_{}_{}", std::process::id(), rand_suffix()));
        std::fs::create_dir_all(&dir)?;
        let tmp = dir.join(&name);
        std::fs::write(&tmp, field.bytes().await.map_err(anyhow::Error::from)?)?;
        return blocking(move || { let r = firmware::add(&tmp); let _ = std::fs::remove_dir_all(&dir); Ok(r?) }).await;
    }
    Err(ApiError(StatusCode::BAD_REQUEST, "No file sent".into()))
}
/// DECK001 over the USB-C cable (src/deck_link.rs): status, pairing, install from DKPRP.
async fn deck_status() -> R { blocking(|| Ok(deck_link::status())).await }
async fn deck_pair() -> R { blocking(|| Ok(deck_link::pair()?)).await }
async fn deck_install(Json(b): Json<Value>) -> R {
    let name = b["name"].as_str().unwrap_or("").to_string();
    let (path, version) = blocking(move || {
        let p = firmware::dir().join(&name);
        let info = firmware::check(&p)?;
        Ok(json!([p, info["version"]]))
    }).await.map(|Json(v)| (PathBuf::from(v[0].as_str().unwrap_or("")), v[1].as_str().unwrap_or("").to_string()))?;
    let id = jobs::submit("deck_install", &format!("Install DECK001 {version}"), "deck", None, move |h| {
        Ok(Some(deck_link::install(&path, &version, h)?))
    });
    Ok(Json(json!({"job": id})))
}
fn rand_suffix() -> u128 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) }

// ── Settings, system, file pickers ───────────────────────────────────────────

async fn get_settings() -> Json<Value> {
    Json(json!(config::load_settings()))
}

async fn put_settings(Json(v): Json<Row>) -> R {
    blocking(move || {
        let mut v = v;
        // OSC targets are checked here (host without spaces, port 1-65535), so a bad one is refused with a reason.
        if let Some(t) = v.get("osc_targets").cloned() {
            v.insert("osc_targets".into(), osc::clean_targets(&t).map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?);
        }
        // The DECK001 IP address is kept as a bare host (http://192.168.1.20:80/ → 192.168.1.20), as the layout uses it.
        if let Some(a) = v.get("osc_deck_address").cloned() {
            v.insert("osc_deck_address".into(), json!(oscpilot::host_from_address(a.as_str().unwrap_or("")).unwrap_or_default()));
        }
        let saved = config::save_settings(&v)?;
        osc::touch();                    // audition picks up new targets or the on/off switch
        Ok(json!(saved))
    }).await
}

async fn system() -> Json<Value> {
    Json(json!({"version": env!("CARGO_PKG_VERSION"), "data_dir": config::data_dir(), "window": APP.get().is_some(),
                "os": std::env::consts::OS}))
}

/// Native file dialogs from the desktop window.
async fn pick(Json(b): Json<Value>) -> R {
    let Some(app) = APP.get().cloned() else { return Ok(Json(json!({"paths": [], "unavailable": true}))) };
    let kind = b["kind"].as_str().unwrap_or("folder").to_string();
    blocking(move || {
        let d = app.dialog().file();
        let paths: Vec<String> = match kind.as_str() {
            "folder" => d.blocking_pick_folder().into_iter().collect(),
            "bundle" => d.add_filter("Signed update", &["ddjota"]).blocking_pick_file().into_iter().collect(),
            "xml" => d.add_filter("rekordbox collection", &["xml"]).blocking_pick_file().into_iter().collect(),
            _ => d.add_filter("Audio", config::AUDIO_EXTENSIONS).blocking_pick_files().unwrap_or_default(),
        }.into_iter().filter_map(|p| p.into_path().ok()).map(|p| p.to_string_lossy().to_string()).collect();
        Ok(json!({"paths": paths}))
    }).await
}

// ── MIDI learn (midi.rs) ─────────────────────────────────────────────────────

async fn midi_inputs() -> R { blocking(|| Ok(midi::inputs()?)).await }
async fn midi_open(Json(b): Json<Value>) -> R {
    let name = b["name"].as_str().unwrap_or("").to_string();
    blocking(move || Ok(midi::open(&name)?)).await
}
async fn midi_events(Query(q): Query<std::collections::HashMap<String, String>>) -> Json<Value> {
    Json(midi::events(q.get("since").and_then(|s| s.parse().ok()).unwrap_or(0)))
}
async fn midi_maps() -> R { blocking(|| Ok(midi::list_maps()?)).await }
async fn midi_map_get(P(name): P<String>) -> R { blocking(move || Ok(midi::read_map(&name)?)).await }
async fn midi_map_put(P(name): P<String>, Json(b): Json<Value>) -> R {
    let rows = b["rows"].as_array().cloned().unwrap_or_default();
    blocking(move || Ok(midi::write_map(&name, &rows)?)).await
}
async fn midi_map_delete(P(name): P<String>) -> R { blocking(move || Ok(midi::delete_map(&name)?)).await }
/// Save one map anywhere (a save dialog in the desktop app), to copy it to the deck.
async fn midi_map_save_as(P(name): P<String>) -> R {
    let Some(app) = APP.get().cloned() else { return Err(ApiError(StatusCode::BAD_REQUEST, "Only in the desktop app".into())) };
    blocking(move || {
        let m = midi::read_map(&name)?;
        let n = m["name"].as_str().unwrap_or("map").to_string();
        let text = midi::map_text(&n, m["rows"].as_array().map(|v| v.as_slice()).unwrap_or(&[]))?;
        let Some(dest) = app.dialog().file().set_file_name(format!("{n}.map")).add_filter("DECK001 MIDI map", &["map"])
            .blocking_save_file().and_then(|p| p.into_path().ok()) else { return Ok(json!({"saved": null})) };
        std::fs::write(&dest, text)?;
        Ok(json!({"saved": dest.to_string_lossy()}))
    }).await
}

// ── Controller profiles (controllers.rs) ─────────────────────────────────────

async fn controllers_list() -> R { blocking(|| Ok(controllers::list()?)).await }
async fn controller_get(P(id): P<String>) -> R { blocking(move || Ok(controllers::read(&id)?)).await }
async fn controller_put(P(id): P<String>, Json(mut b): Json<Value>) -> R {
    blocking(move || {
        b["id"] = json!(controllers::slug(&id));
        Ok(controllers::write(&b)?)
    }).await
}
async fn controller_delete(P(id): P<String>) -> R { blocking(move || Ok(controllers::delete(&id)?)).await }
/// What a profile gives the deck, without saving it.
async fn controller_compile(Json(b): Json<Value>) -> R {
    blocking(move || {
        let p = controllers::normalise(&b)?;
        let (rows, left_out) = controllers::compile(&p);
        let name = controllers::map_name(p["id"].as_str().unwrap_or("controller"));
        Ok(json!({"map": name, "map_text": midi::map_text(&name, &rows)?, "rows": rows, "left_out": left_out}))
    }).await
}
async fn controller_from_map(Json(b): Json<Value>) -> R {
    blocking(move || Ok(controllers::from_map(b["name"].as_str().unwrap_or(""))?)).await
}
async fn controller_for_port(Query(q): Query<std::collections::HashMap<String, String>>) -> R {
    blocking(move || Ok(json!({"profile": controllers::for_port(q.get("port").map(String::as_str).unwrap_or(""))?}))).await
}
/// Send MIDI bytes ("90 24 7F ...") to the controller: `{bytes, ports}` (ports: the profile's feedback_port names).
async fn midi_send(Json(b): Json<Value>) -> R {
    blocking(move || {
        let bytes = controllers::parse_hex(b["bytes"].as_str().unwrap_or(""))?;
        let wanted: Vec<String> = b["ports"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
        let input = midi::open_input();
        let port = midi::pick_output(&wanted, input.as_deref())
            .ok_or_else(|| anyhow::anyhow!("This controller has no MIDI output that DKPRP can find (no LEDs to light)"))?;
        midi::send(&port, &bytes)?;
        Ok(json!({"sent": bytes.len(), "port": port}))
    }).await
}

// ── Static UI ────────────────────────────────────────────────────────────────

async fn static_file(uri: axum::http::Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match Ui::get(path) {
        Some(f) => ([(header::CONTENT_TYPE, mime_guess::from_path(path).first_or_octet_stream().to_string())], Body::from(f.data)).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn local_only(headers: HeaderMap, req: Request, next: Next) -> Response {
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    if !(host.starts_with("127.0.0.1:") || host.starts_with("localhost:")) {
        return StatusCode::FORBIDDEN.into_response();
    }
    next.run(req).await
}

pub fn router() -> Router {
    Router::new()
        .route("/api/jobs", get(get_jobs))
        .route("/api/jobs/{id}/cancel", post(cancel_job))
        .route("/api/jobs/{id}/retry", post(retry_job))
        .route("/api/jobs/clear", post(clear_jobs))
        .route("/api/tracks", get(list_tracks).patch(patch_tracks))
        .route("/api/moods", get(|| async { Json(mood::list()) }))
        .route("/api/tracks/{tid}", get(get_track).patch(patch_track))
        .route("/api/tracks/{tid}/waveform", get(get_waveform))
        .route("/api/tracks/{tid}/audio", get(get_audio))
        .route("/api/tracks/{tid}/stem/{name}", get(get_stem))
        .route("/api/tracks/{tid}/stems/peaks", get(get_stem_peaks))
        .route("/api/tracks/{tid}/artwork", get(get_artwork))
        .route("/api/tracks/{tid}/cues", put(put_cues))
        .route("/api/tracks/{tid}/osc", get(get_osc).put(put_osc))
        .route("/api/tracks/{tid}/osc/draft", post(draft_osc))
        .route("/api/osc/audition", post(osc_audition))
        .route("/api/oscpilot/layout", get(get_oscpilot).post(save_oscpilot))
        .route("/api/sampler/kits", get(sampler_kits).post(sampler_new))
        .route("/api/sampler/kits/{id}", put(sampler_put).delete(sampler_delete))
        .route("/api/sampler/kits/{id}/stick", put(sampler_on_stick))
        .route("/api/sampler/kits/{id}/lanes/{lane}/sample", post(sampler_sample))
        .route("/api/sampler/samples/{sha1}", get(sampler_audio))
        .route("/api/tracks/{tid}/grid", post(post_grid_fix))
        .route("/api/tracks/{tid}/suggestions", get(get_suggestions).post(post_suggestions))
        .route("/api/tracks/{tid}/stems", delete(delete_stems))
        .route("/api/import", post(import_files))
        .route("/api/import/libraries", get(import_libraries))
        .route("/api/import/preview", post(import_preview))
        .route("/api/import/apply", post(import_apply))
        .route("/api/tracks/remove", post(remove_tracks))
        .route("/api/analyse", post(analyse_tracks))
        .route("/api/convert", post(convert_tracks))
        .route("/api/stems", post(make_stems))
        .route("/api/prepare", post(prepare))
        .route("/api/transitions", post(transitions_from))
        .route("/api/player", get(player_state))
        .route("/api/player/open", post(player_open))
        .route("/api/player/load", post(player_load))
        .route("/api/player/play", post(|| async { player_cmd(player::Command::Play).await }))
        .route("/api/player/pause", post(|| async { player_cmd(player::Command::Pause).await }))
        .route("/api/player/toggle", post(|| async { player_cmd(player::Command::Toggle).await }))
        .route("/api/player/stop", post(|| async { player_cmd(player::Command::Stop).await }))
        .route("/api/player/seek", post(player_seek))
        .route("/api/player/set", post(player_set))
        .route("/api/player/stem", post(player_stem))
        .route("/api/player/devices", get(player_devices))
        .route("/api/player/device", post(player_device))
        .route("/api/sets/{pid}", get(set_report))
        .route("/api/sets/{pid}/order", post(set_order))
        .route("/api/playlists", get(get_playlists).post(new_playlist))
        .route("/api/playlists/{pid}", axum::routing::patch(rename_playlist).delete(remove_playlist))
        .route("/api/playlists/{pid}/tracks", put(order_playlist))
        .route("/api/playlists/{pid}/add", post(add_tracks))
        .route("/api/undo/{hid}", post(undo))
        .route("/api/history", get(history))
        .route("/api/drives", get(drives))
        .route("/api/export/plan", post(export_plan))
        .route("/api/export", post(export))
        .route("/api/firmware", get(firmware_list).post(firmware_add))
        .route("/api/firmware/{name}", delete(firmware_remove))
        .route("/api/firmware/to_stick", post(firmware_to_stick))
        .route("/api/deck/status", get(deck_status))
        .route("/api/deck/pair", post(deck_pair))
        .route("/api/deck/install", post(deck_install))
        .route("/api/settings", get(get_settings).put(put_settings))
        .route("/api/midi/inputs", get(midi_inputs))
        .route("/api/midi/open", post(midi_open))
        .route("/api/midi/events", get(midi_events))
        .route("/api/midi/maps", get(midi_maps))
        .route("/api/midi/maps/{name}", get(midi_map_get).put(midi_map_put).delete(midi_map_delete))
        .route("/api/midi/maps/{name}/save_as", post(midi_map_save_as))
        .route("/api/midi/send", post(midi_send))
        .route("/api/controllers", get(controllers_list))
        .route("/api/controllers/compile", post(controller_compile))
        .route("/api/controllers/from_map", post(controller_from_map))
        .route("/api/controllers/for_port", get(controller_for_port))
        .route("/api/controllers/{id}", get(controller_get).put(controller_put).delete(controller_delete))
        .route("/api/system", get(system))
        .route("/api/models", get(|| async { let mut s = models::status(); s["roformer"] = roformer::status(); Json(s) }).post(|| async { blocking(|| Ok(json!({"job": models::fetch()?}))).await }))
        .route("/api/models/diagnostics", get(|| async { Json(modelcheck::diagnostics()) }).post(|| async { blocking(|| Ok(json!({"job": modelcheck::check()?}))).await }))
        .route("/api/models/roformer", post(|| async { blocking(|| Ok(json!({"job": roformer::fetch()?}))).await }))
        .route("/api/pick", post(pick))
        .fallback(static_file)
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))     // firmware bundles
        .layer(middleware::from_fn(local_only))
}
