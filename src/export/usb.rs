//! Export the library to an SD card or USB stick.
//!
//! Layout written (rekordbox-compatible, so CDJs can read it too):
//!
//!   Contents/<Artist>/<Album>/<name>.wav | .aiff      the audio as 16-bit PCM (src/pcm.rs)
//!   PIONEER/rekordbox/export.pdb                      track database
//!   PIONEER/USBANLZ/Pxxx/xxxxxxxx/ANLZ0000.DAT|.EXT   beat grid, waveforms, cues
//!   PIONEER/Artwork/00001/a<id>.jpg (+ _m.jpg)        cover art
//!
//! Pocket Deck extensions (other players ignore these; see docs/STEMS_FORMAT.md):
//!
//!   POCKETDECK/export.json                 what wrote the stick, when, and any warnings
//!   POCKETDECK/stems.json                  which stem file belongs to which track
//!   POCKETDECK/STEMS/xxxxxxxx.flac         8-channel FLAC stems: drums, bass, other, vocals
//!   POCKETDECK/analysis/xxxxxxxx.json      phrases, energy, key (for autopilot), key_shift; contract 0.2's additions
//!                                          (cue tags incl. automatic cues, `vocals`; suggest::analysis_additions)
//!   POCKETDECK/grid/xxxxxxxx.json          the beat grid as contract 0.1's sidecar (grid::stick_json), with its history;
//!                                          the PQTZ is written from the same object, so the two match
//!   POCKETDECK/midi/<name>.map             MIDI maps from DKPRP's MIDI learn (the firmware's own map format)
//!   POCKETDECK/osc.json                    show automation: OSC targets, and which lane file belongs to which track
//!   POCKETDECK/osc/xxxxxxxx.json           OSC lanes of one track (docs/OSC.md; only tracks that have lanes)
//!   POCKETDECK/wave/xxxxxxxx.dkw           the waveform measured here: 1/5-beat bars on the grid and an overview (wave.rs)
//!   POCKETDECK/art/xxxxxxxx.jpg            the cover as 240 × 240 for the jog display (Settings `export_jog_art`, off by default)
//!   POCKETDECK/samplers/index.json         sampler kits for DECK001's sampler accessory (src/sampler.rs; contract 0.4):
//!   POCKETDECK/samplers/<id>.json          the index, one file per kit, and its samples (16-bit 44.1 kHz WAV,
//!   POCKETDECK/samplers/samples/<sha1>.wav <= 15 s). The kits the DJ chose, at most 64. Sampler code in this file stays
//!   in the places marked "Sampler kits (0.4)" (plan, export_to, remove_stale) so feat/pcm-export rebases cleanly.

use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::db::{self, Row};
use super::{anlz, pdb, wave};
use crate::{analysis, config, library, pcm, stems};

pub fn safe(name: Option<&str>, fallback: &str) -> String {
    let cleaned: String = name.unwrap_or("").trim().chars()
        .map(|c| if "<>:\"/\\|?*".contains(c) || (c as u32) < 0x20 { '_' } else { c }).collect();
    let cleaned = cleaned.trim_end_matches(['.', ' ']);
    let s = if cleaned.is_empty() { fallback } else { cleaned };
    s.chars().take(80).collect()
}

fn file_type(ext: &str) -> u16 {
    match ext { "m4a" => 4, "flac" => 5, "wav" => 0x0B, "aiff" | "aif" => 0x0C, _ => 1 }
}

/// Why the deck can't play this file, or None if it can. The deck decodes
/// MP3, FLAC and 16-bit PCM WAV (mono or stereo) at any sample rate.
pub fn deck_problem(path: &Path) -> Option<String> {
    let ext = library::ext(path);
    if !config::DECK_EXTENSIONS.contains(&ext.as_str()) {
        return Some(format!("{} files can't be played on the deck (MP3, WAV or FLAC only)", ext.to_uppercase()));
    }
    if ext != "wav" {
        return None;
    }
    // Walk the RIFF chunks to the fmt chunk, as the firmware does.
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).ok()?;
    loop {
        let mut ch = [0u8; 8];
        if f.read_exact(&mut ch).is_err() {
            return Some("WAV file has no format chunk".into());
        }
        let size = u32::from_le_bytes(ch[4..8].try_into().unwrap()) as u64;
        if &ch[..4] == b"fmt " {
            let mut fmt = [0u8; 16];
            f.read_exact(&mut fmt).ok()?;
            let (tag, chans, bits) = (u16::from_le_bytes([fmt[0], fmt[1]]), u16::from_le_bytes([fmt[2], fmt[3]]), u16::from_le_bytes([fmt[14], fmt[15]]));
            return if tag != 1 || bits != 16 {
                Some(format!("{bits}-bit WAV can't be played on the deck (16-bit PCM only)"))
            } else if !(1..=2).contains(&chans) {
                Some(format!("{chans}-channel WAV can't be played on the deck"))
            } else {
                None
            };
        }
        std::io::Seek::seek(&mut f, std::io::SeekFrom::Current((size + (size & 1)) as i64)).ok()?;
    }
}

/// The system drive (Windows: %SystemDrive%, macOS: / and its system volumes). Never an export target.
fn is_system(mount: &Path) -> bool {
    if cfg!(windows) {
        let sys = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into());
        mount.to_string_lossy().trim_end_matches('\\').eq_ignore_ascii_case(&sys)
    } else {
        let m = mount.to_string_lossy();
        m == "/" || m.starts_with("/System/") || m.starts_with("/private/") || m.starts_with("/dev")
    }
}

/// The deck's SD/USB stack (FatFs) reads FAT32 and exFAT only.
fn deck_filesystem_problem(fs: &str) -> Option<String> {
    match fs.to_ascii_lowercase().as_str() {
        "fat32" | "fat" | "fat16" | "vfat" | "msdos" | "exfat" => None,
        _ => Some(format!("{fs} drive: the deck reads FAT32 and exFAT only. Format it as exFAT first (this erases it).")),
    }
}

/// If `root` holds a rekordbox library DKPRP (formerly Pocket Prep) didn't write, why we think so. Ours means
/// POCKETDECK/export.json says Pocket Prep wrote it and its recorded hash still matches
/// export.pdb (exports from before the hash was recorded count as ours). Anything else (a
/// rekordbox export, or one rekordbox changed after us) must not be overwritten.
pub fn foreign_library(root: &Path) -> Option<String> {
    let pdb = root.join("PIONEER/rekordbox/export.pdb");
    if !pdb.exists() {
        return None;
    }
    let ours: Option<Value> = std::fs::read(root.join("POCKETDECK/export.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .filter(|j: &Value| j["app"] == "Pocket Prep");   // internal marker: keep, or every card we wrote looks foreign
    let Some(ours) = ours else {
        return Some("This drive already has a rekordbox library that DKPRP didn't write.".into());
    };
    let Some(hash) = ours["pdb_blake3"].as_str() else { return None };
    match std::fs::read(&pdb) {
        Ok(b) if blake3::hash(&b).to_hex().as_str() == hash => None,
        Ok(_) => Some("This drive's rekordbox library was changed by another program after DKPRP wrote it.".into()),
        Err(e) => Some(format!("Can't read this drive's rekordbox library ({e}).")),
    }
}

/// Drives to offer for export: removable ones only unless `all`, and never the system drive.
pub fn list_drives(all: bool) -> Vec<Value> {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let mut out: Vec<Value> = disks.list().iter().filter(|d| !is_system(d.mount_point()) && (all || d.is_removable())).map(|d| {
        let fs = d.file_system().to_string_lossy().to_string();
        json!({
            "root": d.mount_point().to_string_lossy(), "label": d.name().to_string_lossy(), "filesystem": fs,
            "removable": d.is_removable(), "free": d.available_space(), "total": d.total_space(),
            "has_export": d.mount_point().join("PIONEER/rekordbox/export.pdb").exists(),
            "problem": deck_filesystem_problem(&fs),
        })
    }).collect();
    out.sort_by_key(|d| (!d["removable"].as_bool().unwrap_or(false), d["root"].as_str().unwrap_or("").to_string()));
    out
}

/// Why `root` can't be an export target, if it can't: the system drive, or a filesystem
/// the deck can't read. POCKET_PREP_ANY_TARGET=1 lifts this for tests/e2e.sh.
pub fn target_problem(root: &Path) -> Option<String> {
    if std::env::var_os("POCKET_PREP_ANY_TARGET").is_some() {
        return None;
    }
    let mut probe = root.to_path_buf();
    while !probe.exists() && probe.pop() {}
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let Some(d) = disks.list().iter().filter(|d| probe.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len()) else {
        return Some("Can't find the drive for that folder".into());
    };
    if is_system(d.mount_point()) {
        return Some("That's the system drive. Choose an SD card or USB stick.".into());
    }
    deck_filesystem_problem(&d.file_system().to_string_lossy())
}

fn anlz_rel(tid: u32) -> String {
    format!("PIONEER/USBANLZ/P{:03X}/{tid:08X}", (tid >> 8) & 0xFFF)
}

/// Tracks and playlists to export. None = the whole library.
fn collect(playlist_ids: Option<&[i64]>) -> Result<(Vec<Row>, Vec<Row>)> {
    let mut pls = library::playlist_tree()?;
    let Some(chosen_ids) = playlist_ids.filter(|p| !p.is_empty()) else {
        return Ok((db::query("SELECT * FROM tracks WHERE deleted=0 ORDER BY artist, title", &[])?, pls));
    };
    let id = |p: &Row, k: &str| p[k].as_i64().unwrap_or(0);
    let mut chosen = vec![];
    let mut todo = chosen_ids.to_vec();
    while let Some(p) = todo.pop() {                  // include everything inside folders
        chosen.push(p);
        todo.extend(pls.iter().filter(|x| id(x, "parent_id") == p).map(|x| id(x, "id")));
    }
    for p in chosen.clone() {                         // and the folders above them
        let mut parent = pls.iter().find(|x| id(x, "id") == p).map(|x| id(x, "parent_id")).unwrap_or(0);
        while parent != 0 && !chosen.contains(&parent) {
            chosen.push(parent);
            parent = pls.iter().find(|x| id(x, "id") == parent).map(|x| id(x, "parent_id")).unwrap_or(0);
        }
    }
    pls.retain(|p| chosen.contains(&id(p, "id")));
    let mut ids: Vec<i64> = vec![];
    for p in &pls {
        for t in library::playlist_track_ids(id(p, "id"))? {
            if !ids.contains(&t) {
                ids.push(t);
            }
        }
    }
    let tracks = ids.iter().filter_map(|t| db::one("SELECT * FROM tracks WHERE id=? AND deleted=0", &[json!(t)]).ok().flatten()).collect();
    Ok((tracks, pls))
}

fn free_space(root: &Path) -> u64 {
    let mut probe = root.to_path_buf();
    while !probe.exists() && probe.pop() {}
    let disks = sysinfo::Disks::new_with_refreshed_list();
    // The disk whose mount point is the longest prefix of the target.
    disks.list().iter().filter(|d| probe.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len()).map(|d| d.available_space()).unwrap_or(0)
}

/// The track's own file (the source of the PCM copy that goes on the drive, src/pcm.rs).
pub fn track_path(t: &Row) -> PathBuf {
    PathBuf::from(t["path"].as_str().unwrap_or(""))
}

/// The format the export writes audio in (Settings: WAV, or AIFF).
pub fn audio_format() -> pcm::Format {
    pcm::Format::from_setting(config::load_settings()["export_audio"].as_str())
}

/// Bytes the track's audio takes on the drive: 16-bit PCM of its length, or the original when that would pass 4 GB
/// (or the length isn't known yet).
fn audio_bytes(t: &Row) -> u64 {
    let pcm = pcm::bytes_for(t["duration"].as_f64().unwrap_or(0.0), t["sample_rate"].as_u64().unwrap_or(44_100) as u32);
    if pcm > 44 && pcm <= pcm::MAX_BYTES { pcm } else { std::fs::metadata(track_path(t)).map(|m| m.len()).unwrap_or_else(|_| t["file_size"].as_u64().unwrap_or(0)) }
}

/// A track too long for a 4 GB WAV / AIFF file: its original is exported instead.
fn too_long(t: &Row) -> bool {
    pcm::bytes_for(t["duration"].as_f64().unwrap_or(0.0), t["sample_rate"].as_u64().unwrap_or(44_100) as u32) > pcm::MAX_BYTES
}

/// Gain in dB that brings a track of `lufs` to the target loudness in Settings, kept within -12..+6 dB; 0 when unknown.
pub fn gain_db(lufs: Option<f64>) -> f64 {
    let target = config::setting_f64("target_lufs");
    lufs.map(|l| ((target - l).clamp(-12.0, 6.0) * 10.0).round() / 10.0).unwrap_or(0.0)
}

/// A lossy file under 192 kbps: fine in headphones, thin on a club system. Lossless files never count.
pub fn low_bitrate(t: &Row) -> Option<u64> {
    let ext = library::ext(Path::new(t["path"].as_str().unwrap_or("")));
    let lossy = matches!(ext.as_str(), "mp3" | "m4a" | "aac" | "ogg" | "opus");
    t["bitrate"].as_u64().filter(|b| lossy && *b > 0 && *b < 192)
}

/// For each track what the export would do and what to know first: the dry run behind the plan.
fn clock(ms: f64) -> String { let s = (ms / 1000.0).round() as i64; format!("{}:{:02}", s / 60, s % 60) }

fn details(tracks: &[Row], include_stems: bool) -> Vec<Value> {
    // Show automation is only heard if a target is switched on; said once per track that has lanes.
    let osc_target_on = crate::osc::card_targets().iter().any(|t| t["enabled"] == json!(true));
    tracks.iter().map(|t| {
        let tid = t["id"].as_i64().unwrap_or(0);
        let original = track_path(t);
        let mut notes: Vec<String> = vec![];
        let mut skipped = false;
        if !original.exists() {
            notes.push("The file is missing, so this track is skipped".into());
            skipped = true;
        } else if too_long(t) {
            notes.push("Too long for a WAV or AIFF file (over 4 GB), so the original file is exported".into());
        }
        if t["analysed_at"].is_null() {
            notes.push("Not analysed yet: it will be analysed during the export".into());
        }
        if include_stems && t["stems"] != "done" {
            notes.push("No stems: exported without them".into());
        }
        if t["lead_s"].as_f64().unwrap_or(0.0) > 2.0 {
            notes.push(format!("Starts with {:.0} s of near silence", t["lead_s"].as_f64().unwrap_or(0.0)));
        }
        if t["tail_s"].as_f64().unwrap_or(0.0) > 6.0 {
            notes.push(format!("Ends with {:.0} s of near silence", t["tail_s"].as_f64().unwrap_or(0.0)));
        }
        if let Some(n) = t["key_shift"].as_i64().filter(|n| *n != 0) {
            notes.push(format!("Key shift {n:+} is written for the deck"));
        }
        if let Some(c) = t["clip_pct"].as_f64().filter(|c| *c >= 0.1) {
            notes.push(format!("Clips: {c:.1} % of samples at full scale (the master, not the deck)"));
        }
        if let Some(b) = low_bitrate(t) {
            notes.push(format!("Low bitrate ({b} kbps): a lossy file this small sounds thin on a club system"));
        }
        let gain = gain_db(t["lufs"].as_f64());
        if gain.abs() >= 0.1 {
            notes.push(format!("Loudness gain {gain:+.1} dB is written for the deck"));
        }
        if let (Some(i), Some(o)) = (t["mix_in_ms"].as_f64(), t["mix_out_ms"].as_f64()) {
            notes.push(format!("Mix in at {}, out at {} (your points)", clock(i), clock(o)));
        }
        let lanes = crate::osc::lanes(tid).map(|l| l.len()).unwrap_or(0);
        if lanes > 0 {
            notes.push(format!("OSC lanes: {lanes} written for the deck{}",
                               if osc_target_on { "" } else { ", but no OSC target is switched on in Settings → OSC, so the deck sends them nowhere" }));
        }
        json!({"id": tid, "title": t["title"], "artist": t["artist"], "skipped": skipped,
               "bytes": if skipped { 0 } else { audio_bytes(t) }, "notes": notes})
    }).collect()
}

fn warnings(tracks: &[Row]) -> Vec<Value> {
    tracks.iter().filter_map(|t| {
        // The export writes 16-bit PCM, which the deck plays. Only a file too long for that goes out as it is.
        let p = track_path(t);
        (p.exists() && too_long(t)).then(|| deck_problem(&p)).flatten()
            .map(|why| json!({"track_id": t["id"], "title": t["title"], "problem": why}))
    }).collect()
}

/// What an export would copy, whether it fits, and which tracks the deck can't play.
pub fn plan(root: &str, playlist_ids: Option<&[i64]>, include_stems: bool) -> Result<Value> {
    let (tracks, pls) = collect(playlist_ids)?;
    let mut need = 0u64;
    for t in &tracks {
        need += audio_bytes(t);
        if include_stems {
            need += std::fs::metadata(stems::stem_file(t["id"].as_i64().unwrap_or(0))).map(|m| m.len()).unwrap_or(0);
        }
    }
    // Sampler kits (0.4): the kits the DJ chose go on the card whatever the track scope; their bytes count.
    let samplers = crate::sampler::plan();
    need += samplers["bytes"].as_u64().unwrap_or(0);
    let free = free_space(Path::new(root));
    // One playlist as the scope: the plan is also a set check (order, transitions, load).
    let set = match playlist_ids {
        Some([pid]) if pls.iter().any(|p| p["id"] == json!(pid) && p["is_folder"].as_i64() != Some(1)) => crate::sets::report(*pid).ok(),
        _ => None,
    };
    // Tracks an earlier export put on this card that this one won't have: the export removes them.
    let previous: Value = std::fs::read(Path::new(root).join("POCKETDECK/export.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let removes = previous["audio_files"].as_object().map_or(0, |m| m.keys()
        .filter(|id| !tracks.iter().any(|t| t["id"].as_i64().is_some_and(|tid| tid.to_string() == **id))).count());
    Ok(json!({
        "set": set,
        "tracks": tracks.len(), "playlists": pls.len(), "bytes": need, "free": free, "fits": (need as f64) < free as f64 * 0.98,
        "unanalysed": tracks.iter().filter(|t| t["analysed_at"].is_null()).count(),
        "with_stems": tracks.iter().filter(|t| t["stems"] == "done").count(), "removes": removes, "samplers": samplers,
        "warnings": warnings(&tracks), "details": details(&tracks, include_stems), "target_problem": target_problem(Path::new(root)),
        "foreign_library": foreign_library(Path::new(root)),
    }))
}

fn copy_if_changed(src: &Path, dst: &Path) -> Result<bool> {
    let (sm, dm) = (std::fs::metadata(src)?, std::fs::metadata(dst).ok());
    if dm.is_some_and(|d| d.len() == sm.len()) {
        return Ok(false);
    }
    std::fs::create_dir_all(dst.parent().unwrap())?;
    let tmp = dst.with_extension("part");
    std::fs::copy(src, &tmp)?;
    std::fs::rename(&tmp, dst)?;
    Ok(true)
}

/// What the export wrote for one track, for the read-back check.
struct Written {
    tid: i64,
    card_path: String,
    title: String,
    /// The audio file on the card and the size written for it in export.pdb and the hints file.
    dst: PathBuf,
    bytes: u64,
    anlz: PathBuf,
    hints: PathBuf,
    stems: Option<(PathBuf, PathBuf)>,
}

/// PQTZ beats from a contract-0.1 grid object: (beat number 1..beats_per_bar, `floor(1000 t + 0.5)` ms, local tempo),
/// the times from the shared code (`pulse_grid_beat_times`), so the PQTZ matches the sidecar by construction (0.1 §5).
fn pqtz_beats(grid: &str) -> Option<Vec<(u16, u32, f64)>> {
    let g: Value = serde_json::from_str(grid).ok()?;
    let times = crate::pulse_grid::beat_times(grid)?;
    let (down, bpb) = (g["downbeat_beat"].as_i64()?, g["beats_per_bar"].as_i64().filter(|b| *b >= 2)?);
    let bpm = g["target_bpm"].as_f64()?;
    Some(times.iter().enumerate().map(|(i, t)| (((i as i64 - down).rem_euclid(bpb) + 1) as u16, (1000.0 * t + 0.5).floor() as u32, bpm)).collect())
}

/// Read the card back after writing it: every audio file is there at its source size, every ANLZ file
/// parses with rekordcrate (an independent parser), every hints file is JSON, every stems file matches, and
/// export.pdb opens with the number of tracks we wrote. "Find it at home, not in the booth." Returns
/// `{files, problems: [..]}`; an empty `problems` is a checked card.
fn validate(root: &Path, written: &[Written], n_tracks: usize) -> Value {
    use binrw::BinRead;
    use fallible_iterator::FallibleIterator;
    use rekordcrate::anlz::ANLZ;
    use rekordcrate::pdb::io::Database as Reader;
    use rekordcrate::pdb::{DatabaseType, Track};
    let mut problems: Vec<String> = vec![];
    let mut files = 0usize;
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    let same_size = |a: &Path, b: &Path, what: &str, title: &str| -> Option<String> {
        match (size(a), size(b)) {
            (Some(x), Some(y)) if x == y => None,
            (_, None) => Some(format!("{title}: the {what} is missing from the card")),
            (Some(x), Some(y)) => Some(format!("{title}: the {what} on the card is {y} bytes, the source {x}")),
            (None, _) => None,
        }
    };
    for w in written {
        files += 1;
        match size(&w.dst) {
            Some(n) if n == w.bytes => {}
            Some(n) => problems.push(format!("{}: the audio file on the card is {n} bytes, {} were written", w.title, w.bytes)),
            None => problems.push(format!("{}: the audio file is missing from the card", w.title)),
        }
        if let Some((a, b)) = &w.stems { files += 1; problems.extend(same_size(a, b, "stems file", &w.title)); }
        for name in ["ANLZ0000.DAT", "ANLZ0000.EXT"] {
            files += 1;
            match std::fs::read(w.anlz.join(name)) {
                Ok(bytes) => if ANLZ::read(&mut std::io::Cursor::new(&bytes)).is_err() { problems.push(format!("{}: {name} doesn't parse", w.title)); },
                Err(_) => problems.push(format!("{}: {name} is missing", w.title)),
            }
        }
        files += 1;
        if std::fs::read_to_string(&w.hints).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).is_none() {
            problems.push(format!("{}: the hints file isn't valid JSON", w.title));
        }
    }
    files += 1;
    match std::fs::read(root.join("PIONEER/rekordbox/export.pdb")) {
        Ok(bytes) => match Reader::open_non_persistent(std::io::Cursor::new(bytes.as_slice()), DatabaseType::Plain) {
            Ok(mut r) => match r.iter_rows::<Track>().and_then(|it| it.count()) {
                Ok(n) if n == n_tracks => {}
                Ok(n) => problems.push(format!("export.pdb lists {n} tracks, {n_tracks} were written")),
                Err(e) => problems.push(format!("export.pdb: the track table doesn't read back ({e})")),
            },
            Err(e) => problems.push(format!("export.pdb doesn't open ({e})")),
        },
        Err(_) => problems.push("export.pdb is missing".into()),
    }
    files += 1;
    if std::fs::read_to_string(root.join("POCKETDECK/stems.json")).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).is_none() {
        problems.push("POCKETDECK/stems.json isn't valid JSON".into());
    }
    json!({"files": files, "problems": problems})
}

pub fn export(root: &str, playlist_ids: Option<&[i64]>, include_stems: bool,
              progress: &dyn Fn(f64, &str), cancel: &dyn Fn() -> bool) -> Result<Value> {
    if let Some(why) = target_problem(Path::new(root)) {
        return Err(anyhow!(why));
    }
    export_to(root, playlist_ids, include_stems, progress, cancel)
}

/// The export itself, without the target-drive check (tests write to a temp folder).
pub(crate) fn export_to(root: &str, playlist_ids: Option<&[i64]>, include_stems: bool,
             progress: &dyn Fn(f64, &str), cancel: &dyn Fn() -> bool) -> Result<Value> {
    let root = PathBuf::from(root);
    // Before anything is written: never overwrite a rekordbox library someone else made.
    if let Some(why) = foreign_library(&root) {
        return Err(anyhow!("{why} DKPRP won't overwrite it. Use another drive, or move that library first."));
    }
    std::fs::create_dir_all(&root)?;
    let (tracks, pls) = collect(playlist_ids)?;
    if tracks.is_empty() {
        return Err(anyhow!("Nothing to export"));
    }
    let p = plan(&root.to_string_lossy(), playlist_ids, include_stems)?;
    if p["fits"] != json!(true) {
        return Err(anyhow!("Not enough space: needs {:.1} GB, {:.1} GB free",
                           p["bytes"].as_f64().unwrap_or(0.0) / 1e9, p["free"].as_f64().unwrap_or(0.0) / 1e9));
    }

    let mut database = pdb::Database::new();
    // name -> (id, artist id for albums), in first-seen order
    let mut names: HashMap<&str, Vec<(String, u32, u32)>> = ["artist", "album", "genre", "key"].iter().map(|k| (*k, vec![])).collect();
    let mut name_id = |kind: &'static str, value: Option<&str>, artist: u32| -> u32 {
        let Some(v) = value.filter(|v| !v.is_empty()) else { return 0 };
        let table = names.get_mut(kind).unwrap();
        if let Some(e) = table.iter().find(|e| e.0 == v) {
            return e.1;
        }
        let id = table.len() as u32 + 1;
        table.push((v.to_string(), id, artist));
        id
    };

    let mut stem_manifest = Map::new();
    let (mut copied, mut skipped) = (0, 0);
    let art_dir = root.join("PIONEER/Artwork/00001");
    let mut artwork_rows = vec![];
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    let mut exported = vec![];
    let mut written: Vec<Written> = vec![];
    let mut grids: Vec<i64> = vec![];   // tracks whose grid sidecar this export wrote
    // Tracks skipped because their file is missing: their copy from an earlier export stays (remove_stale).
    let mut kept: Vec<i64> = vec![];
    let jog_art = config::load_settings().get("export_jog_art").and_then(Value::as_bool).unwrap_or(false);
    let mut sidecars: Vec<String> = vec![];   // waveform sidecars and jog covers this export wrote or kept
    let mut osc_index = Map::new();
    let format = audio_format();
    let mut used_paths: std::collections::HashSet<String> = Default::default();

    for (n, t) in tracks.iter().enumerate() {
        if cancel() {
            return Err(anyhow!("cancelled"));
        }
        let tid = t["id"].as_i64().unwrap_or(0);
        let s = |k: &str| t[k].as_str().map(str::to_string);
        progress(0.9 * n as f64 / tracks.len() as f64, &format!("{} – {}", s("artist").unwrap_or_default(), s("title").unwrap_or_default()));
        let src = track_path(t);
        if !src.exists() {
            skipped += 1;
            kept.push(tid);
            continue;
        }
        let a = match analysis::load_analysis(tid) {
            Some(a) => a,
            None => analysis::analyse(tid, &|_, _| {})?,
        };
        let t = db::track(tid)?.unwrap_or_else(|| t.clone());
        let s = |k: &str| t[k].as_str().map(str::to_string);

        // 1. Audio file: 16-bit PCM (WAV or AIFF, src/pcm.rs) made from the decode the analysis used, so the grid
        //    and cues sit on the same samples. A file too long for PCM (over 4 GB) is copied as it is.
        let stem = src.file_stem().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| tid.to_string());
        let folder = format!("Contents/{}/{}", safe(s("artist").as_deref(), "Unknown Artist"), safe(s("album").as_deref(), "Unknown Album"));
        let name_for = |ext: &str| {
            let rel = format!("{folder}/{}", safe(Some(&format!("{stem}.{ext}")), &format!("{tid}.{ext}")));
            // Two tracks whose files differ only in their ending ("x.mp3", "x.flac") would both become "x.wav".
            if used_paths.contains(&rel.to_lowercase()) { format!("{folder}/{}", safe(Some(&format!("{stem} ({tid}).{ext}")), &format!("{tid}.{ext}"))) } else { rel }
        };
        let mut rel_audio = name_for(format.ext());
        let mut dst = root.join(&rel_audio);
        let newer = |a: &Path, b: &Path| matches!((std::fs::metadata(a).and_then(|m| m.modified()), std::fs::metadata(b).and_then(|m| m.modified())), (Ok(x), Ok(y)) if x >= y);
        let tag = |k: &str| s(k).unwrap_or_default();
        let tags = [("TIT2", tag("title")), ("TPE1", tag("artist")), ("TALB", tag("album")), ("TCON", tag("genre")),
                    ("TKEY", tag("musical_key")), ("TBPM", t["bpm"].as_f64().map(|b| format!("{b:.2}")).unwrap_or_default()),
                    ("TYER", t["year"].as_i64().filter(|y| *y > 0).map(|y| y.to_string()).unwrap_or_default())];
        // Already there from an earlier export (and the source hasn't changed since): not made again.
        let made = match pcm::rate_of(&dst).filter(|_| newer(&dst, &src)) {
            Some(rate) => Ok(pcm::Exported { rate, bytes: std::fs::metadata(&dst)?.len() }),
            None => pcm::export(&src, &dst, format, &tags).inspect(|_| copied += 1),
        };
        let (out_rate, out_bytes, pcm_made) = match made {
            Ok(e) => (e.rate, e.bytes, true),
            Err(e) if e.to_string().contains("too long") => {
                rel_audio = name_for(&library::ext(&src));
                dst = root.join(&rel_audio);
                if copy_if_changed(&src, &dst)? {
                    copied += 1;
                }
                (0, std::fs::metadata(&src)?.len(), false)
            }
            Err(e) => return Err(e),
        };
        used_paths.insert(rel_audio.to_lowercase());
        let audio_path = format!("/{rel_audio}");

        // 2. Analysis files. The beat grid: as contract 0.1's sidecar when the track has a steady grid, and the PQTZ beats
        //    from that same object (`pulse_grid_beat_times`, floor(1000 t + 0.5) ms, 0.1 §5 R3), so the two match; a
        //    track without one keeps the PQTZ as before and gets no sidecar.
        let audio_bytes = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        let grid_json = crate::grid::stick_json(tid, &audio_path, audio_bytes);
        let beats = grid_json.as_deref().and_then(pqtz_beats).unwrap_or_else(|| analysis::beats_from_grid(&analysis::user_grid(&a, &t)));
        let cue_rows = library::cues(tid)?;
        let cue = |q: &Row| anlz::Cue { start_ms: q["start_ms"].as_u64().unwrap_or(0) as u32,
                                        end_ms: q["end_ms"].as_u64().map(|v| v as u32), hot: q["slot"].as_u64().unwrap_or(0) as u32 };
        let ta = anlz::TrackAnalysis {
            path: audio_path.clone(), beats,
            pwav: analysis::waveform_bytes(&a, "pwav"), pwv2: analysis::waveform_bytes(&a, "pwv2"),
            pwv3: analysis::waveform_bytes(&a, "pwv3"), pwv4: analysis::waveform_bytes(&a, "pwv4"),
            pwv5: analysis::waveform_bytes(&a, "pwv5"),
            hot_cues: cue_rows.iter().filter(|q| (1..=8).contains(&q["slot"].as_i64().unwrap_or(0))).map(cue).collect(),
            memory_cues: cue_rows.iter().filter(|q| q["slot"].as_i64() == Some(0)).map(cue).collect(),
        };
        let adir = root.join(anlz_rel(tid as u32));
        std::fs::create_dir_all(&adir)?;
        std::fs::write(adir.join("ANLZ0000.DAT"), anlz::build_dat(&ta))?;
        std::fs::write(adir.join("ANLZ0000.EXT"), anlz::build_ext(&ta))?;

        // 3. Artwork (80 px and 240 px, as rekordbox writes them)
        let mut art_id = 0;
        if let Some(img) = s("artwork").and_then(|p| image::open(p).ok()) {
            std::fs::create_dir_all(&art_dir)?;
            for (suffix, size) in [("", 80), ("_m", 240)] {
                library::save_jpeg(&img.thumbnail(size, size).to_rgb8(), &art_dir.join(format!("a{tid}{suffix}.jpg")), 85)?;
            }
            art_id = artwork_rows.len() as u32 + 1;
            artwork_rows.push((art_id, format!("/PIONEER/Artwork/00001/a{tid}.jpg")));
        }

        // 4. Database row: rate, bit depth, bitrate and size of the file on the card
        let (rate, bitrate, depth) = if pcm_made {
            (out_rate, out_rate * 32 / 1000, 16)
        } else {
            let tags = library::read_tags(&src);
            (tags.sample_rate.unwrap_or(t["sample_rate"].as_u64().unwrap_or(0) as u32), tags.bitrate.unwrap_or(0),
             lofty::read_from_path(&src).ok().and_then(|f| lofty::prelude::AudioFile::properties(&f).bit_depth()).unwrap_or(16) as u32)
        };
        let artist_id = name_id("artist", s("artist").as_deref(), 0);
        let added = t["added_at"].as_f64().and_then(|v| chrono::DateTime::from_timestamp(v as i64, 0))
            .map(|d| d.with_timezone(&chrono::Local).format("%Y-%m-%d").to_string()).unwrap_or_else(|| today.clone());
        let num = |k: &str| t[k].as_f64().unwrap_or(0.0);
        let row = pdb::TrackRow {
            id: tid as u32, title: s("title").unwrap_or_default(), file_path: audio_path.clone(),
            filename: dst.file_name().unwrap().to_string_lossy().to_string(), anlz_path: format!("/{}/ANLZ0000.DAT", anlz_rel(tid as u32)),
            artist_id, album_id: name_id("album", s("album").as_deref(), artist_id),
            genre_id: name_id("genre", s("genre").as_deref(), 0), key_id: name_id("key", s("musical_key").as_deref(), 0),
            artwork_id: art_id, color_id: num("color") as u8, bpm: num("bpm"),
            duration_s: (a["duration_ms"].as_f64().unwrap_or(num("duration") * 1000.0) / 1000.0).round() as u16,
            sample_rate: rate, bitrate, file_size: out_bytes as u32,
            sample_depth: depth as u16, year: num("year") as u16, rating: num("rating") as u8,
            track_number: num("track_number") as u32, comment: s("comment").unwrap_or_default(),
            date_added: added, analyze_date: today.clone(), file_type: file_type(&library::ext(&dst)),
        };
        database.add(pdb::T_TRACKS, pdb::track_row(&row, n));
        exported.push(tid);
        let mut w = Written { tid, card_path: audio_path.clone(), title: s("title").unwrap_or_default(), dst: dst.clone(), bytes: out_bytes, anlz: adir.clone(), hints: PathBuf::new(), stems: None };

        // 5. Pocket Deck extras: stems and phrase data
        let ext_id = format!("{tid:08X}");
        let sf = stems::stem_file(tid);
        if include_stems && sf.exists() {
            let rel = format!("POCKETDECK/STEMS/{ext_id}.flac");
            copy_if_changed(&sf, &root.join(&rel))?;
            w.stems = Some((sf.clone(), root.join(&rel)));
            let _ = std::fs::remove_file(root.join(format!("POCKETDECK/STEMS/{ext_id}.wav")));   // format 2 leftover
            stem_manifest.insert(audio_path.clone(), json!({
                "file": format!("/{rel}"), "format": "flac", "sample_rate": stems::RATE, "channels": stems::CHANNELS,
                "frames": stems::stem_frames(tid)?, "seek_interval_frames": stems::SEEK_FRAMES, "order": stems::STEM_NAMES}));
        }
        let extra = root.join("POCKETDECK/analysis");
        std::fs::create_dir_all(&extra)?;
        w.hints = extra.join(format!("{ext_id}.json"));
        written.push(w);
        let mut hints = json!({
            // The audio file on the card these hints belong to, and its size (contract 0.2 rule 5).
            "file_path": audio_path, "file_size": audio_bytes, "bpm": a["bpm"], "key": a["key"], "camelot": a["camelot"],
            // Beats per bar (3 or 4 from the analysis, or the DJ's choice): the PQTZ beat numbers run 1..this.
            "beats_per_bar": analysis::user_grid(&a, &t)["beats_per_bar"],
            "energy": a["energy"], "phrases": a["phrases"],
            // Semitones the deck shifts the key by while playing this file (see docs/DECK_KEY_SHIFT.md).
            "key_shift": t["key_shift"].as_i64().unwrap_or(0),
            // Loudness the deck can level to: measured LUFS, and the gain (dB) that reaches the target in Settings.
            "loudness_lufs": t["lufs"], "gain_db": gain_db(t["lufs"].as_f64()),
            // Where the sound starts and ends, so an autopilot mix doesn't wait for dead air at the end.
            "audible_start_ms": (t["lead_s"].as_f64().unwrap_or(0.0) * 1000.0).round(),
            "audible_end_ms": (a["duration_ms"].as_f64().unwrap_or(0.0) - t["tail_s"].as_f64().unwrap_or(0.0) * 1000.0).max(0.0).round(),
            // Where to mix in and out: the DJ's points, else the analysed ones (the autopilot prefers these to audible_*).
            "mix_in_ms": t["mix_in_ms"].as_f64().or(a["mix_in_ms"].as_f64()),
            "mix_out_ms": t["mix_out_ms"].as_f64().or(a["mix_out_ms"].as_f64()),
            // Names you gave cues in DKPRP (the rekordbox files have no field for them).
            "cue_labels": cue_rows.iter().filter(|q| q["label"].as_str().is_some_and(|l| !l.is_empty()))
                .map(|q| json!({"slot": q["slot"], "start_ms": q["start_ms"], "end_ms": q["end_ms"], "label": q["label"]})).collect::<Vec<_>>(),
            // Where the singing starts and the sung phrases (from the stems; null without them).
            "first_vocal_ms": t["first_vocal_ms"],
            "vocal_units": crate::vocals::load(tid).map(|v| v["units"].clone()),
            // Stems that cover only a section of the track (silence outside): [start_ms, end_ms].
            "stems_range": t["stems_range"].as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()),
            // What the separation measured (quality.rs): the deck can warn before a poor vocal stem goes on the floor.
            "stem_quality": t["stem_quality"].as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()).map(|q| q["grade"].clone())});
        // Contract 0.2's additions (version 2, `min_reader` 1: today's fields stay for old readers): who placed each cue
        // (the DJ, an import, or a rule with its name, e.g. `kick_in`) and the vocal activity. Checked by suggest.rs.
        let rest = hints.to_string().len();
        for (k, v) in crate::suggest::analysis_additions(tid, rest)?.as_object().into_iter().flatten() {
            hints[k] = v.clone();
        }
        std::fs::write(extra.join(format!("{ext_id}.json")), hints.to_string())?;
        if let Some(g) = &grid_json {
            std::fs::create_dir_all(root.join("POCKETDECK/grid"))?;
            std::fs::write(root.join(format!("POCKETDECK/grid/{ext_id}.json")), g)?;
            grids.push(tid);
        }

        // 5b. The waveform sidecar on the track's grid (the DJ's nudge included): kept when the card already has one for
        //     this file on this grid, otherwise measured from the audio. A track that can't be decoded gets none (the deck
        //     measures it itself, as without POCKETDECK/).
        let g = analysis::user_grid(&a, &t);
        let (fb, spb) = (g["first_beat_ms"].as_f64().unwrap_or(0.0) / 1000.0, g["period_ms"].as_f64().unwrap_or(0.0) / 1000.0);
        let audio_bytes = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        let rel = format!("POCKETDECK/wave/{ext_id}.dkw");
        let fresh = std::fs::read(root.join(&rel)).is_ok_and(|old| wave::still_valid(&old, fb, spb, audio_bytes));
        if fresh {
            sidecars.push(rel);
        } else if let Some(f) = clubcraft_audio::decode::decode_native(&src).ok()
            .and_then(|au| wave::build(&au.left, &au.right, au.sample_rate, fb, spb, audio_bytes)) {
            std::fs::create_dir_all(root.join("POCKETDECK/wave"))?;
            std::fs::write(root.join(&rel), f)?;
            sidecars.push(rel);
        }
        // 5c. The jog display's cover, when asked for (Settings).
        if jog_art {
            if let Some(img) = s("artwork").and_then(|p| image::open(p).ok()) {
                let rel = format!("POCKETDECK/art/{ext_id}.jpg");
                std::fs::create_dir_all(root.join("POCKETDECK/art"))?;
                library::save_jpeg(&wave::jog_art(&img), &root.join(&rel), 85)?;
                sidecars.push(rel);
            }
        }

        // 6. Show automation: the track's OSC lanes (docs/OSC.md section 1), only when it has some.
        let lanes = crate::osc::lanes(tid)?;
        if !lanes.is_empty() {
            let rel = format!("POCKETDECK/osc/{ext_id}.json");
            std::fs::create_dir_all(root.join("POCKETDECK/osc"))?;
            let file = crate::osc::lane_file(&audio_path, a["duration_ms"].as_f64().unwrap_or(0.0), &lanes);
            std::fs::write(root.join(&rel), serde_json::to_string(&file)?)?;
            osc_index.insert(audio_path.clone(), json!(format!("/{rel}")));
        }
    }

    // Name tables
    for (i, (name, id, _)) in names["artist"].iter().enumerate() {
        database.add(pdb::T_ARTISTS, pdb::artist_row(*id, name, i));
    }
    for (i, (name, id, artist)) in names["album"].iter().enumerate() {
        database.add(pdb::T_ALBUMS, pdb::album_row(*id, name, *artist, i));
    }
    for (name, id, _) in &names["genre"] {
        database.add(pdb::T_GENRES, pdb::simple_name_row(*id, name));
    }
    for (name, id, _) in &names["key"] {
        database.add(pdb::T_KEYS, pdb::key_row(*id, name));
    }
    for (id, path) in &artwork_rows {
        database.add(pdb::T_ARTWORK, pdb::artwork_row(*id, path));
    }

    // Playlists
    for pl in &pls {
        let pid = pl["id"].as_i64().unwrap_or(0);
        let folder = pl["is_folder"].as_i64() == Some(1);
        database.add(pdb::T_PLAYLIST_TREE, pdb::playlist_tree_row(pid as u32, pl["parent_id"].as_i64().unwrap_or(0) as u32,
                                                                  pl["sort"].as_i64().unwrap_or(0) as u32, pl["name"].as_str().unwrap_or(""), folder));
        if !folder {
            for (i, t) in library::playlist_track_ids(pid)?.iter().filter(|t| exported.contains(t)).enumerate() {
                database.add(pdb::T_PLAYLIST_ENTRIES, pdb::playlist_entry_row(i as u32 + 1, *t as u32, pid as u32));
            }
        }
    }

    // Sets: every exported playlist as the order it plays in, with the windows between tracks.
    let sets_dir = root.join("POCKETDECK/sets");
    std::fs::create_dir_all(&sets_dir)?;
    for pl in pls.iter().filter(|p| p["is_folder"].as_i64() != Some(1)) {
        let pid = pl["id"].as_i64().unwrap_or(0);
        let card_path = |tid: i64| written.iter().find(|w| w.tid == tid).map(|w| w.card_path.clone());
        std::fs::write(sets_dir.join(format!("{pid}.json")), serde_json::to_string_pretty(&crate::sets::card_json(pid, &card_path)?)?)?;
    }

    progress(0.95, "Writing database");
    let out = root.join("PIONEER/rekordbox");
    std::fs::create_dir_all(&out)?;
    let tmp = out.join("export.pdb.tmp");
    let pdb_bytes = database.write()?;
    std::fs::write(&tmp, &pdb_bytes)?;
    std::fs::rename(&tmp, out.join("export.pdb"))?;            // never leave a half-written database
    let pd = root.join("POCKETDECK");
    std::fs::create_dir_all(&pd)?;
    let n_stems = stem_manifest.len();
    crate::midi::copy_to_card(&pd)?;
    std::fs::write(pd.join("stems.json"), serde_json::to_string_pretty(&json!({"version": 3, "tracks": stem_manifest}))?)?;
    // The OSC index and the targets from Settings → OSC, so the deck needs no OSC setup of its own. remove_stale reads
    // it to keep the lane files it names and remove the rest of POCKETDECK/osc.
    std::fs::write(pd.join("osc.json"), serde_json::to_string_pretty(&json!({
        "version": 1, "targets": crate::osc::card_targets(), "tracks": osc_index}))?)?;
    // Sampler kits (0.4): the kits the DJ chose, with their samples. Written before remove_stale, which keeps exactly these.
    progress(0.96, "Writing sampler kits");
    let (sampler_files, sampler_problems) = crate::sampler::write_card(&root)?;
    let n_kits = sampler_files.iter().filter(|f| f.ends_with(".json") && !f.ends_with("index.json")).count();
    // Everything that names files on the card (stems.json above, any other index) is written before this point:
    // remove_stale keeps only what this export wrote or those indexes point at.
    progress(0.97, "Removing what is no longer exported");
    let mut audio_files: Map<String, Value> = written.iter()
        .map(|w| (w.tid.to_string(), json!(w.card_path.trim_start_matches('/')))).collect();
    let mut keep: Vec<String> = audio_files.values().filter_map(|v| v.as_str().map(str::to_string)).collect();
    keep.extend(exported.iter().map(|t| anlz_rel(*t as u32)));
    keep.extend(exported.iter().map(|t| format!("POCKETDECK/analysis/{t:08X}.json")));
    keep.extend(grids.iter().map(|t| format!("POCKETDECK/grid/{t:08X}.json")));
    keep.extend(artwork_rows.iter().flat_map(|(_, p)| [p.trim_start_matches('/').to_string(), p.trim_start_matches('/').replace(".jpg", "_m.jpg")]));
    keep.extend(stem_manifest.values().filter_map(|v| v["file"].as_str().map(|f| f.trim_start_matches('/').to_string())));
    keep.extend(pls.iter().filter(|p| p["is_folder"].as_i64() != Some(1)).map(|p| format!("POCKETDECK/sets/{}.json", p["id"].as_i64().unwrap_or(0))));
    keep.extend(sampler_files);                                    // Sampler kits (0.4)
    keep.extend(sidecars);
    let removed = remove_stale(&root, &keep, &kept, &mut audio_files);
    let warn = warnings(&tracks);
    progress(0.98, "Reading the card back");
    let check = validate(&root, &written, exported.len());
    let summary = json!({
        "check": check,
        "app": "Pocket Prep", "version": env!("CARGO_PKG_VERSION"),
        "exported_at": chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "tracks": tracks.len() - skipped, "playlists": pls.len(), "copied": copied,
        "missing_files": skipped, "stems": n_stems, "warnings": warn, "removed": removed,
        "samplers": n_kits, "sampler_problems": sampler_problems,  // Sampler kits (0.4)
        // Lets the next export tell whether export.pdb is still ours (see foreign_library).
        "pdb_blake3": blake3::hash(&pdb_bytes).to_hex().to_string(), "pdb_size": pdb_bytes.len(),
        // Track id -> its audio file on the card, so the next export can remove copies it no longer writes.
        "audio_files": audio_files});
    std::fs::write(pd.join("export.json"), serde_json::to_string_pretty(&summary)?)?;
    progress(1.0, "Done");
    Ok(summary)
}

/// The track id in a file or folder name DKPRP gives per track: `0000002A`, `0000002A.json`,
/// `0000002A.flac` (8 hex digits), or artwork `a42.jpg` / `a42_m.jpg` (decimal). None for anything else.
fn id_in_name(name: &str) -> Option<i64> {
    let stem = name.split('.').next().unwrap_or("");
    if let Some(dec) = stem.strip_prefix('a') {
        return dec.trim_end_matches("_m").parse().ok();
    }
    (stem.len() == 8).then(|| i64::from_str_radix(stem, 16).ok()).flatten()
}

/// Remove what earlier exports left on the card that this export no longer writes: tracks removed
/// from the library or left out of this export, the old copy after an artist or album rename, stems
/// and artwork no longer exported, sets of deleted playlists, lane files no index points at, and sampler
/// kits and samples no longer in the library.
/// Otherwise the deck, which finds tracks by scanning the card, would still show them.
///
/// Only DKPRP's own files go. The card is ours (export_to checks foreign_library first). Per-track
/// files are removed only from the folders DKPRP alone writes, and only when named by a track id
/// (sets: by a playlist id). Audio under Contents/ is removed only when the previous export.json
/// lists it as DKPRP's copy, so cards from before this change keep their old audio until removed by
/// hand. Tracks skipped because their file is missing (`kept`) keep everything, and their audio entry
/// is carried into `audio_files`. `keep` = every relative path this export wrote.
/// Returns how many files and folders were removed.
fn remove_stale(root: &Path, keep: &[String], kept: &[i64], audio_files: &mut Map<String, Value>) -> usize {
    let key = |p: &str| p.trim_start_matches('/').replace('\\', "/").to_lowercase();   // FAT and exFAT ignore case
    let mut keep: std::collections::HashSet<String> = keep.iter().map(|p| key(p)).collect();
    // Lane files: whatever the OSC index just written points at (docs/OSC.md).
    let osc_index: Value = std::fs::read(root.join("POCKETDECK/osc.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    keep.extend(osc_index["tracks"].as_object().into_iter().flatten().filter_map(|(_, f)| f.as_str().map(key)));
    let mut removed = 0;

    // 1. Audio the previous export copied (its export.json), unless this export wrote the same file.
    let previous: Value = std::fs::read(root.join("POCKETDECK/export.json")).ok()
        .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    for (tid, path) in previous["audio_files"].as_object().into_iter().flatten() {
        let Some(rel) = path.as_str() else { continue };
        if tid.parse().is_ok_and(|t: i64| kept.contains(&t)) {
            audio_files.entry(tid.clone()).or_insert_with(|| path.clone());
            continue;
        }
        let safe = rel.starts_with("Contents/") && !rel.split('/').any(|c| c == ".." || c.is_empty());
        if !safe || keep.contains(&key(rel)) {
            continue;
        }
        let file = root.join(rel);
        if std::fs::remove_file(&file).is_ok() {
            removed += 1;
            // Then the album and artist folders, if that left them empty (remove_dir fails otherwise).
            let contents = root.join("Contents");
            let mut dir = file.parent().map(Path::to_path_buf);
            while let Some(d) = dir.filter(|d| d.starts_with(&contents) && *d != contents) {
                if std::fs::remove_dir(&d).is_err() { break }
                dir = d.parent().map(Path::to_path_buf);
            }
        }
    }

    // 2. Per-track (and per-playlist) files in DKPRP's own folders.
    let mut sweep = |dir: &str, id: &dyn Fn(&str) -> Option<i64>, kept: &[i64]| {
        for e in std::fs::read_dir(root.join(dir)).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(n) = id(&name) else { continue };
            if kept.contains(&n) || keep.contains(&key(&format!("{dir}/{name}"))) {
                continue;
            }
            let p = e.path();
            let gone = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
            removed += gone.is_ok() as usize;
        }
    };
    for dir in ["POCKETDECK/analysis", "POCKETDECK/grid", "POCKETDECK/wave", "POCKETDECK/art", "POCKETDECK/STEMS", "POCKETDECK/osc", "PIONEER/Artwork/00001"] {
        sweep(dir, &id_in_name, kept);
    }
    let playlist_id = |name: &str| name.strip_suffix(".json").and_then(|n| n.parse().ok());
    sweep("POCKETDECK/sets", &playlist_id, &[]);
    let anlz_groups: Vec<String> = std::fs::read_dir(root.join("PIONEER/USBANLZ")).into_iter().flatten().flatten()
        .map(|e| format!("PIONEER/USBANLZ/{}", e.file_name().to_string_lossy())).collect();
    for group in &anlz_groups {
        sweep(group, &id_in_name, kept);
        let _ = std::fs::remove_dir(root.join(group));   // only if it is empty now
    }
    // Sampler kits (0.4): only files named like kit ids (k<hex>.json) or samples (<sha1>.wav) that this export didn't
    // write; index.json is always rewritten, and nothing else in POCKETDECK/samplers is touched.
    for (dir, ours) in [("POCKETDECK/samplers", crate::sampler::is_kit_file as fn(&str) -> bool),
                        ("POCKETDECK/samplers/samples", crate::sampler::is_sample_file)] {
        for e in std::fs::read_dir(root.join(dir)).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if e.path().is_file() && ours(&name) && !keep.contains(&key(&format!("{dir}/{name}"))) {
                removed += std::fs::remove_file(e.path()).is_ok() as usize;
            }
        }
    }
    removed
}

/// The cues on an exported card per track title: (hot cues, memory cues) as (hot cue number, ms, loop end ms),
/// read with rekordcrate (import.rs's library test checks imported cues reach the stick).
#[cfg(test)]
pub(crate) fn read_back_cues(card: &Path) -> Result<HashMap<String, (Vec<(u32, u32, Option<u32>)>, Vec<(u32, u32, Option<u32>)>)>> {
    use binrw::BinRead;
    use fallible_iterator::FallibleIterator;
    use rekordcrate::anlz::{Content, CueListType, ANLZ};
    use rekordcrate::pdb::io::Database as Reader;
    use rekordcrate::pdb::{DatabaseType, Track};
    let pdb = std::fs::read(card.join("PIONEER/rekordbox/export.pdb"))?;
    let mut r = Reader::open_non_persistent(std::io::Cursor::new(pdb.as_slice()), DatabaseType::Plain).map_err(|e| anyhow!("{e:?}"))?;
    let tracks: Vec<(u32, String)> = r.iter_rows::<Track>().map_err(|e| anyhow!("{e:?}"))?
        .map(|t| Ok((t.id.0, t.offsets.inner.title.clone().into_string().unwrap_or_default()))).collect().map_err(|e| anyhow!("{e:?}"))?;
    let mut out = HashMap::new();
    for (id, title) in tracks {
        let bytes = std::fs::read(card.join(anlz_rel(id)).join("ANLZ0000.DAT"))?;
        let anlz = ANLZ::read(&mut std::io::Cursor::new(&bytes)).map_err(|e| anyhow!("{e:?}"))?;
        let (mut hot, mut mem) = (vec![], vec![]);
        for s in &anlz.sections {
            if let Content::CueList(c) = &s.content {
                let list = c.cues.iter().map(|q| (q.hot_cue, q.time, Some(q.loop_time).filter(|t| *t != u32::MAX))).collect::<Vec<_>>();
                match c.list_type { CueListType::HotCues => hot = list, CueListType::MemoryCues => mem = list }
            }
        }
        out.insert(title, (hot, mem));
    }
    Ok(out)
}

/// Every track's PQTZ beats as (beat number, time in ms), read back with rekordcrate (the grid sidecar's test).
#[cfg(test)]
pub(crate) fn read_back_beats(card: &Path) -> Result<HashMap<String, Vec<(u16, u32)>>> {
    use binrw::BinRead;
    use fallible_iterator::FallibleIterator;
    use rekordcrate::anlz::{Content, ANLZ};
    use rekordcrate::pdb::io::Database as Reader;
    use rekordcrate::pdb::{DatabaseType, Track};
    let pdb = std::fs::read(card.join("PIONEER/rekordbox/export.pdb"))?;
    let mut r = Reader::open_non_persistent(std::io::Cursor::new(pdb.as_slice()), DatabaseType::Plain).map_err(|e| anyhow!("{e:?}"))?;
    let tracks: Vec<(u32, String)> = r.iter_rows::<Track>().map_err(|e| anyhow!("{e:?}"))?
        .map(|t| Ok((t.id.0, t.offsets.inner.title.clone().into_string().unwrap_or_default()))).collect().map_err(|e| anyhow!("{e:?}"))?;
    let mut out = HashMap::new();
    for (id, title) in tracks {
        let bytes = std::fs::read(card.join(anlz_rel(id)).join("ANLZ0000.DAT"))?;
        let anlz = ANLZ::read(&mut std::io::Cursor::new(&bytes)).map_err(|e| anyhow!("{e:?}"))?;
        let beats = anlz.sections.iter().find_map(|s| match &s.content {
            Content::BeatGrid(g) => Some(g.beats.iter().map(|b| (b.beat_number, b.time)).collect()),
            _ => None,
        }).unwrap_or_default();
        out.insert(title, beats);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_files_the_deck_cant_play() {
        let dir = std::env::temp_dir().join("pocketprep_deckcheck");
        std::fs::create_dir_all(&dir).unwrap();
        let wav = |bits: u16, name: &str| {
            let mut h = crate::stems::wav_header(2, 44100, 0);
            h[34..36].copy_from_slice(&bits.to_le_bytes());
            let p = dir.join(name);
            std::fs::write(&p, h).unwrap();
            p
        };
        assert!(deck_problem(&wav(16, "ok.wav")).is_none());
        assert!(deck_problem(&wav(24, "hi.wav")).unwrap().contains("24-bit"));
        assert!(deck_problem(Path::new("x.m4a")).is_some());
        assert!(deck_problem(Path::new("x.flac")).is_none());
    }
}

#[cfg(test)]
mod drive_tests {
    use super::*;

    #[test]
    fn only_fat_and_exfat_pass() {
        for ok in ["FAT32", "exFAT", "msdos", "exfat"] {
            assert!(deck_filesystem_problem(ok).is_none(), "{ok}");
        }
        for bad in ["NTFS", "apfs", "hfs", "ReFS"] {
            assert!(deck_filesystem_problem(bad).unwrap().contains("FAT32 and exFAT"), "{bad}");
        }
    }

    #[test]
    fn system_drive_is_never_a_target() {
        let sys = if cfg!(windows) { format!("{}\\", std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into())) } else { "/".into() };
        assert!(is_system(Path::new(&sys)));
        assert!(target_problem(&Path::new(&sys).join("PocketPrepTest")).unwrap().contains("system drive"));
        assert!(list_drives(true).iter().all(|d| !is_system(Path::new(d["root"].as_str().unwrap()))));
    }
}

#[cfg(test)]
mod export_tests {
    use super::*;
    use binrw::BinRead;
    use fallible_iterator::FallibleIterator;
    use rekordcrate::anlz::{Content, CueListType, ANLZ};
    use rekordcrate::pdb::io::Database as Reader;
    use rekordcrate::pdb::{DatabaseType, PlaylistEntry, PlaylistTreeNode, Track};

    /// The whole pipeline on a throwaway library: import a synthetic track, analyse it,
    /// set a hot cue, put it in a playlist, export, then read the card back with
    /// rekordcrate and follow every reference (PDB -> audio file, PDB -> ANLZ files).
    /// The only test that touches the library database (its location is process-wide).
    #[test]
    fn full_export_reads_back_with_rekordcrate() {
        let tmp = std::env::temp_dir().join(format!("pocketprep_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::env::set_var("POCKET_PREP_DATA", tmp.join("data"));
        std::fs::create_dir_all(tmp.join("music")).unwrap();
        let song = tmp.join("music").join("Testartist - Testsång.wav");
        let y = crate::testaudio::music(44100, 40.0, 128.0, 0.1, crate::testaudio::A_MINOR);
        std::fs::write(&song, crate::testaudio::wav(44100, &y)).unwrap();

        let ids = library::import_paths(&[song.to_string_lossy().to_string()]).unwrap();
        let tid = ids[0];
        analysis::analyse(tid, &|_, _| {}).unwrap();
        library::set_cues(tid, &[json!({"slot": 1, "start_ms": 1000, "label": "A"}), json!({"slot": 0, "start_ms": 5000})]).unwrap();
        let pl = library::create_playlist("Fredag", 0, false).unwrap();
        library::add_to_playlist(pl["id"].as_i64().unwrap(), &[tid]).unwrap();

        // Stems: the track itself in all four slots is enough to check the file and manifest.
        let mono: Vec<f32> = y.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        crate::stems::write_stems(&crate::stems::stem_file(tid), &std::array::from_fn(|_| (mono.clone(), mono.clone()))).unwrap();

        let card = tmp.join("card");
        let summary = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!((summary["tracks"].as_i64(), summary["stems"].as_i64()), (Some(1), Some(1)));
        // The export read its own card back and found nothing wrong.
        assert_eq!(summary["check"]["problems"], json!([]), "{}", summary["check"]);
        assert!(summary["check"]["files"].as_u64().unwrap() >= 7, "{}", summary["check"]);

        // The waveform sidecar: on the analysis grid, for the audio file on the card; the next export keeps it as it is.
        // Jog covers only when the setting is on; turned off, the next export removes them.
        let wave_file = card.join(format!("POCKETDECK/wave/{tid:08X}.dkw"));
        let side = std::fs::read(&wave_file).unwrap();
        let a = analysis::load_analysis(tid).unwrap();
        let (fb, spb) = (a["first_beat_ms"].as_f64().unwrap() / 1000.0, a["period_ms"].as_f64().unwrap() / 1000.0);
        // The audio file on the card is the export's PCM, not the source file: its size is in the hints (contract 0.2 rule 5).
        let hints: Value = serde_json::from_slice(&std::fs::read(card.join(format!("POCKETDECK/analysis/{tid:08X}.json"))).unwrap()).unwrap();
        assert!(wave::still_valid(&side, fb, spb, hints["file_size"].as_u64().unwrap()), "sidecar header");
        assert_eq!(u32::from_le_bytes(side[12..16].try_into().unwrap()), 44_100);
        let bars = u32::from_le_bytes(side[44..48].try_into().unwrap()) as f64;
        assert!((bars - 40.0 / spb * 5.0).abs() < 12.0, "{bars} bars of 1/5 beat over 40 s");
        let modified = std::fs::metadata(&wave_file).unwrap().modified().unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(std::fs::metadata(&wave_file).unwrap().modified().unwrap(), modified, "an unchanged sidecar is kept");
        assert!(!card.join("POCKETDECK/art").exists(), "no jog covers unless asked for");
        let cover = tmp.join("cover.png");
        image::RgbImage::from_pixel(500, 300, image::Rgb([10, 200, 30])).save(&cover).unwrap();
        db::tx(|c| Ok(c.execute("UPDATE tracks SET artwork=? WHERE id=?", rusqlite::params![cover.to_string_lossy(), tid])?)).unwrap();
        crate::config::save_settings(json!({"export_jog_art": true}).as_object().unwrap()).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        let jog = card.join(format!("POCKETDECK/art/{tid:08X}.jpg"));
        assert_eq!(image::open(&jog).unwrap().to_rgb8().dimensions(), (240, 240));
        crate::config::save_settings(json!({"export_jog_art": false}).as_object().unwrap()).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert!(!jog.exists(), "covers turned off are swept");
        assert!(wave_file.exists());
        db::tx(|c| Ok(c.execute("UPDATE tracks SET artwork=NULL WHERE id=?", [tid])?)).unwrap();

        // export.pdb: the track, its playlist, and the entry linking them.
        let pdb = std::fs::read(card.join("PIONEER/rekordbox/export.pdb")).unwrap();
        let mut r = Reader::open_non_persistent(std::io::Cursor::new(pdb.as_slice()), DatabaseType::Plain).unwrap();
        let tracks: Vec<(u32, String, String)> = r.iter_rows::<Track>().unwrap()
            .map(|t| Ok((t.id.0, t.offsets.inner.title.clone().into_string().unwrap(),
                         t.offsets.inner.file_path.clone().into_string().unwrap())))
            .collect().unwrap();
        assert_eq!(tracks.len(), 1);
        let (pdb_id, title, path) = &tracks[0];
        assert_eq!(title, "Testartist - Testsång");
        assert!(card.join(path.trim_start_matches('/')).exists(), "audio missing at {path}");
        // The audio is 16-bit PCM made from the source: a 16-bit source arrives sample for sample.
        let samples = |f: &Path| { let a = clubcraft_audio::decode::decode_native(f).unwrap(); (a.sample_rate, pcm::to_i16(&a.left, &a.right, true)) };
        assert!(path.ends_with("/Testartist - Testsång.wav"), "{path}");
        assert!(samples(&card.join(path.trim_start_matches('/'))) == samples(&song), "audio not sample-identical");
        let names: Vec<String> = r.iter_rows::<PlaylistTreeNode>().unwrap().map(|p| Ok(p.name.clone().into_string().unwrap())).collect().unwrap();
        assert_eq!(names, ["Fredag"]);
        assert_eq!(r.iter_rows::<PlaylistEntry>().unwrap().count().unwrap(), 1);

        // ANLZ files: path matches the PDB, beat grid at 128 BPM, our two cues.
        let adir = card.join(anlz_rel(*pdb_id));
        for name in ["ANLZ0000.DAT", "ANLZ0000.EXT"] {
            let bytes = std::fs::read(adir.join(name)).unwrap();
            let anlz = ANLZ::read(&mut std::io::Cursor::new(&bytes)).unwrap();
            for s in &anlz.sections {
                match &s.content {
                    Content::Path(p) => assert_eq!(&p.path.to_string(), path),
                    Content::BeatGrid(g) => {
                        assert!(g.beats.len() > 80, "{} beats", g.beats.len());
                        assert!(g.beats.iter().all(|b| (b.tempo as i32 - 12800).abs() <= 5));
                    }
                    Content::CueList(c) if name.ends_with("DAT") => match c.list_type {
                        CueListType::HotCues => assert_eq!(c.cues.iter().map(|q| (q.hot_cue, q.time)).collect::<Vec<_>>(), [(1, 1000)]),
                        CueListType::MemoryCues => assert_eq!(c.cues.iter().map(|q| q.time).collect::<Vec<_>>(), [5000]),
                    },
                    _ => {}
                }
            }
        }

        // A beat grid nudge (+7 ms, downbeat one beat later) reaches the card's PQTZ on the next export.
        let grid = |card: &Path| -> Vec<(u16, u32)> {
            let bytes = std::fs::read(card.join(anlz_rel(*pdb_id)).join("ANLZ0000.DAT")).unwrap();
            let anlz = ANLZ::read(&mut std::io::Cursor::new(&bytes)).unwrap();
            anlz.sections.iter().find_map(|s| match &s.content {
                Content::BeatGrid(g) => Some(g.beats.iter().map(|b| (b.beat_number, b.time)).collect()),
                _ => None,
            }).unwrap()
        };
        let before = grid(&card);
        db::update_track(tid, &json!({"grid_offset_ms": 7.0, "downbeat_shift": 1}).as_object().unwrap().clone()).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        let after = grid(&card);
        let down = |g: &[(u16, u32)]| g.iter().find(|b| b.0 == 1).unwrap().1 as i64;
        let period = (before[1].1 - before[0].1) as i64;
        assert!((after[0].1 as i64 - before[0].1 as i64 - 7).rem_euclid(period) <= 1, "{before:?} -> {after:?}");
        assert!((down(&after) - (down(&before) + 7 + period)).abs() <= 1 || (down(&after) - (down(&before) + 7 + period - 4 * period)).abs() <= 1,
                "downbeat {} -> {}", down(&before), down(&after));

        // A key shift is a hint for the deck in POCKETDECK/analysis; the rekordbox key stays as analysed.
        let key_shift = |card: &Path| -> i64 {
            let f = std::fs::read_dir(card.join("POCKETDECK/analysis")).unwrap().flatten().next().unwrap().path();
            serde_json::from_slice::<Value>(&std::fs::read(f).unwrap()).unwrap()["key_shift"].as_i64().unwrap()
        };
        assert_eq!(key_shift(&card), 0);
        for bad in [json!(13), json!(-13), json!(1.5), json!("2")] {
            assert!(db::update_track(tid, &json!({"key_shift": bad}).as_object().unwrap().clone()).is_err(), "{bad}");
        }
        db::update_track(tid, &json!({"key_shift": -3}).as_object().unwrap().clone()).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(key_shift(&card), -3);
        // The deck's hints also carry loudness gain, where the sound starts and ends, and the cue names; the plan lists
        // what each track needs (the dry run).
        let f = std::fs::read_dir(card.join("POCKETDECK/analysis")).unwrap().flatten().next().unwrap().path();
        let hints: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
        assert!(hints["gain_db"].is_number() && hints["audible_end_ms"].as_f64().unwrap() > 0.0 && hints["cue_labels"].is_array(), "{hints}");
        // Mix points: the analysed ones by default, the DJ's once set, and the dry run says so.
        assert!(hints["mix_in_ms"].is_number() && hints["mix_out_ms"].as_f64().unwrap() > hints["mix_in_ms"].as_f64().unwrap(), "{hints}");
        db::update_track(tid, &json!({"mix_in_ms": 16000.0, "mix_out_ms": 40000.0}).as_object().unwrap().clone()).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        let f = std::fs::read_dir(card.join("POCKETDECK/analysis")).unwrap().flatten().next().unwrap().path();
        let hints: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
        assert_eq!((hints["mix_in_ms"].as_f64().unwrap(), hints["mix_out_ms"].as_f64().unwrap()), (16000.0, 40000.0));
        let p = plan(&card.to_string_lossy(), None, true).unwrap();
        assert!(p["details"][0]["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains("Mix in at 0:16, out at 0:40")), "{p}");
        let p = plan(&card.to_string_lossy(), None, true).unwrap();
        let d = p["details"].as_array().unwrap();
        assert_eq!(d.len(), 1);
        assert!(d[0]["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains("Key shift -3")), "{d:?}");

        // Edits from the list: key (Camelot), energy and tempo are validated, remembered, and survive a re-analysis;
        // null puts the analysed value back.
        let edit = |v: Value| -> anyhow::Result<()> {
            let mut f = v.as_object().unwrap().clone();
            analysis::apply_user_edits(tid, &mut f)?;
            db::update_track(tid, &f)
        };
        let analysed = db::track(tid).unwrap().unwrap();
        for bad in [json!({"camelot": "13A"}), json!({"camelot": "Am"}), json!({"energy": 11}), json!({"energy": 0}), json!({"bpm": -5})] {
            assert!(edit(bad.clone()).is_err(), "{bad}");
        }
        edit(json!({"camelot": "5b", "energy": 9, "bpm": 123.456})).unwrap();
        let t = db::track(tid).unwrap().unwrap();
        assert_eq!((t["camelot"].as_str(), t["musical_key"].as_str(), t["energy"].as_i64(), t["bpm"].as_f64()), (Some("5B"), Some("Eb"), Some(9), Some(123.46)));
        analysis::analyse(tid, &|_, _| {}).unwrap();
        let t = db::track(tid).unwrap().unwrap();
        assert_eq!((t["camelot"].as_str(), t["energy"].as_i64(), t["bpm"].as_f64()), (Some("5B"), Some(9), Some(123.46)), "a re-analysis keeps edits");
        edit(json!({"camelot": null, "energy": null, "bpm": null})).unwrap();
        let t = db::track(tid).unwrap().unwrap();
        assert_eq!((t["camelot"].clone(), t["energy"].clone(), t["bpm"].clone()), (analysed["camelot"].clone(), analysed["energy"].clone(), analysed["bpm"].clone()));
        assert_eq!(t["edited"].as_str(), Some("[]"));

        // WAV by default, AIFF as a setting. Whatever the format: export.pdb, the ANLZ files, the hints and stems.json
        // name the file that is on the card, with its size; the grid, the cues and the samples are the same.
        let audio_files = |card: &Path| -> Vec<String> {
            let mut v = vec![];
            let mut stack = vec![card.join("Contents")];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    if e.path().is_dir() { stack.push(e.path()) } else { v.push(e.file_name().to_string_lossy().to_string()) }
                }
            }
            v
        };
        // rekordcrate keeps these fields private: read them from its debug print.
        let field = |dbg: &str, name: &str| -> u64 {
            let at = dbg.find(&format!(" {name}: ")).unwrap_or_else(|| panic!("no {name} in {dbg}")) + name.len() + 3;
            dbg[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
        };
        // (path, samples) of the track `title` after checking every reference to its audio file.
        let check_card = |card: &Path, title: &str, ext: &str, rate: u64| -> (String, Vec<i16>) {
            let pdb = std::fs::read(card.join("PIONEER/rekordbox/export.pdb")).unwrap();
            let mut r = Reader::open_non_persistent(std::io::Cursor::new(pdb.as_slice()), DatabaseType::Plain).unwrap();
            let rows: Vec<(u32, String, String, String)> = r.iter_rows::<Track>().unwrap()
                .map(|t| Ok((t.id.0, t.offsets.inner.title.clone().into_string().unwrap(), t.offsets.inner.file_path.clone().into_string().unwrap(), format!("{t:?}"))))
                .collect().unwrap();
            let (id, _, path, dbg) = rows.iter().find(|t| t.1 == title).unwrap_or_else(|| panic!("{title} not in export.pdb"));
            let file = card.join(path.trim_start_matches('/'));
            let size = std::fs::metadata(&file).unwrap_or_else(|_| panic!("no audio at {path}")).len();
            assert!(path.ends_with(ext), "{path}");
            assert_eq!((field(dbg, "file_size"), field(dbg, "sample_rate"), field(dbg, "sample_depth"), field(dbg, "bitrate")), (size, rate, 16, rate * 32 / 1000), "{path}");
            assert_eq!(pcm::rate_of(&file), Some(rate as u32));
            let hints: Value = serde_json::from_slice(&std::fs::read(card.join(format!("POCKETDECK/analysis/{id:08X}.json"))).unwrap()).unwrap();
            assert_eq!((hints["file_path"].as_str(), hints["file_size"].as_u64()), (Some(path.as_str()), Some(size)));
            for name in ["ANLZ0000.DAT", "ANLZ0000.EXT"] {
                let anlz = ANLZ::read(&mut std::io::Cursor::new(&std::fs::read(card.join(anlz_rel(*id)).join(name)).unwrap())).unwrap();
                assert!(anlz.sections.iter().any(|s| matches!(&s.content, Content::Path(p) if p.path.to_string() == *path)), "{name} names another file");
            }
            let a = clubcraft_audio::decode::decode_native(&file).unwrap();
            assert_eq!(a.sample_rate as u64, rate);
            (path.clone(), pcm::to_i16(&a.left, &a.right, true))
        };
        let title = "Testartist - Testsång";
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert!(audio_files(&card).iter().all(|f| f.ends_with(".wav")), "{:?}", audio_files(&card));
        let (wav_path, wav_samples) = check_card(&card, title, ".wav", 44_100);
        let (wav_grid, wav_cues) = (grid(&card), read_back_cues(&card).unwrap());
        let stems_key = |card: &Path| -> Vec<String> {
            serde_json::from_slice::<Value>(&std::fs::read(card.join("POCKETDECK/stems.json")).unwrap()).unwrap()["tracks"].as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(stems_key(&card), [wav_path.clone()]);
        // A second export finds the file there and doesn't write it again.
        let again = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(again["copied"], json!(0), "{again}");

        let aiff_card = tmp.join("card_aiff");
        config::save_settings(json!({"export_audio": "aiff"}).as_object().unwrap()).unwrap();
        let s = export_to(&aiff_card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        config::save_settings(json!({"export_audio": "wav"}).as_object().unwrap()).unwrap();
        assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
        assert!(audio_files(&aiff_card).iter().all(|f| f.ends_with(".aiff")), "{:?}", audio_files(&aiff_card));
        let (aiff_path, aiff_samples) = check_card(&aiff_card, title, ".aiff", 44_100);
        assert_eq!(aiff_path, wav_path.replace(".wav", ".aiff"));
        assert_eq!(stems_key(&aiff_card), [aiff_path.clone()]);
        assert!(aiff_samples == wav_samples, "AIFF and WAV hold different samples");
        assert_eq!((grid(&aiff_card), read_back_cues(&aiff_card).unwrap()), (wav_grid, wav_cues), "grid or cues differ between WAV and AIFF");
        let tags = library::read_tags(&aiff_card.join(aiff_path.trim_start_matches('/')));
        assert_eq!(tags.title, title);

        // An MP3 (LAME, 1105 samples of encoder delay): the decoder cuts the delay and padding as the file's LAME tag
        // says, the analysis runs on that, and the WAV on the card is the same decode sample for sample, so the grid
        // fits it. (A player that decodes the MP3 without reading the LAME tag starts 25 ms late; a WAV has no such case.)
        let mp3 = tmp.join("music").join("Pulse 128.mp3");
        std::fs::copy(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pcm/pulse_128bpm.mp3"), &mp3).unwrap();
        let mid = library::import_paths(&[mp3.to_string_lossy().to_string()]).unwrap()[0];
        let a = analysis::analyse(mid, &|_, _| {}).unwrap();
        library::set_cues(mid, &[json!({"slot": 1, "start_ms": 1900})]).unwrap();
        library::add_to_playlist(pl["id"].as_i64().unwrap(), &[mid]).unwrap();
        let mp3_card = tmp.join("card_mp3");
        let s = export_to(&mp3_card.to_string_lossy(), None, false, &|_, _| {}, &|| false).unwrap();
        assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
        let (_, mp3_samples) = check_card(&mp3_card, "Pulse 128", ".wav", 44_100);
        let decoded = clubcraft_audio::decode::decode_native(&mp3).unwrap();
        assert_eq!(decoded.left.len(), 24 * 44_100, "the decode has the source's length: delay and padding cut");
        assert_eq!(mp3_samples.len(), decoded.left.len() * 2);
        assert!(mp3_samples == pcm::to_i16(&decoded.left, &decoded.right, false), "the WAV is not the analysed decode");
        assert!((a["duration_ms"].as_f64().unwrap() - decoded.left.len() as f64 / 44.1).abs() < 1.0, "analysis and export differ in length");
        // The pulses are 468.75 ms apart from 0 in the source; the grid, on the decode's timeline, sits on them in the WAV.
        let (first, period) = (a["first_beat_ms"].as_f64().unwrap(), a["period_ms"].as_f64().unwrap());
        assert!((period - 468.75).abs() < 0.5, "{period}");
        let onset = |ms: f64| {
            let at = (ms * 44.1) as usize;
            let energy = |r: std::ops::Range<usize>| r.map(|i| (mp3_samples[2 * i] as f64).powi(2)).sum::<f64>();
            energy(at..at + 1323) / (energy(at.saturating_sub(1323)..at) + 1.0)
        };
        assert!(onset(first + 8.0 * period) > 2.0, "beat 9 of the grid is not on a pulse in the WAV: ratio {}", onset(first + 8.0 * period));
        db::tx(|c| Ok(c.execute("UPDATE tracks SET deleted=1 WHERE id=?", [mid])?)).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();

        // stems.json: keyed by the PDB path, pointing at a decodable 8-channel FLAC of the right length.
        let manifest: Value = serde_json::from_slice(&std::fs::read(card.join("POCKETDECK/stems.json")).unwrap()).unwrap();
        assert_eq!(manifest["version"], 3);
        let e = &manifest["tracks"][path.as_str()];
        assert_eq!((e["format"].as_str(), e["channels"].as_i64(), e["seek_interval_frames"].as_i64()), (Some("flac"), Some(8), Some(4410)));
        assert_eq!(e["frames"].as_u64(), Some(y.len() as u64));
        let flac = claxon::FlacReader::open(card.join(e["file"].as_str().unwrap().trim_start_matches('/'))).unwrap();
        assert_eq!((flac.streaminfo().channels, flac.streaminfo().samples), (8, Some(y.len() as u64)));

        // Show automation: lanes and the targets from Settings → OSC reach POCKETDECK/osc.json and osc/<id>.json
        // (docs/OSC.md section 1), the plan lists them, and after Undo the next export removes the lane file.
        let targets = json!([{"name": "A", "host": "127.0.0.1", "port": 7000, "enabled": true}, {"name": "B", "host": "", "port": 8000}]);
        crate::config::save_settings(json!({"osc_targets": crate::osc::clean_targets(&targets).unwrap()}).as_object().unwrap()).unwrap();
        let lanes: Vec<crate::osc::Lane> = serde_json::from_value(json!([
            {"kind": "envelope", "name": "Intensity", "address": "/lights/intensity", "type": "int", "min": 0, "max": 255, "targets": ["A"],
             "points": [{"t_ms": 0, "v": 0.2, "curve": "linear"}, {"t_ms": 20000, "v": 1.0, "curve": "step"}]},
            {"kind": "message", "name": "Scenes", "targets": ["A"], "messages": [{"t_ms": 16000, "address": "/scene/drop", "args": [1, 0.5, "go"]}]}
        ])).unwrap();
        let (stored, hid) = crate::osc::set_lanes(tid, lanes, "edit_osc_lanes").unwrap();
        let p = plan(&card.to_string_lossy(), None, true).unwrap();
        assert!(p["details"][0]["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap() == "OSC lanes: 2 written for the deck"), "{p}");
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        let index: Value = serde_json::from_slice(&std::fs::read(card.join("POCKETDECK/osc.json")).unwrap()).unwrap();
        assert_eq!(index["version"], 1);
        assert_eq!(index["targets"], json!([{"name": "A", "host": "127.0.0.1", "port": 7000, "enabled": true}]), "only targets with a host");
        let lane_path = index["tracks"][path.as_str()].as_str().unwrap().to_string();
        assert_eq!(lane_path, format!("/POCKETDECK/osc/{pdb_id:08X}.json"));
        let file: Value = serde_json::from_slice(&std::fs::read(card.join(lane_path.trim_start_matches('/'))).unwrap()).unwrap();
        assert_eq!((file["version"].as_i64(), file["file_path"].as_str()), (Some(1), Some(path.as_str())));
        assert!((file["duration_ms"].as_f64().unwrap() - 40000.0).abs() < 50.0, "{}", file["duration_ms"]);
        assert_eq!(serde_json::from_value::<Vec<crate::osc::Lane>>(file["lanes"].clone()).unwrap(), stored);
        // The exact shape the deck reads: kind tag, "type", and integer vs float vs string arguments.
        assert_eq!((file["lanes"][0]["kind"].as_str(), file["lanes"][0]["type"].as_str()), (Some("envelope"), Some("int")));
        assert_eq!(file["lanes"][1]["messages"][0], json!({"t_ms": 16000, "address": "/scene/drop", "args": [1, 0.5, "go"]}));
        assert!(db::undo(hid).unwrap());
        assert!(crate::osc::lanes(tid).unwrap().is_empty(), "undo removes the lanes");
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        let index: Value = serde_json::from_slice(&std::fs::read(card.join("POCKETDECK/osc.json")).unwrap()).unwrap();
        assert_eq!(index["tracks"], json!({}));
        assert!(!card.join(lane_path.trim_start_matches('/')).exists(), "a lane file the index no longer names is removed");

        // Sampler kits (firmware FOUR_DECKS_DESIGN §4.1): a kit with sounds from the track's drums stem, its full mix and a
        // file reaches POCKETDECK/samplers in the card's shape, the plan lists it, and deleting it removes its files.
        let kit_id = crate::sampler::tests::data_test(&tmp, tid);
        let p = plan(&card.to_string_lossy(), None, true).unwrap();
        assert_eq!((p["samplers"]["kits"][0]["name"].as_str(), p["samplers"]["kits"][0]["sounds"].as_u64()), (Some("House kit"), Some(3)), "{}", p["samplers"]);
        assert!(p["samplers"]["bytes"].as_u64().unwrap() > 1_000_000, "the 15 s sample counts towards the space");
        let s = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!((s["samplers"].as_u64(), s["sampler_problems"].clone()), (Some(1), json!([])));
        let read = |rel: &str| -> Value { serde_json::from_slice(&std::fs::read(card.join(rel.trim_start_matches('/'))).unwrap()).unwrap() };
        let index = read("POCKETDECK/samplers/index.json");
        assert_eq!(index, json!({"version": 1, "kits": [{"id": kit_id, "name": "House kit", "file": format!("/POCKETDECK/samplers/{kit_id}.json")}]}));
        let kit = read(index["kits"][0]["file"].as_str().unwrap());
        crate::sampler::tests::assert_card_kit(&kit);
        assert_eq!((kit["id"].as_str(), kit["name"].as_str(), kit["swing"].as_f64(), kit["lanes"][0]["release_ms"].as_u64()),
                   (Some(kit_id.as_str()), Some("House kit"), Some(0.2), Some(350)));
        assert_eq!(kit["patterns"][0]["steps"][0], json!([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]));
        let sounds: Vec<String> = kit["lanes"].as_array().unwrap().iter().filter_map(|l| l["sample"].as_str().filter(|s| !s.is_empty()).map(str::to_string)).collect();
        assert_eq!(sounds.len(), 3);
        for s in &sounds {
            let (ch, rate, bits, frames) = crate::sampler::tests::wav_info(&std::fs::read(card.join(s.trim_start_matches('/'))).unwrap());
            assert!((ch == 1 || ch == 2) && rate == 44_100 && bits == 16 && frames <= 15 * 44_100, "{s}");
        }
        // Deleted: the next export removes the kit file and its samples; the index lists no kits.
        let hid = crate::sampler::delete(&kit_id).unwrap();
        let s = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(read("POCKETDECK/samplers/index.json")["kits"], json!([]));
        assert!(!card.join(format!("POCKETDECK/samplers/{kit_id}.json")).exists(), "a deleted kit's file is removed");
        assert!(std::fs::read_dir(card.join("POCKETDECK/samplers/samples")).unwrap().next().is_none(), "and its samples");
        assert!(s["removed"].as_u64().unwrap() >= 4, "{s}");
        // Undo brings it back, files and all.
        assert!(db::undo(hid).unwrap());
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        crate::sampler::tests::assert_card_kit(&read(&format!("POCKETDECK/samplers/{kit_id}.json")));
        assert!(sounds.iter().all(|s| card.join(s.trim_start_matches('/')).exists()));
        assert_eq!(read(&format!("POCKETDECK/samplers/{kit_id}.json"))["min_reader"], 1);
        let kit_bytes = std::fs::metadata(card.join(format!("POCKETDECK/samplers/{kit_id}.json"))).unwrap().len();
        assert!(kit_bytes < 8 * 1024, "a kit file is about 6 KB, far under the deck's 64 KB limit: {kit_bytes}");
        // The DJ leaves the kit off: the plan says so and counts nothing for it, the export removes it from the stick;
        // undo puts it back on.
        let (_, hid_off) = crate::sampler::set_on_stick(&kit_id, false).unwrap();
        let p = plan(&card.to_string_lossy(), None, true).unwrap();
        assert_eq!((p["samplers"]["kits"][0]["on"].as_bool(), p["samplers"]["chosen"].as_u64(), p["samplers"]["bytes"].as_u64()),
                   (Some(false), Some(0), Some(0)), "{}", p["samplers"]);
        let s = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!((s["samplers"].as_u64(), read("POCKETDECK/samplers/index.json")["kits"].clone()), (Some(0), json!([])));
        assert!(!card.join(format!("POCKETDECK/samplers/{kit_id}.json")).exists());
        assert!(db::undo(hid_off).unwrap());
        assert!(crate::sampler::plan()["kits"][0]["on"].as_bool().unwrap());
        // Stale kits from an older export go; files the deck's naming doesn't cover stay, and no temporary file is left.
        let sp = card.join("POCKETDECK/samplers");
        let stale_sample = format!("{}.wav", "0f".repeat(20));
        for f in ["k0123abcd.json".to_string(), format!("samples/{stale_sample}"), "readme.txt".into(), "samples/kick.wav".into()] {
            std::fs::write(sp.join(f), b"old").unwrap();
        }
        let s = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(s["samplers"].as_u64(), Some(1));
        assert!(!sp.join("k0123abcd.json").exists() && !sp.join("samples").join(&stale_sample).exists(), "stale kit and sample removed");
        assert!(sp.join("readme.txt").exists() && sp.join("samples/kick.wav").exists(), "only kit-id and SHA-1 names are swept");
        crate::sampler::tests::assert_card_kit(&read(&format!("POCKETDECK/samplers/{kit_id}.json")));
        assert!(sounds.iter().all(|s| card.join(s.trim_start_matches('/')).exists()), "current samples kept");
        let leftovers = |d: &Path| std::fs::read_dir(d).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".part")).count();
        assert_eq!(leftovers(&sp) + leftovers(&sp.join("samples")), 0);
        for f in ["readme.txt", "samples/kick.wav"] {
            std::fs::remove_file(sp.join(f)).unwrap();
        }

        // Removing what is no longer exported (remove_stale).
        let names_in = |dir: &str| -> Vec<String> {
            let mut v: Vec<String> = std::fs::read_dir(card.join(dir)).map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
            v.sort();
            v
        };
        // A second track, then an artist rename on the first: its old copy goes, the new one is there.
        let song2 = tmp.join("music").join("Other - Second.wav");
        std::fs::write(&song2, crate::testaudio::wav(44100, &y)).unwrap();
        let tid2 = library::import_paths(&[song2.to_string_lossy().to_string()]).unwrap()[0];
        analysis::analyse(tid2, &|_, _| {}).unwrap();
        let artist = db::track(tid).unwrap().unwrap()["artist"].clone();
        db::update_track(tid, &json!({"artist": "Renamed"}).as_object().unwrap().clone()).unwrap();
        let s = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(audio_files(&card).len(), 2, "{:?}", audio_files(&card));
        assert!(card.join("Contents/Renamed").is_dir());
        assert!(s["removed"].as_u64().unwrap() >= 1, "{s}");
        assert_eq!(names_in("POCKETDECK/analysis").len(), 2);
        // A track whose file is missing is skipped but keeps its copy on the card.
        std::fs::rename(&song2, tmp.join("music/away.wav")).unwrap();
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(audio_files(&card).len(), 2, "the skipped track keeps its copy");
        assert_eq!(names_in("POCKETDECK/analysis"), [format!("{tid:08X}.json"), format!("{tid2:08X}.json")]);
        // Removed from the library: the plan says so, then its audio, ANLZ folder and hints go; the first track keeps all.
        std::fs::rename(tmp.join("music/away.wav"), &song2).unwrap();
        library::remove_tracks(&[tid2]).unwrap();
        assert_eq!(plan(&card.to_string_lossy(), None, true).unwrap()["removes"], 1);
        export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap();
        assert_eq!(audio_files(&card).len(), 1, "{:?}", audio_files(&card));
        assert_eq!(names_in("POCKETDECK/analysis"), [format!("{tid:08X}.json")]);
        assert_eq!(names_in("POCKETDECK/wave"), [format!("{tid:08X}.dkw")], "the removed track's waveform sidecar goes too");
        assert!(!card.join(anlz_rel(tid2 as u32)).exists() && card.join(anlz_rel(tid as u32)).join("ANLZ0000.DAT").exists());
        assert_eq!(names_in("POCKETDECK/STEMS"), [format!("{tid:08X}.flac")]);
        // Stems left out of an export are removed too, since stems.json no longer points at them.
        export_to(&card.to_string_lossy(), None, false, &|_, _| {}, &|| false).unwrap();
        assert!(names_in("POCKETDECK/STEMS").is_empty());
        // Files DKPRP didn't name are never touched.
        std::fs::write(card.join("POCKETDECK/analysis/notes.txt"), "mine").unwrap();
        export_to(&card.to_string_lossy(), None, false, &|_, _| {}, &|| false).unwrap();
        assert!(card.join("POCKETDECK/analysis/notes.txt").exists());
        db::update_track(tid, &json!({"artist": artist}).as_object().unwrap().clone()).unwrap();

        // Library search filters and smart playlists (1.7) and importing from rekordbox and Serato (1.8) use the
        // same database, so they run here too.
        library::filter_test(&tmp);
        library::import_files_test(&tmp);
        crate::import::library_test(&tmp);
        crate::controllers::data_test();
        crate::import::synthetic_test::run(&tmp);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod interop_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn copy_dir(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for e in std::fs::read_dir(src).unwrap().flatten() {
            let (s, d) = (e.path(), dst.join(e.file_name()));
            if s.is_dir() { copy_dir(&s, &d) } else { std::fs::copy(&s, &d).unwrap(); }
        }
    }

    /// Every file under `dir` with its bytes.
    fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut out = BTreeMap::new();
        let mut todo = vec![dir.to_path_buf()];
        while let Some(d) = todo.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() { todo.push(p) } else { out.insert(p.strip_prefix(dir).unwrap().to_path_buf(), std::fs::read(&p).unwrap()); }
            }
        }
        out
    }

    /// A real rekordbox export (tests/fixtures) must survive an export from us unchanged:
    /// we refuse before writing anything, and every file keeps its bytes.
    #[test]
    fn real_rekordbox_export_is_left_untouched() {
        let card = std::env::temp_dir().join(format!("pocketprep_rb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&card);
        copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rekordbox_demo_tracks"), &card);
        let before = snapshot(&card);
        assert!(before.len() >= 12);
        assert!(foreign_library(&card).unwrap().contains("didn't write"));
        let err = export_to(&card.to_string_lossy(), None, true, &|_, _| {}, &|| false).unwrap_err();
        assert!(err.to_string().contains("won't overwrite"), "{err}");
        assert_eq!(snapshot(&card), before, "the rekordbox library was changed");
        let _ = std::fs::remove_dir_all(&card);
    }

    /// Ours = export.json from Pocket Prep whose hash matches export.pdb.
    #[test]
    fn ownership_follows_the_recorded_hash() {
        let card = std::env::temp_dir().join(format!("pocketprep_own_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&card);
        std::fs::create_dir_all(card.join("PIONEER/rekordbox")).unwrap();
        std::fs::create_dir_all(card.join("POCKETDECK")).unwrap();
        assert!(foreign_library(&card).is_none(), "an empty drive is fine");
        let pdb = b"pretend export.pdb".to_vec();
        std::fs::write(card.join("PIONEER/rekordbox/export.pdb"), &pdb).unwrap();
        let info = |hash: Option<String>| std::fs::write(card.join("POCKETDECK/export.json"),
            json!({"app": "Pocket Prep", "pdb_blake3": hash}).to_string()).unwrap();
        info(Some(blake3::hash(&pdb).to_hex().to_string()));
        assert!(foreign_library(&card).is_none(), "ours, unchanged");
        info(Some(blake3::hash(b"something else").to_hex().to_string()));
        assert!(foreign_library(&card).unwrap().contains("changed by another program"));
        info(None);
        assert!(foreign_library(&card).is_none(), "written before hashes were recorded");
        std::fs::write(card.join("POCKETDECK/export.json"), r#"{"app": "Other"}"#).unwrap();
        assert!(foreign_library(&card).unwrap().contains("didn't write"));
        let _ = std::fs::remove_dir_all(&card);
    }
}
